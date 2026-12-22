"""Directionally-equivariant dual-direction cross-encoder for DiCo-NLI.

This module implements a Z_2-equivariant cross-encoder wrapper over any
Hugging Face encoder backbone. Given a phrase pair (A, B), it encodes both
(A, B) and (B, A) and constructs logits such that swapping the inputs strictly
applies the DiCo-NLI reversal permutation:

    EQUIVALENCE         <-> EQUIVALENCE
    FORWARD_ENTAILMENT  <-> BACKWARD_ENTAILMENT
    NEGATIVE_OTHER      <-> NEGATIVE_OTHER

When initialized from a 3-class NLI checkpoint (entailment, neutral,
contradiction), the pretrained NLI classifier logits are also extracted in both
directions and fused equivariantly into the 4-class DiCo-NLI predictions.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.data import LABELS, REVERSE

LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for index, label in enumerate(LABELS)}
REV_PERM = tuple(LABEL2ID[REVERSE[label]] for label in LABELS)


def detect_nli_label_order(label2id: dict[str, int] | None) -> Optional[tuple[int, int, int]]:
    """Return (entail_idx, neutral_idx, contradiction_idx) if config is 3-class NLI."""
    if not label2id or len(label2id) != 3:
        return None

    normalized = {str(k).strip().lower(): int(v) for k, v in label2id.items()}
    ent_idx = None
    neu_idx = None
    con_idx = None

    for key, idx in normalized.items():
        if "entail" in key and "not" not in key and "non" not in key:
            ent_idx = idx
        elif "neutral" in key:
            neu_idx = idx
        elif "contradict" in key:
            con_idx = idx

    if ent_idx is None or neu_idx is None or con_idx is None:
        return None
    if len({ent_idx, neu_idx, con_idx}) != 3:
        return None
    return (ent_idx, neu_idx, con_idx)


def masked_cls_mean_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Concatenate first-token (CLS) and attention-masked mean pooling."""
    cls_vec = last_hidden_state[:, 0, :]
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    mean_vec = (last_hidden_state * mask).sum(dim=1) / denom
    return torch.cat([cls_vec, mean_vec], dim=-1)


class EquivariantDiCoHead(nn.Module):
    """Z_2-equivariant classification head on paired representations (h_ab, h_ba)."""

    def __init__(
        self,
        repr_dim: int,
        has_nli_head: bool = False,
        hidden_dim: int = 512,
        dropout: float = 0.15,
        multi_sample_dropout: int = 5,
    ) -> None:
        super().__init__()
        self.repr_dim = repr_dim
        self.has_nli_head = has_nli_head
        self.multi_sample_dropout = max(1, int(multi_sample_dropout))

        sym_in_dim = 3 * repr_dim + (9 if has_nli_head else 0)
        self.sym_proj = nn.Sequential(
            nn.Linear(sym_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.sym_out = nn.Linear(hidden_dim, 3)  # [EQ, NEG, ENT_base]

        # Antisymmetric directional branch: bias-free + odd activation (tanh)
        # guarantees f(-x) == -f(x) strictly.
        dir_hidden = min(256, hidden_dim // 2)
        self.dir_proj = nn.Linear(repr_dim, dir_hidden, bias=False)
        self.dir_out = nn.Linear(dir_hidden, 1, bias=False)

        if has_nli_head:
            self.nli_dir_out = nn.Linear(3, 1, bias=False)
            # Sensible warm start: entail(A->B) - entail(B->A) directly signals FWD - BWD.
            with torch.no_grad():
                self.nli_dir_out.weight.copy_(torch.tensor([[1.0, 0.0, -0.25]]))
        else:
            self.nli_dir_out = None

        # Shared binary directional entailment head on single-direction representation.
        self.entail_head = nn.Linear(repr_dim, 1)
        if has_nli_head:
            self.nli_entail_scale = nn.Parameter(torch.tensor(1.0))
        else:
            self.nli_entail_scale = None
        self.decomp_scale = nn.Parameter(torch.tensor(0.5))

        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout) for _ in range(self.multi_sample_dropout)]
        )

    def forward(
        self,
        h_ab: torch.Tensor,
        h_ba: torch.Tensor,
        nli_ab: Optional[torch.Tensor] = None,
        nli_ba: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute equivariant 4-class logits and auxiliary directional entailment logits."""
        sym_parts = [
            0.5 * (h_ab + h_ba),
            torch.abs(h_ab - h_ba),
            h_ab * h_ba,
        ]
        if self.has_nli_head:
            assert nli_ab is not None and nli_ba is not None
            sym_parts.extend(
                [
                    0.5 * (nli_ab + nli_ba),
                    torch.abs(nli_ab - nli_ba),
                    nli_ab * nli_ba,
                ]
            )

        sym_feat = torch.cat(sym_parts, dim=-1)
        sym_hidden = self.sym_proj(sym_feat)

        diff_feat = h_ab - h_ba
        dir_hidden = torch.tanh(self.dir_proj(diff_feat))

        sym_logits_acc = 0.0
        dir_logits_acc = 0.0
        ent_ab_acc = 0.0
        ent_ba_acc = 0.0

        n_samples = len(self.dropouts) if self.training else 1
        for drop in self.dropouts[:n_samples]:
            sym_logits_acc = sym_logits_acc + self.sym_out(drop(sym_hidden))
            dir_logits_acc = dir_logits_acc + self.dir_out(drop(dir_hidden))
            ent_ab_acc = ent_ab_acc + self.entail_head(drop(h_ab))
            ent_ba_acc = ent_ba_acc + self.entail_head(drop(h_ba))

        sym_logits = sym_logits_acc / n_samples
        dir_score = (dir_logits_acc / n_samples).squeeze(-1)
        ent_ab = (ent_ab_acc / n_samples).squeeze(-1)
        ent_ba = (ent_ba_acc / n_samples).squeeze(-1)

        if self.has_nli_head and self.nli_dir_out is not None:
            assert nli_ab is not None and nli_ba is not None
            dir_score = dir_score + self.nli_dir_out(nli_ab - nli_ba).squeeze(-1)
            if self.nli_entail_scale is not None:
                # nli_ab[:, 0] is entailment logit minus max(neutral, contradiction)
                nli_margin_ab = nli_ab[:, 0] - torch.logsumexp(nli_ab[:, 1:], dim=-1)
                nli_margin_ba = nli_ba[:, 0] - torch.logsumexp(nli_ba[:, 1:], dim=-1)
                ent_ab = ent_ab + self.nli_entail_scale * nli_margin_ab
                ent_ba = ent_ba + self.nli_entail_scale * nli_margin_ba

        z_eq = sym_logits[:, 0]
        z_neg = sym_logits[:, 1]
        z_ent_base = sym_logits[:, 2]
        z_fwd = z_ent_base + dir_score
        z_bwd = z_ent_base - dir_score

        # Exact Z_2-equivariant product-of-directional-entailment logits:
        # EQ=(e_ab & e_ba), FWD=(e_ab & ~e_ba), BWD=(~e_ab & e_ba), NEG=(~e_ab & ~e_ba)
        lp_ab = F.logsigmoid(ent_ab)
        ln_ab = F.logsigmoid(-ent_ab)
        lp_ba = F.logsigmoid(ent_ba)
        ln_ba = F.logsigmoid(-ent_ba)
        decomp_logits = torch.stack(
            [lp_ab + lp_ba, lp_ab + ln_ba, ln_ab + lp_ba, ln_ab + ln_ba], dim=-1
        )

        logits = torch.stack([z_eq, z_fwd, z_bwd, z_neg], dim=-1) + self.decomp_scale * decomp_logits
        return {
            "logits": logits,
            "ent_ab_logit": ent_ab,
            "ent_ba_logit": ent_ba,
        }


class EquivariantDiCoCrossEncoder(nn.Module):
    """Dual-direction equivariant model wrapping a Hugging Face encoder."""

    def __init__(
        self,
        model_name: str,
        use_nli_head: bool = True,
        hidden_dim: int = 512,
        dropout: float = 0.15,
        multi_sample_dropout: int = 5,
        gradient_checkpointing: bool = False,
        load_pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification

        config = AutoConfig.from_pretrained(model_name)
        nli_order = detect_nli_label_order(getattr(config, "label2id", None))
        self.nli_order = nli_order if use_nli_head else None
        self.has_nli_head = self.nli_order is not None

        if self.has_nli_head:
            config.output_hidden_states = True
            if load_pretrained_backbone:
                self.backbone = AutoModelForSequenceClassification.from_pretrained(
                    model_name, config=config
                )
            else:
                self.backbone = AutoModelForSequenceClassification.from_config(config)
            self.encoder_prefix = "backbone"
        else:
            if load_pretrained_backbone:
                self.backbone = AutoModel.from_pretrained(model_name, config=config)
            else:
                self.backbone = AutoModel.from_config(config)
            self.encoder_prefix = "backbone"

        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.backbone.gradient_checkpointing_enable()

        hidden_size = int(config.hidden_size)
        self.head = EquivariantDiCoHead(
            repr_dim=2 * hidden_size,
            has_nli_head=self.has_nli_head,
            hidden_dim=hidden_dim,
            dropout=dropout,
            multi_sample_dropout=multi_sample_dropout,
        )

    def _encode_single(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        outputs = self.backbone(**inputs)
        if self.has_nli_head:
            last_hidden = outputs.hidden_states[-1]
            assert self.nli_order is not None
            order = torch.as_tensor(self.nli_order, dtype=torch.long, device=outputs.logits.device)
            nli_logits = outputs.logits[:, order]
        else:
            last_hidden = outputs.last_hidden_state
            nli_logits = None

        pooled = masked_cls_mean_pool(last_hidden, inputs["attention_mask"])
        return pooled, nli_logits

    def forward(
        self,
        ab_inputs: dict[str, torch.Tensor],
        ba_inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Run both directions in one concatenated batch for GPU efficiency."""
        bsz = ab_inputs["input_ids"].size(0)
        seq_ab = ab_inputs["input_ids"].size(1)
        seq_ba = ba_inputs["input_ids"].size(1)

        if seq_ab == seq_ba:
            combined = {
                k: torch.cat([ab_inputs[k], ba_inputs[k]], dim=0)
                for k in ab_inputs
                if k in ba_inputs
            }
            pooled, nli_logits = self._encode_single(combined)
            h_ab, h_ba = pooled[:bsz], pooled[bsz:]
            if nli_logits is not None:
                nli_ab, nli_ba = nli_logits[:bsz], nli_logits[bsz:]
            else:
                nli_ab, nli_ba = None, None
        else:
            h_ab, nli_ab = self._encode_single(ab_inputs)
            h_ba, nli_ba = self._encode_single(ba_inputs)

        return self.head(h_ab, h_ba, nli_ab=nli_ab, nli_ba=nli_ba)


def compute_symmetric_js_loss(
    logits_a: torch.Tensor, logits_b: torch.Tensor
) -> torch.Tensor:
    """Jensen-Shannon divergence between two logit distributions."""
    p = F.softmax(logits_a.float(), dim=-1).clamp(min=1e-7)
    q = F.softmax(logits_b.float(), dim=-1).clamp(min=1e-7)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()
