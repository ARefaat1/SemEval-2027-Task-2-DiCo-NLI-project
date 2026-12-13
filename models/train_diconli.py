"""Advanced training & cross-validation pipeline for SemEval-2027 DiCo-NLI Track 1.

Supports controlled ablations across:
- Standard cross-encoder vs. Z_2-equivariant dual-direction cross-encoder
- NLI-pretrained backbones with pretrained NLI logit fusion
- Negative-other reverse augmentation and auxiliary directional entailment loss
- Jensen-Shannon consistency loss, R-Drop regularization, label smoothing, LLRD
- Single train/dev runs and StratifiedGroupKFold (grouped by pair_id) CV runs
- Official scoring, logit saving for ensembling, and unlabeled test inference
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from common.data import LABELS, REVERSE, load_csv
from common.logging_utils import append_experiment_row
from common.seeds import set_all_seeds
from models.equivariant_nli import (
    ID2LABEL,
    LABEL2ID,
    REV_PERM,
    EquivariantDiCoCrossEncoder,
    compute_symmetric_js_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK = 1


def load_rich_csv(path: Path, *, require_label: bool = True) -> pd.DataFrame:
    """Load CSV keeping pair_id and reverse_pair_id if present (never as features)."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["instance_id", "text1", "text2"] + (["label"] if require_label else [])
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {path}")
    if "reverse_pair_id" not in df.columns:
        df["reverse_pair_id"] = ""
    if "pair_id" not in df.columns:
        df["pair_id"] = ""
    return df.copy()


def infer_pair_groups(df: pd.DataFrame) -> np.ndarray:
    """Return group ids for GroupKFold so reciprocal pairs stay together."""
    pair_ids = df["pair_id"].astype(str).str.strip().tolist()
    if any(pid != "" for pid in pair_ids):
        return np.array(
            [pid if pid else f"row_{i}" for i, pid in enumerate(pair_ids)]
        )
    # Fallback: group by unordered (text1, text2) pair
    keys = [
        "|||".join(sorted([str(a).strip(), str(b).strip()]))
        for a, b in zip(df["text1"], df["text2"])
    ]
    return np.array(keys)


def augment_negative_reverse(df: pd.DataFrame) -> pd.DataFrame:
    """For standard arch: add synthetic reversed (text2, text1) rows for NEGATIVE_OTHER."""
    neg_mask = df["label"] == "NEGATIVE_OTHER"
    neg_df = df[neg_mask].copy()
    if neg_df.empty:
        return df

    rev_rows = neg_df.copy()
    rev_rows["instance_id"] = neg_df["instance_id"].astype(str) + "__negrev"
    rev_rows["reverse_pair_id"] = neg_df["instance_id"].astype(str)
    rev_rows["text1"] = neg_df["text2"]
    rev_rows["text2"] = neg_df["text1"]

    df_out = df.copy()
    df_out.loc[neg_mask, "reverse_pair_id"] = rev_rows["instance_id"].values
    return pd.concat([df_out, rev_rows], ignore_index=True)


def build_standard_groups(
    df: pd.DataFrame, keep_both: bool = True
) -> tuple[list[dict[str, Optional[int]]], int]:
    """Group rows so reciprocal pairs stay in the same batch for standard arch."""
    id_to_index = {iid: idx for idx, iid in enumerate(df["instance_id"].tolist())}
    visited: set[int] = set()
    groups: list[dict[str, Optional[int]]] = []
    pair_count = 0

    for idx in range(len(df)):
        if idx in visited:
            continue
        rev_id = str(df.iloc[idx]["reverse_pair_id"]).strip()
        rev_idx = id_to_index.get(rev_id) if rev_id else None
        if rev_idx is not None and rev_idx != idx and rev_idx not in visited:
            visited.add(idx)
            visited.add(rev_idx)
            pair_count += 1
            if keep_both:
                groups.append({"x": idx, "x_rev": rev_idx})
            else:
                groups.append({"x": idx, "x_rev": None})
        else:
            visited.add(idx)
            groups.append({"x": idx, "x_rev": None})
    return groups, pair_count


def build_unique_pair_records(
    df: pd.DataFrame, neg_weight: float = 1.0
) -> pd.DataFrame:
    """Collapse reciprocal train pairs into unique pair records for equivariant training.

    Reversible pairs appear twice in evaluation (weight=2.0), while NEGATIVE_OTHER
    appears once (weight=neg_weight). Each record encodes (text1, text2) and (text2, text1)
    inside the equivariant model, so no information is lost and training is 2x faster.
    """
    id_to_index = {iid: idx for idx, iid in enumerate(df["instance_id"].tolist())}
    visited: set[int] = set()
    records = []

    for idx in range(len(df)):
        if idx in visited:
            continue
        row = df.iloc[idx]
        rev_id = str(row["reverse_pair_id"]).strip()
        rev_idx = id_to_index.get(rev_id) if rev_id else None
        is_pair = rev_idx is not None and rev_idx != idx and rev_idx not in visited
        visited.add(idx)
        if is_pair:
            visited.add(rev_idx)
            weight = 2.0
        else:
            weight = float(neg_weight) if row["label"] == "NEGATIVE_OTHER" else 1.0

        records.append(
            {
                "instance_id": row["instance_id"],
                "text1": row["text1"],
                "text2": row["text2"],
                "label": row["label"],
                "weight": weight,
            }
        )
    return pd.DataFrame(records)


class StandardGroupedDataset(Dataset):
    """Dataset for standard cross-encoder with paired consistency batches."""

    def __init__(self, groups, encodings, labels):
        self.groups = groups
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict:
        group = self.groups[index]

        def make_item(row_idx: int) -> dict:
            item = {k: v[row_idx] for k, v in self.encodings.items()}
            item["labels"] = self.labels[row_idx]
            return item

        return {
            "x": make_item(group["x"]),
            "x_rev": make_item(group["x_rev"]) if group["x_rev"] is not None else None,
        }


class StandardGroupedCollator:
    """Flatten standard grouped items into one padded batch with pair indices."""

    def __init__(self, tokenizer):
        from transformers import DataCollatorWithPadding

        self.base = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, batch: list[dict]) -> dict:
        flat_items = []
        pair_indices = []
        for group in batch:
            x_idx = len(flat_items)
            flat_items.append(group["x"])
            if group["x_rev"] is not None:
                rev_idx = len(flat_items)
                flat_items.append(group["x_rev"])
                pair_indices.append((x_idx, rev_idx))
        model_inputs = self.base(flat_items)
        pairs = (
            torch.tensor(pair_indices, dtype=torch.long)
            if pair_indices
            else torch.empty((0, 2), dtype=torch.long)
        )
        return {"model_inputs": model_inputs, "pair_indices": pairs}


class DualPairDataset(Dataset):
    """Dataset storing both (text1, text2) and (text2, text1) encodings per item."""

    def __init__(
        self,
        ab_encodings,
        ba_encodings,
        labels: Optional[list[int]] = None,
        weights: Optional[list[float]] = None,
    ):
        self.ab_encodings = ab_encodings
        self.ba_encodings = ba_encodings
        self.labels = labels
        self.weights = weights

    def __len__(self) -> int:
        return len(self.ab_encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item: dict[str, Any] = {
            "ab": {k: v[idx] for k, v in self.ab_encodings.items()},
            "ba": {k: v[idx] for k, v in self.ba_encodings.items()},
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        if self.weights is not None:
            item["weights"] = self.weights[idx]
        return item


class DualPairCollator:
    """Pad (text1, text2) and (text2, text1) to the same max length per batch."""

    def __init__(self, tokenizer):
        from transformers import DataCollatorWithPadding

        self.base = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, batch: list[dict]) -> dict:
        n = len(batch)
        combined = [item["ab"] for item in batch] + [item["ba"] for item in batch]
        padded = self.base(combined)
        ab_inputs = {k: v[:n] for k, v in padded.items()}
        ba_inputs = {k: v[n:] for k, v in padded.items()}
        out: dict[str, Any] = {"ab_inputs": ab_inputs, "ba_inputs": ba_inputs}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor(
                [item["labels"] for item in batch], dtype=torch.long
            )
        if "weights" in batch[0]:
            out["weights"] = torch.tensor(
                [item["weights"] for item in batch], dtype=torch.float32
            )
        return out


class EvalSingleDataset(Dataset):
    """Flat tokenized dataset for single-direction inference."""

    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        return {k: v[idx] for k, v in self.encodings.items()}


def build_optimizer_grouped_parameters(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    llrd: float = 1.0,
    head_lr_mult: float = 3.0,
) -> list[dict[str, Any]]:
    """Create AdamW parameter groups with optional Layer-wise LR Decay (LLRD)."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight")

    # Detect maximum transformer layer index in parameter names
    layer_pattern = re.compile(r"(?:\.layer\.|\.layers\.)(\d+)\.")
    layer_indices = []
    for name, _ in model.named_parameters():
        match = layer_pattern.search(name)
        if match:
            layer_indices.append(int(match.group(1)))
    num_layers = (max(layer_indices) + 1) if layer_indices else 0

    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        is_head = name.startswith("head.") or (
            not name.startswith("backbone.") and ("classifier" in name)
        )
        if is_head:
            param_lr = lr * head_lr_mult
        elif llrd < 1.0 and num_layers > 0:
            match = layer_pattern.search(name)
            if match:
                layer_idx = int(match.group(1))
                param_lr = lr * (llrd ** (num_layers - 1 - layer_idx))
            elif "embeddings" in name:
                param_lr = lr * (llrd ** num_layers)
            else:
                param_lr = lr
        else:
            param_lr = lr

        key = (param_lr, wd)
        grouped.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": param_lr, "weight_decay": wd}
        for (param_lr, wd), params in grouped.items()
    ]


def compute_consistency_penalty(
    logits: torch.Tensor,
    pair_indices: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Compute consistency loss between paired logits in standard arch."""
    if mode == "none" or pair_indices.numel() == 0:
        return logits.new_zeros(())

    perm = torch.as_tensor(REV_PERM, dtype=torch.long, device=logits.device)
    z_x = logits[pair_indices[:, 0]].float()
    z_rev = logits[pair_indices[:, 1]][:, perm].float()

    if mode == "mse":
        p_x = F.softmax(z_x, dim=-1)
        p_rev = F.softmax(z_rev, dim=-1)
        return ((p_x - p_rev) ** 2).sum(dim=-1).mean()
    if mode == "logit_mse":
        return ((z_x - z_rev) ** 2).mean()
    if mode == "js":
        return compute_symmetric_js_loss(z_x, z_rev)
    raise ValueError(f"Unknown consistency_loss mode: {mode}")


def compute_equivariant_loss(
    out1: dict[str, torch.Tensor],
    labels: torch.Tensor,
    weights: Optional[torch.Tensor],
    label_smoothing: float,
    aux_entail_weight: float,
    out2: Optional[dict[str, torch.Tensor]] = None,
    rdrop_weight: float = 0.0,
) -> torch.Tensor:
    """Weighted cross-entropy + auxiliary binary directional entailment + R-Drop."""
    logits = out1["logits"].float()
    ce = F.cross_entropy(
        logits, labels, reduction="none", label_smoothing=label_smoothing
    )
    if out2 is not None:
        logits2 = out2["logits"].float()
        ce2 = F.cross_entropy(
            logits2, labels, reduction="none", label_smoothing=label_smoothing
        )
        ce = 0.5 * (ce + ce2)

    if weights is not None:
        w = weights.float()
        loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
    else:
        loss = ce.mean()

    if aux_entail_weight > 0:
        # Label IDs: 0=EQ, 1=FWD, 2=BWD, 3=NEG
        y_fwd = ((labels == 0) | (labels == 1)).float()
        y_bwd = ((labels == 0) | (labels == 2)).float()
        bce_fwd = F.binary_cross_entropy_with_logits(
            out1["ent_ab_logit"].float(), y_fwd, reduction="none"
        )
        bce_bwd = F.binary_cross_entropy_with_logits(
            out1["ent_ba_logit"].float(), y_bwd, reduction="none"
        )
        aux = 0.5 * (bce_fwd + bce_bwd)
        if weights is not None:
            w = weights.float()
            aux_loss = (aux * w).sum() / w.sum().clamp(min=1e-6)
        else:
            aux_loss = aux.mean()
        loss = loss + aux_entail_weight * aux_loss

    if rdrop_weight > 0 and out2 is not None:
        loss = loss + rdrop_weight * compute_symmetric_js_loss(
            out1["logits"], out2["logits"]
        )

    return loss


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    df: pd.DataFrame,
    tokenizer,
    arch: str,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    symmetric_eval: bool = True,
    autocast_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Predict 4-class logits for a dataframe using only text1 and text2."""
    model.eval()
    texts1 = df["text1"].tolist()
    texts2 = df["text2"].tolist()

    if arch == "equivariant":
        ab_enc = tokenizer(
            texts1, texts2, truncation=True, max_length=max_length, padding=False
        )
        ba_enc = tokenizer(
            texts2, texts1, truncation=True, max_length=max_length, padding=False
        )
        dataset = DualPairDataset(ab_enc, ba_enc)
        loader = DataLoader(
            dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=DualPairCollator(tokenizer),
        )
        all_logits = []
        for batch in loader:
            ab = {k: v.to(device) for k, v in batch["ab_inputs"].items()}
            ba = {k: v.to(device) for k, v in batch["ba_inputs"].items()}
            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                out = model(ab, ba)
            all_logits.append(out["logits"].float().cpu())
        return torch.cat(all_logits, dim=0)

    # Standard cross-encoder
    from transformers import DataCollatorWithPadding

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def _run_single(t1: list[str], t2: list[str]) -> torch.Tensor:
        enc = tokenizer(t1, t2, truncation=True, max_length=max_length, padding=False)
        loader = DataLoader(
            EvalSingleDataset(enc),
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=collator,
        )
        chunks = []
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                logits = model(**inputs).logits
            chunks.append(logits.float().cpu())
        return torch.cat(chunks, dim=0)

    logits_fwd = _run_single(texts1, texts2)
    if not symmetric_eval:
        return logits_fwd

    logits_rev = _run_single(texts2, texts1)
    perm = torch.tensor(REV_PERM, dtype=torch.long)
    return 0.5 * (logits_fwd + logits_rev[:, perm])


def write_predictions(path: Path, instance_ids, labels) -> None:
    """Write official two-column instance_id,label CSV."""
    instance_ids = list(instance_ids)
    labels = list(labels)
    assert len(instance_ids) == len(labels)
    assert len(set(instance_ids)) == len(instance_ids)
    frame = pd.DataFrame({"instance_id": instance_ids, "label": labels})
    frame.to_csv(path, index=False)


def score_predictions_in_memory(
    gold_path: Path, instance_ids, prediction_labels: list[str]
) -> dict[str, float]:
    """Run the official scorer on a temporary prediction file and return key metrics."""
    from evaluation_functions.scorer import score_files

    with tempfile.TemporaryDirectory() as tmpdir:
        pred_path = Path(tmpdir) / "preds.csv"
        write_predictions(pred_path, instance_ids, prediction_labels)
        report = score_files(
            gold_path, pred_path, output_dir=None, write_outputs=False
        )
    return {
        "weighted_f1": report.weighted_f1,
        "macro_f1": report.classification.macro_f1,
        "accuracy": report.classification.accuracy,
        "soft_cons": report.soft_cons,
        "hard_cons": report.hard_cons,
    }


def score_dataframe_predictions(
    val_df: pd.DataFrame, prediction_labels: list[str]
) -> dict[str, float]:
    """Score an arbitrary DataFrame fold split using official metrics."""
    from evaluation_functions.metrics import compute_evaluation
    from evaluation_functions.schemas import GoldInstance

    gold_by_id: dict[str, GoldInstance] = {}
    predicted_map: dict[str, str] = {}
    for row, pred in zip(val_df.itertuples(index=False), prediction_labels):
        iid = str(row.instance_id).strip()
        rid = str(getattr(row, "reverse_pair_id", "")).strip() or None
        pid = str(getattr(row, "pair_id", "")).strip() or iid
        gold_by_id[iid] = GoldInstance(
            instance_id=iid,
            pair_id=pid,
            reverse_pair_id=rid,
            label=str(row.label).strip(),
        )
        predicted_map[iid] = pred

    # Guard: if a fold happens to have no reversible pairs (rare), fall back to classification
    has_pairs = any(g.reverse_pair_id is not None for g in gold_by_id.values())
    if not has_pairs:
        from sklearn.metrics import accuracy_score, f1_score

        y_true = [g.label for g in gold_by_id.values()]
        y_pred = [predicted_map[k] for k in gold_by_id]
        return {
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "soft_cons": 0.0,
            "hard_cons": 0.0,
        }

    report = compute_evaluation(gold_by_id, predicted_map)
    return {
        "weighted_f1": report.weighted_f1,
        "macro_f1": report.classification.macro_f1,
        "accuracy": report.classification.accuracy,
        "soft_cons": report.soft_cons,
        "hard_cons": report.hard_cons,
    }


def selection_score(metrics: dict[str, float], select_metric: str) -> float:
    """Compute scalar checkpoint selection score."""
    if select_metric == "composite":
        return 0.5 * metrics["weighted_f1"] + 0.5 * metrics["hard_cons"]
    return metrics[select_metric]


def build_model_and_tokenizer(args: argparse.Namespace):
    """Instantiate tokenizer and either equivariant or standard cross-encoder."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.arch == "equivariant":
        model = EquivariantDiCoCrossEncoder(
            model_name=args.model,
            use_nli_head=not args.no_nli_init,
            hidden_dim=args.head_hidden_dim,
            dropout=args.dropout,
            multi_sample_dropout=args.multi_sample_dropout,
            gradient_checkpointing=args.gradient_checkpointing,
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model,
            num_labels=len(LABELS),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        )
        if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
    return model, tokenizer


def train_one_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
    autocast_dtype: Optional[torch.dtype],
    fold_idx: Optional[int] = None,
    val_gold_path: Optional[Path] = None,
    extra_eval_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Train one model on train_df, select best checkpoint on val_df, return logits & metrics."""
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    model, tokenizer = build_model_and_tokenizer(args)
    if autocast_dtype is None:
        model.float()
    model.to(device)

    if args.arch == "equivariant":
        pair_df = build_unique_pair_records(train_df, neg_weight=args.neg_weight)
        ab_enc = tokenizer(
            pair_df["text1"].tolist(),
            pair_df["text2"].tolist(),
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        ba_enc = tokenizer(
            pair_df["text2"].tolist(),
            pair_df["text1"].tolist(),
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        train_labels = [LABEL2ID[lbl] for lbl in pair_df["label"].tolist()]
        train_weights = pair_df["weight"].tolist()
        train_dataset = DualPairDataset(
            ab_enc, ba_enc, labels=train_labels, weights=train_weights
        )
        collator = DualPairCollator(tokenizer)
    else:
        work_df = augment_negative_reverse(train_df) if args.augment_neg_reverse else train_df
        groups, _ = build_standard_groups(work_df, keep_both=(args.method != "A"))
        enc = tokenizer(
            work_df["text1"].tolist(),
            work_df["text2"].tolist(),
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        train_labels = [LABEL2ID[lbl] for lbl in work_df["label"].tolist()]
        train_dataset = StandardGroupedDataset(groups, enc, train_labels)
        collator = StandardGroupedCollator(tokenizer)

    generator = torch.Generator()
    generator.manual_seed(args.seed + (fold_idx or 0))
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )

    param_groups = build_optimizer_grouped_parameters(
        model,
        lr=args.lr,
        weight_decay=args.wd,
        llrd=args.llrd,
        head_lr_mult=args.head_lr_mult,
    )
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(args.warmup * total_steps)
    if args.scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

    use_scaler = autocast_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = float("-inf")
    best_state: Optional[dict[str, torch.Tensor]] = None
    best_val_logits: Optional[torch.Tensor] = None
    best_metrics: Optional[dict[str, float]] = None
    best_epoch = 0
    history: list[dict[str, Any]] = []

    tag = f"[Fold {fold_idx}] " if fold_idx is not None else ""

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                if args.arch == "equivariant":
                    ab = {k: v.to(device) for k, v in batch["ab_inputs"].items()}
                    ba = {k: v.to(device) for k, v in batch["ba_inputs"].items()}
                    labels = batch["labels"].to(device)
                    weights = batch["weights"].to(device)
                    out1 = model(ab, ba)
                    out2 = model(ab, ba) if args.rdrop_weight > 0 else None
                    loss = compute_equivariant_loss(
                        out1,
                        labels,
                        weights,
                        label_smoothing=args.label_smoothing,
                        aux_entail_weight=args.aux_entail_weight,
                        out2=out2,
                        rdrop_weight=args.rdrop_weight,
                    )
                else:
                    inputs = {k: v.to(device) for k, v in batch["model_inputs"].items()}
                    pair_indices = batch["pair_indices"].to(device)
                    out1 = model(**inputs)
                    loss = F.cross_entropy(
                        out1.logits.float(),
                        inputs["labels"],
                        label_smoothing=args.label_smoothing,
                    )
                    if args.lam > 0 and args.consistency_loss != "none":
                        loss = loss + args.lam * compute_consistency_penalty(
                            out1.logits, pair_indices, args.consistency_loss
                        )
                    if args.rdrop_weight > 0:
                        out2 = model(**inputs)
                        loss2 = F.cross_entropy(
                            out2.logits.float(),
                            inputs["labels"],
                            label_smoothing=args.label_smoothing,
                        )
                        loss = 0.5 * (loss + loss2) + args.rdrop_weight * compute_symmetric_js_loss(
                            out1.logits, out2.logits
                        )

            scaled_loss = loss / args.grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            total_loss += float(loss.item())
            steps += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                if args.max_grad_norm > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = total_loss / max(1, steps)
        val_logits = predict_logits(
            model,
            val_df,
            tokenizer,
            arch=args.arch,
            max_length=args.max_length,
            eval_batch_size=args.eval_batch_size,
            device=device,
            symmetric_eval=args.symmetric_eval,
            autocast_dtype=autocast_dtype,
        )
        pred_ids = torch.argmax(val_logits, dim=-1).tolist()
        pred_labels = [ID2LABEL[int(i)] for i in pred_ids]

        if val_gold_path is not None:
            metrics = score_predictions_in_memory(
                val_gold_path, val_df["instance_id"], pred_labels
            )
        else:
            metrics = score_dataframe_predictions(val_df, pred_labels)

        sel = selection_score(metrics, args.select_metric)
        history.append({"epoch": epoch, "train_loss": avg_loss, **metrics, "selection": sel})
        print(
            f"{tag}Epoch {epoch}/{args.epochs}: loss={avg_loss:.4f} "
            f"wf1={metrics['weighted_f1']:.4f} mf1={metrics['macro_f1']:.4f} "
            f"soft={metrics['soft_cons']:.4f} hard={metrics['hard_cons']:.4f} sel={sel:.4f}"
        )

        if sel > best_score:
            best_score = sel
            best_epoch = epoch
            best_metrics = metrics
            best_val_logits = val_logits.clone()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_logits is not None and best_metrics is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    extra_logits = None
    if extra_eval_df is not None:
        extra_logits = predict_logits(
            model,
            extra_eval_df,
            tokenizer,
            arch=args.arch,
            max_length=args.max_length,
            eval_batch_size=args.eval_batch_size,
            device=device,
            symmetric_eval=args.symmetric_eval,
            autocast_dtype=autocast_dtype,
        )

    test_logits = None
    if test_df is not None:
        test_logits = predict_logits(
            model,
            test_df,
            tokenizer,
            arch=args.arch,
            max_length=args.max_length,
            eval_batch_size=args.eval_batch_size,
            device=device,
            symmetric_eval=args.symmetric_eval,
            autocast_dtype=autocast_dtype,
        )

    return {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "val_logits": best_val_logits,
        "extra_logits": extra_logits,
        "test_logits": test_logits,
        "history": history,
        "best_state": best_state if args.save_model else None,
    }


def run_official_scorer(gold_path: Path, prediction_path: Path, output_dir: Path) -> dict[str, float]:
    """Run evaluation_functions CLI and return parsed summary metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "evaluation_functions",
        "--gold",
        str(gold_path),
        "--predictions",
        str(prediction_path),
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    with (output_dir / "scores.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {
        "weighted_f1": payload["classification"]["weighted_f1"],
        "macro_f1": payload["classification"]["macro_f1"],
        "accuracy": payload["classification"]["accuracy"],
        "soft_cons": payload["consistency"]["soft_cons"],
        "hard_cons": payload["consistency"]["hard_cons"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train advanced DiCo-NLI models.")
    parser.add_argument("--arch", choices=["standard", "equivariant"], default="equivariant")
    parser.add_argument("--method", choices=["A", "B", "C", "EQ"], default="EQ")
    parser.add_argument("--model", type=str, default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--train", type=Path, default=Path("final_data/train/dico_nli_train_track1_reference.csv"))
    parser.add_argument("--dev", type=Path, default=Path("final_data/dev/dico_nli_dev_track1_reference.csv"))
    parser.add_argument("--test", type=Path, default=None, help="Optional unlabeled test CSV.")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=0, help="0=single train/dev; >=2=StratifiedGroupKFold CV")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head_lr_mult", type=float, default=3.0)
    parser.add_argument("--llrd", type=float, default=0.95)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--scheduler", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--head_hidden_dim", type=int, default=512)
    parser.add_argument("--multi_sample_dropout", type=int, default=5)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--aux_entail_weight", type=float, default=0.5)
    parser.add_argument("--rdrop_weight", type=float, default=0.0)
    parser.add_argument("--neg_weight", type=float, default=1.25)

    parser.add_argument("--consistency_loss", choices=["none", "mse", "js", "logit_mse"], default="js")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--augment_neg_reverse", action="store_true")
    parser.add_argument("--no_symmetric_eval", dest="symmetric_eval", action="store_false")
    parser.set_defaults(symmetric_eval=True)
    parser.add_argument("--no_nli_init", action="store_true")

    parser.add_argument(
        "--select_metric",
        choices=["composite", "weighted_f1", "hard_cons", "macro_f1"],
        default="composite",
    )
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--save_logits", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no_log", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_path = args.train.resolve()
    dev_path = args.dev.resolve()
    test_path = args.test.resolve() if args.test is not None else None
    out_dir = args.out_dir.resolve()

    scores_txt = out_dir / "scores" / "scores.txt"
    if scores_txt.exists() and not args.force:
        print(f"Skipping: {scores_txt} already exists (use --force to re-run).")
        return

    set_all_seeds(args.seed)
    train_df = load_rich_csv(train_path, require_label=True)
    dev_df = load_rich_csv(dev_path, require_label=True)
    test_df = load_rich_csv(test_path, require_label=False) if test_path is not None else None

    assert dev_df["instance_id"].is_unique, "Duplicate dev instance_id"
    assert set(train_df["label"]) <= set(LABELS)
    assert set(dev_df["label"]) <= set(LABELS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "bf16" and device.type == "cuda":
        autocast_dtype = torch.bfloat16
    elif args.precision == "fp16" and device.type == "cuda":
        autocast_dtype = torch.float16
    else:
        autocast_dtype = None

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | precision: {args.precision} | arch: {args.arch} | model: {args.model}")

    if args.n_folds >= 2:
        groups = infer_pair_groups(train_df)
        splitter = StratifiedGroupKFold(
            n_splits=args.n_folds, shuffle=True, random_state=args.seed
        )
        oof_logits = torch.zeros((len(train_df), len(LABELS)), dtype=torch.float32)
        dev_logits_sum = torch.zeros((len(dev_df), len(LABELS)), dtype=torch.float32)
        test_logits_sum = (
            torch.zeros((len(test_df), len(LABELS)), dtype=torch.float32)
            if test_df is not None
            else None
        )
        fold_summaries = []

        for fold_idx, (tr_idx, va_idx) in enumerate(
            splitter.split(train_df, train_df["label"], groups), start=1
        ):
            print(f"\n=== Fold {fold_idx}/{args.n_folds} ===")
            tr_fold = train_df.iloc[tr_idx].reset_index(drop=True)
            va_fold = train_df.iloc[va_idx].reset_index(drop=True)

            res = train_one_split(
                tr_fold,
                va_fold,
                args,
                device=device,
                autocast_dtype=autocast_dtype,
                fold_idx=fold_idx,
                val_gold_path=None,
                extra_eval_df=dev_df,
                test_df=test_df,
            )
            oof_logits[va_idx] = res["val_logits"]
            assert res["extra_logits"] is not None
            dev_logits_sum += res["extra_logits"]
            if test_logits_sum is not None and res["test_logits"] is not None:
                test_logits_sum += res["test_logits"]

            pd.DataFrame(res["history"]).to_csv(
                out_dir / f"history_fold{fold_idx}.csv", index=False
            )
            fold_summaries.append(
                {"fold": fold_idx, "best_epoch": res["best_epoch"], **res["best_metrics"]}
            )
            if args.save_model and res["best_state"] is not None:
                torch.save(res["best_state"], out_dir / f"model_fold{fold_idx}.pt")

        dev_logits = dev_logits_sum / args.n_folds
        test_logits = (test_logits_sum / args.n_folds) if test_logits_sum is not None else None
        oof_preds = [ID2LABEL[int(i)] for i in torch.argmax(oof_logits, dim=-1).tolist()]
        oof_metrics = score_predictions_in_memory(train_path, train_df["instance_id"], oof_preds)
        print(
            f"\nOOF ({args.n_folds}-fold) | wf1={oof_metrics['weighted_f1']:.4f} "
            f"mf1={oof_metrics['macro_f1']:.4f} soft={oof_metrics['soft_cons']:.4f} "
            f"hard={oof_metrics['hard_cons']:.4f}"
        )
        best_epoch = int(round(np.mean([f["best_epoch"] for f in fold_summaries])))
    else:
        res = train_one_split(
            train_df,
            dev_df,
            args,
            device=device,
            autocast_dtype=autocast_dtype,
            fold_idx=None,
            val_gold_path=dev_path,
            extra_eval_df=None,
            test_df=test_df,
        )
        dev_logits = res["val_logits"]
        test_logits = res["test_logits"]
        oof_logits = None
        oof_metrics = None
        fold_summaries = None
        best_epoch = res["best_epoch"]
        pd.DataFrame(res["history"]).to_csv(out_dir / "history.csv", index=False)
        if args.save_model and res["best_state"] is not None:
            torch.save(res["best_state"], out_dir / "model.pt")

    dev_pred_ids = torch.argmax(dev_logits, dim=-1).tolist()
    dev_pred_labels = [ID2LABEL[int(i)] for i in dev_pred_ids]
    dev_pred_path = out_dir / "dev_predictions.csv"
    write_predictions(dev_pred_path, dev_df["instance_id"], dev_pred_labels)

    final_metrics = run_official_scorer(dev_path, dev_pred_path, out_dir / "scores")

    if args.save_logits:
        np.savez(
            out_dir / "dev_logits.npz",
            instance_id=np.asarray(dev_df["instance_id"].tolist(), dtype=str),
            logits=dev_logits.numpy(),
        )
        if oof_logits is not None:
            np.savez(
                out_dir / "oof_logits.npz",
                instance_id=np.asarray(train_df["instance_id"].tolist(), dtype=str),
                logits=oof_logits.numpy(),
            )
        if test_logits is not None and test_df is not None:
            np.savez(
                out_dir / "test_logits.npz",
                instance_id=np.asarray(test_df["instance_id"].tolist(), dtype=str),
                logits=test_logits.numpy(),
            )

    if test_logits is not None and test_df is not None:
        test_pred_labels = [ID2LABEL[int(i)] for i in torch.argmax(test_logits, dim=-1).tolist()]
        write_predictions(out_dir / "test_predictions.csv", test_df["instance_id"], test_pred_labels)

    config = {
        "track": TRACK,
        "arch": args.arch,
        "method": args.method,
        "model": args.model,
        "seed": args.seed,
        "n_folds": args.n_folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "lr": args.lr,
        "head_lr_mult": args.head_lr_mult,
        "llrd": args.llrd,
        "wd": args.wd,
        "warmup": args.warmup,
        "scheduler": args.scheduler,
        "dropout": args.dropout,
        "head_hidden_dim": args.head_hidden_dim,
        "multi_sample_dropout": args.multi_sample_dropout,
        "label_smoothing": args.label_smoothing,
        "aux_entail_weight": args.aux_entail_weight,
        "rdrop_weight": args.rdrop_weight,
        "neg_weight": args.neg_weight,
        "consistency_loss": args.consistency_loss,
        "lam": args.lam,
        "augment_neg_reverse": args.augment_neg_reverse,
        "symmetric_eval": args.symmetric_eval,
        "nli_init": not args.no_nli_init,
        "select_metric": args.select_metric,
        "precision": args.precision,
        "best_epoch": best_epoch,
        "oof_metrics": oof_metrics,
        "fold_summaries": fold_summaries,
        "dev_metrics": final_metrics,
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    run_name = args.run_name or f"{args.arch}_{args.method}_{Path(args.model).name}_seed{args.seed}"
    if not args.no_log:
        append_experiment_row(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_name": run_name,
                "track": TRACK,
                "method": f"{args.arch}:{args.method}",
                "backbone": args.model,
                "seed": args.seed,
                "lam": args.lam if args.arch == "standard" else args.aux_entail_weight,
                "lr": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size * args.grad_accum,
                "max_length": args.max_length,
                "dev_weighted_f1": final_metrics["weighted_f1"],
                "dev_soft_cons": final_metrics["soft_cons"],
                "dev_hard_cons": final_metrics["hard_cons"],
                "dev_macro_f1": final_metrics["macro_f1"],
                "dev_accuracy": final_metrics["accuracy"],
                "config_path": str(out_dir / "config.json"),
                "predictions_path": str(dev_pred_path),
            }
        )

    print(
        f"\nFINAL DEV | weighted_f1={final_metrics['weighted_f1']:.4f} "
        f"macro_f1={final_metrics['macro_f1']:.4f} "
        f"acc={final_metrics['accuracy']:.4f} "
        f"soft_cons={final_metrics['soft_cons']:.4f} "
        f"hard_cons={final_metrics['hard_cons']:.4f}"
    )


if __name__ == "__main__":
    main()
