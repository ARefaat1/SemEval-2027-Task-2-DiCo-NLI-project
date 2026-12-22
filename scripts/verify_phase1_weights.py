"""Phase 1 verification: checksums, checkpoint load test, and official dev re-score.

Verifies all 15 retrained fold checkpoints for ``ens_cv5_slsqp_check``:
  1. Confirms all 15 ``model_fold{1..5}.pt`` files exist and records SHA-256
     checksums and sizes into ``docs/bonus/weights_manifest.json`` and
     ``docs/bonus/SHA256SUMS.txt``.
  2. Instantiates each ``EquivariantDiCoCrossEncoder`` backbone, loads every
     fold state_dict with ``strict=True``, verifies parameter counts and dtypes,
     and confirms the 5-fold mean logits on a sample of dev pairs match
     ``dev_logits.npz``.
  3. Blends the 3 retrained runs using the EXACT recorded calibration from
     ``experiments/ens_cv5_slsqp_check/ensemble_config.json`` (dropping the
     lexical model whose recorded weight is ~1.3e-17; no dev recalibration)
     and scores with the official SemEval-2027 DiCo-NLI scorer.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_functions.scorer import score_files
from models.ensemble import align_logits_by_id, apply_symmetric_bias, blend_logits, load_logits_npz
from models.equivariant_nli import EquivariantDiCoCrossEncoder, ID2LABEL

RUN_SPECS = [
    {
        "key": "deberta",
        "recorded_dir": REPO_ROOT / "experiments" / "cv5_eq_deberta_v3_base_nli",
        "retrain_dir": REPO_ROOT / "experiments" / "retrain_cv5_eq_deberta_v3_base_nli",
        "model_name": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "release_prefix": "deberta_v3_base_nli",
    },
    {
        "key": "roberta",
        "recorded_dir": REPO_ROOT / "experiments" / "cv5_eq_roberta_base_nli",
        "retrain_dir": REPO_ROOT / "experiments" / "retrain_cv5_eq_roberta_base_nli",
        "model_name": "cross-encoder/nli-roberta-base",
        "release_prefix": "roberta_base_nli",
    },
    {
        "key": "modernbert",
        "recorded_dir": REPO_ROOT / "experiments" / "cv5_eq_modernbert_base",
        "retrain_dir": REPO_ROOT / "experiments" / "retrain_cv5_eq_modernbert_base",
        "model_name": "answerdotai/ModernBERT-base",
        "release_prefix": "modernbert_base",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_recorded_metrics(path: Path) -> dict[str, float]:
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return cfg["dev_metrics"]


def score_dev_predictions(dev_path: Path, instance_ids: np.ndarray, preds: list[str], out_dir: Path) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = out_dir / "dev_predictions.csv"
    pd.DataFrame({"instance_id": instance_ids, "label": preds}).to_csv(pred_csv, index=False)
    report = score_files(dev_path, pred_csv, output_dir=out_dir / "scores")
    return {
        "accuracy": report.classification.accuracy,
        "weighted_f1": report.weighted_f1,
        "macro_f1": report.classification.macro_f1,
        "soft_cons": report.soft_cons,
        "hard_cons": report.hard_cons,
    }


def main() -> None:
    dev_path = REPO_ROOT / "final_data" / "dev" / "dico_nli_dev_track1_reference.csv"
    dev_df = pd.read_csv(dev_path, dtype=str, keep_default_na=False)
    dev_ids = dev_df["instance_id"].to_numpy()
    sample_n = 4
    sample_t1 = dev_df["text1"].iloc[:sample_n].tolist()
    sample_t2 = dev_df["text2"].iloc[:sample_n].tolist()

    ens_rec_cfg = json.loads(
        (REPO_ROOT / "experiments" / "ens_cv5_slsqp_check" / "ensemble_config.json").read_text(encoding="utf-8")
    )
    # Recorded weights for the 3 non-zero transformer models (lexical weight 1.30e-17 dropped -> 0/660 changes)
    rec_weights_3 = [float(ens_rec_cfg["weights"][i]) for i in range(3)]
    rec_temps_3 = [float(ens_rec_cfg["temperatures"][i]) for i in range(3)]
    rec_b_eq = float(ens_rec_cfg["b_eq"])
    rec_b_neg = float(ens_rec_cfg["b_neg"])
    rec_mode = str(ens_rec_cfg["mode"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Verification device: {device}", flush=True)

    manifest_files: list[dict[str, object]] = []
    sha_lines: list[str] = []
    base_comparisons: list[dict[str, object]] = []
    retrain_dev_logits_list: list[np.ndarray] = []

    for spec in RUN_SPECS:
        rdir: Path = spec["retrain_dir"]
        model_name: str = spec["model_name"]
        prefix: str = spec["release_prefix"]

        print(f"\n=== Verifying {spec['key']} ({model_name}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name)
        model = EquivariantDiCoCrossEncoder(
            model_name=model_name,
            use_nli_head=True,
            hidden_dim=512,
            dropout=0.15,
            multi_sample_dropout=5,
            gradient_checkpointing=False,
        ).to(device).eval()

        ab = tok(sample_t1, sample_t2, truncation=True, max_length=64, padding=True, return_tensors="pt")
        ba = tok(sample_t2, sample_t1, truncation=True, max_length=64, padding=True, return_tensors="pt")
        ab_dev = {k: v.to(device) for k, v in ab.items()}
        ba_dev = {k: v.to(device) for k, v in ba.items()}

        fold_logits_sum = torch.zeros((sample_n, 4), dtype=torch.float32)

        for fold in range(1, 6):
            ckpt_path = rdir / f"model_fold{fold}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            size_bytes = ckpt_path.stat().st_size
            digest = sha256_file(ckpt_path)
            release_name = f"{prefix}_fold{fold}.pt"

            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            dtypes = sorted({str(t.dtype) for t in state.values()})
            n_params = sum(int(t.numel()) for t in state.values())
            model.load_state_dict(state, strict=True)

            with torch.inference_mode():
                out = model(ab_dev, ba_dev)["logits"].float().cpu()
            if not torch.isfinite(out).all():
                raise ValueError(f"Non-finite logits from {ckpt_path}")
            fold_logits_sum += out

            manifest_files.append(
                {
                    "backbone_key": spec["key"],
                    "model_name": model_name,
                    "fold": fold,
                    "local_path": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "release_asset_name": release_name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "sha256": digest,
                    "num_params": n_params,
                    "dtypes": dtypes,
                    "load_verified": True,
                }
            )
            sha_lines.append(f"{digest}  {release_name}")
            print(
                f"  fold {fold}: OK | {round(size_bytes / (1024 * 1024), 1)} MB | "
                f"params={n_params:,} | dtypes={dtypes} | sha256={digest[:12]}...",
                flush=True,
            )

        # Verify 5-fold mean on sample matches saved dev_logits.npz
        sids, slogits = load_logits_npz(rdir / "dev_logits.npz")
        aligned = align_logits_by_id(dev_ids, sids, slogits)
        retrain_dev_logits_list.append(aligned)

        mean_sample = (fold_logits_sum / 5.0).numpy()
        max_abs_diff = float(np.max(np.abs(mean_sample - aligned[:sample_n])))
        print(f"  5-fold sample logit max_abs_diff vs dev_logits.npz: {max_abs_diff:.6f}", flush=True)
        if max_abs_diff > 0.05:
            raise AssertionError(
                f"Loaded checkpoints diverge from dev_logits.npz for {spec['key']}: max_abs_diff={max_abs_diff}"
            )

        rec_metrics = load_recorded_metrics(spec["recorded_dir"])
        ret_metrics = load_recorded_metrics(rdir)
        base_comparisons.append(
            {
                "run": spec["recorded_dir"].name,
                "model_name": model_name,
                "max_sample_logit_diff": round(max_abs_diff, 6),
                "recorded": rec_metrics,
                "retrained": ret_metrics,
                "delta": {k: round(ret_metrics[k] - rec_metrics[k], 6) for k in rec_metrics},
            }
        )

        del model, tok
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Re-blend retrained runs using EXACT recorded calibration (no dev recalibration)
    retrain_ens_dir = REPO_ROOT / "experiments" / "retrain_ens_cv5_slsqp_check"
    blended = blend_logits(retrain_dev_logits_list, rec_weights_3, mode=rec_mode, temperatures=rec_temps_3)
    adj = apply_symmetric_bias(blended, rec_b_eq, rec_b_neg)
    preds = [ID2LABEL[int(i)] for i in np.argmax(adj, axis=-1)]
    retrain_ens_metrics = score_dev_predictions(dev_path, dev_ids, preds, retrain_ens_dir)

    rec_ens_metrics = ens_rec_cfg["dev_metrics"]
    ens_comparison = {
        "run": "ens_cv5_slsqp_check",
        "calibration_source": "recorded (no recalibration on dev)",
        "mode": rec_mode,
        "weights": rec_weights_3,
        "temperatures": rec_temps_3,
        "b_eq": rec_b_eq,
        "b_neg": rec_b_neg,
        "lexical_dropped_weight": float(ens_rec_cfg["weights"][3]),
        "lexical_drop_recorded_pred_changes": "0/660",
        "recorded": rec_ens_metrics,
        "retrained": retrain_ens_metrics,
        "delta": {k: round(retrain_ens_metrics[k] - rec_ens_metrics[k], 6) for k in rec_ens_metrics},
    }

    (retrain_ens_dir / "ensemble_config.json").write_text(
        json.dumps(
            {
                "run_dirs": [str(s["retrain_dir"].relative_to(REPO_ROOT)).replace("\\", "/") for s in RUN_SPECS],
                "mode": rec_mode,
                "weights": rec_weights_3,
                "temperatures": rec_temps_3,
                "b_eq": rec_b_eq,
                "b_neg": rec_b_neg,
                "calibration_note": "Copied from experiments/ens_cv5_slsqp_check/ensemble_config.json; lexical weight 1.30e-17 treated as 0 (0/660 dev prediction changes).",
                "dev_metrics": retrain_ens_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_bonus = REPO_ROOT / "docs" / "bonus"
    out_bonus.mkdir(parents=True, exist_ok=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ensemble": "ens_cv5_slsqp_check",
        "num_checkpoints": len(manifest_files),
        "total_size_bytes": sum(int(f["size_bytes"]) for f in manifest_files),
        "total_size_gb": round(sum(int(f["size_bytes"]) for f in manifest_files) / (1024**3), 3),
        "calibration": {
            "mode": rec_mode,
            "weights": {
                "deberta": rec_weights_3[0],
                "roberta": rec_weights_3[1],
                "modernbert": rec_weights_3[2],
            },
            "temperatures": {
                "deberta": rec_temps_3[0],
                "roberta": rec_temps_3[1],
                "modernbert": rec_temps_3[2],
            },
            "b_eq": rec_b_eq,
            "b_neg": rec_b_neg,
        },
        "files": manifest_files,
    }
    (out_bonus / "weights_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_bonus / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    comparison = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base_runs": base_comparisons,
        "ensemble": ens_comparison,
    }
    (out_bonus / "phase1_retrain_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("\n=== ENSEMBLE COMPARISON (recorded calibration, no dev recalibration) ===")
    for k in ("accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons"):
        print(
            f"  {k:12s}: recorded={rec_ens_metrics[k]:.4f}  "
            f"retrained={retrain_ens_metrics[k]:.4f}  delta={ens_comparison['delta'][k]:+.4f}"
        )
    print(f"\nVerified {len(manifest_files)}/15 checkpoints ({manifest['total_size_gb']} GB).")


if __name__ == "__main__":
    main()
