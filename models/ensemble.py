"""Multi-model logit ensembling and OOF-calibrated post-processing for DiCo-NLI.

Combines dev/test/oof logits from diverse trained models while strictly
preserving Z_2 directional equivariance (b_FWD == b_BWD).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from common.data import LABELS
from common.logging_utils import append_experiment_row
from evaluation_functions.scorer import score_files
from models.equivariant_nli import ID2LABEL

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_logits_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load instance_id array and (N, 4) float64 logits from an .npz file."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return data["instance_id"].astype(str), data["logits"].astype(np.float64)
    except ValueError:
        with np.load(path, allow_pickle=True) as data:
            return data["instance_id"].astype(str), data["logits"].astype(np.float64)


def align_logits_by_id(
    target_ids: np.ndarray, source_ids: np.ndarray, logits: np.ndarray
) -> np.ndarray:
    """Reorder logits rows to match target_ids."""
    if np.array_equal(target_ids, source_ids):
        return logits
    index_map = {iid: idx for idx, iid in enumerate(source_ids.tolist())}
    order = [index_map[iid] for iid in target_ids.tolist()]
    return logits[order]


def blend_logits(
    logits_list: list[np.ndarray],
    weights: list[float],
    mode: str = "logits",
    temperatures: Optional[list[float]] = None,
) -> np.ndarray:
    """Combine multiple (N, 4) logit arrays using weighted logit or prob averaging."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    temps = temperatures if temperatures is not None else [1.0] * len(logits_list)

    if mode == "logits":
        out = np.zeros_like(logits_list[0], dtype=np.float64)
        for wi, zi, ti in zip(w, logits_list, temps):
            out += wi * (zi / max(ti, 1e-4))
        return out
    if mode == "probs":
        probs = np.zeros_like(logits_list[0], dtype=np.float64)
        for wi, zi, ti in zip(w, logits_list, temps):
            probs += wi * softmax(zi / max(ti, 1e-4), axis=-1)
        return np.log(np.clip(probs, 1e-9, 1.0))
    raise ValueError(f"Unknown blend mode: {mode}")


def apply_symmetric_bias(
    logits: np.ndarray, b_eq: float, b_neg: float
) -> np.ndarray:
    """Apply directionally-symmetric class offsets [b_eq, 0, 0, b_neg]."""
    bias = np.array([b_eq, 0.0, 0.0, b_neg], dtype=np.float64)
    return logits + bias[None, :]


def fit_oof_calibration(
    oof_logits_list: list[np.ndarray],
    gold_df: pd.DataFrame,
    gold_path: Path,
    mode: str = "logits",
) -> dict[str, object]:
    """Fit ensemble weights + symmetric class bias strictly on OOF predictions."""
    y_true = np.array([LABELS.index(lbl) for lbl in gold_df["label"].tolist()], dtype=np.int64)
    n_models = len(oof_logits_list)

    # 1. Fit per-model scalar temperature independently (1D convex NLL)
    temps = []
    for z in oof_logits_list:
        def nll_t(params, z_cur=z):
            t = float(np.exp(np.clip(params[0], -1.5, 1.5)))
            probs = softmax(z_cur / t, axis=-1)
            return -float(np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-9, 1.0))))

        res_t = minimize(nll_t, x0=np.array([0.0]), method="Nelder-Mead")
        temps.append(float(np.exp(np.clip(res_t.x[0], -1.5, 1.5))))

    # 2. Fit simplex weights on temperature-calibrated predictions
    if n_models == 1:
        weights = [1.0]
    else:
        cal_probs = [softmax(z / t, axis=-1) for z, t in zip(oof_logits_list, temps)]
        cal_logits = [z / t for z, t in zip(oof_logits_list, temps)]

        def nll_w(w):
            w_norm = np.maximum(w, 0.0)
            w_norm = w_norm / max(w_norm.sum(), 1e-12)
            if mode == "probs":
                p = np.zeros_like(cal_probs[0])
                for wi, pi in zip(w_norm, cal_probs):
                    p += wi * pi
            else:
                z_blend = np.zeros_like(cal_logits[0])
                for wi, zi in zip(w_norm, cal_logits):
                    z_blend += wi * zi
                p = softmax(z_blend, axis=-1)
            return -float(np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-9, 1.0))))

        w0 = np.ones(n_models, dtype=np.float64) / n_models
        bounds = [(0.0, 1.0)] * n_models
        cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
        res_w = minimize(nll_w, x0=w0, method="SLSQP", bounds=bounds, constraints=cons)
        w_best = np.maximum(res_w.x, 0.0)
        weights = (w_best / max(w_best.sum(), 1e-12)).tolist()

    blended_oof = blend_logits(oof_logits_list, weights, mode=mode, temperatures=temps)

    # 2. Grid search symmetric bias (b_eq, b_neg) on OOF for composite official score
    best_obj = -1.0
    best_b_eq = 0.0
    best_b_neg = 0.0

    from evaluation_functions.metrics import compute_evaluation
    from evaluation_functions.schemas import GoldInstance

    gold_by_id = {
        str(r.instance_id): GoldInstance(
            instance_id=str(r.instance_id),
            pair_id=str(getattr(r, "pair_id", "") or r.instance_id),
            reverse_pair_id=str(getattr(r, "reverse_pair_id", "")).strip() or None,
            label=str(r.label),
        )
        for r in gold_df.itertuples(index=False)
    }
    ids_list = gold_df["instance_id"].tolist()

    for b_eq in np.linspace(-0.8, 0.8, 17):
        for b_neg in np.linspace(-1.4, 1.4, 29):
            adj = apply_symmetric_bias(blended_oof, float(b_eq), float(b_neg))
            pred_ids = np.argmax(adj, axis=-1)
            pred_map = {iid: ID2LABEL[int(p)] for iid, p in zip(ids_list, pred_ids)}
            rep = compute_evaluation(gold_by_id, pred_map, max_pair_errors=0)
            obj = 0.5 * rep.weighted_f1 + 0.5 * rep.hard_cons
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_b_eq = float(b_eq)
                best_b_neg = float(b_neg)

    return {
        "weights": weights,
        "temperatures": temps,
        "b_eq": best_b_eq,
        "b_neg": best_b_neg,
        "oof_composite": best_obj,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble and calibrate DiCo-NLI runs.")
    parser.add_argument("--run_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--mode", choices=["logits", "probs"], default="logits")
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("final_data/train/dico_nli_train_track1_reference.csv"),
    )
    parser.add_argument(
        "--dev",
        type=Path,
        default=Path("final_data/dev/dico_nli_dev_track1_reference.csv"),
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default="ensemble")
    parser.add_argument("--calibrate_oof", action="store_true")
    parser.add_argument("--no_log", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_path = args.dev.resolve()
    train_path = args.train.resolve()

    dev_df = pd.read_csv(dev_path, dtype=str, keep_default_na=False)
    dev_ids = dev_df["instance_id"].to_numpy()

    dev_logits_list = []
    for rdir in args.run_dirs:
        sids, slogits = load_logits_npz(rdir / "dev_logits.npz")
        dev_logits_list.append(align_logits_by_id(dev_ids, sids, slogits))

    if args.calibrate_oof and all((rdir / "oof_logits.npz").exists() for rdir in args.run_dirs):
        train_df = pd.read_csv(train_path, dtype=str, keep_default_na=False)
        train_ids = train_df["instance_id"].to_numpy()
        oof_list = []
        for rdir in args.run_dirs:
            oids, ologits = load_logits_npz(rdir / "oof_logits.npz")
            oof_list.append(align_logits_by_id(train_ids, oids, ologits))
        cal = fit_oof_calibration(oof_list, train_df, train_path, mode=args.mode)
        weights = cal["weights"]
        temps = cal["temperatures"]
        b_eq = cal["b_eq"]
        b_neg = cal["b_neg"]
        print("OOF-calibrated parameters:", cal)
    else:
        weights = args.weights if args.weights is not None else [1.0] * len(args.run_dirs)
        assert len(weights) == len(args.run_dirs)
        temps = [1.0] * len(args.run_dirs)
        b_eq, b_neg = 0.0, 0.0

    blended_dev = blend_logits(dev_logits_list, weights, mode=args.mode, temperatures=temps)
    adj_dev = apply_symmetric_bias(blended_dev, b_eq, b_neg)
    dev_preds = [ID2LABEL[int(i)] for i in np.argmax(adj_dev, axis=-1)]

    dev_pred_path = out_dir / "dev_predictions.csv"
    pd.DataFrame({"instance_id": dev_ids, "label": dev_preds}).to_csv(dev_pred_path, index=False)

    report = score_files(dev_path, dev_pred_path, output_dir=out_dir / "scores")
    metrics = {
        "weighted_f1": report.weighted_f1,
        "macro_f1": report.classification.macro_f1,
        "accuracy": report.classification.accuracy,
        "soft_cons": report.soft_cons,
        "hard_cons": report.hard_cons,
    }

    # Also blend test_logits.npz if every run has one
    if all((rdir / "test_logits.npz").exists() for rdir in args.run_dirs):
        t0_ids, _ = load_logits_npz(args.run_dirs[0] / "test_logits.npz")
        test_list = []
        for rdir in args.run_dirs:
            tids, tlogits = load_logits_npz(rdir / "test_logits.npz")
            test_list.append(align_logits_by_id(t0_ids, tids, tlogits))
        blended_test = blend_logits(test_list, weights, mode=args.mode, temperatures=temps)
        adj_test = apply_symmetric_bias(blended_test, b_eq, b_neg)
        test_preds = [ID2LABEL[int(i)] for i in np.argmax(adj_test, axis=-1)]
        pd.DataFrame({"instance_id": t0_ids, "label": test_preds}).to_csv(
            out_dir / "test_predictions.csv", index=False
        )

    cfg = {
        "run_dirs": [str(p.resolve()) for p in args.run_dirs],
        "mode": args.mode,
        "weights": weights,
        "temperatures": temps,
        "b_eq": b_eq,
        "b_neg": b_neg,
        "dev_metrics": metrics,
    }
    (out_dir / "ensemble_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if not args.no_log:
        append_experiment_row(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_name": args.run_name,
                "track": 1,
                "method": f"ensemble:{args.mode}",
                "backbone": "+".join(p.name for p in args.run_dirs),
                "seed": 42,
                "lam": "",
                "lr": "",
                "epochs": "",
                "batch_size": "",
                "max_length": "",
                "dev_weighted_f1": metrics["weighted_f1"],
                "dev_soft_cons": metrics["soft_cons"],
                "dev_hard_cons": metrics["hard_cons"],
                "dev_macro_f1": metrics["macro_f1"],
                "dev_accuracy": metrics["accuracy"],
                "config_path": str(out_dir / "ensemble_config.json"),
                "predictions_path": str(dev_pred_path),
            }
        )

    print(
        f"ENSEMBLE DEV | weighted_f1={metrics['weighted_f1']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"acc={metrics['accuracy']:.4f} "
        f"soft_cons={metrics['soft_cons']:.4f} "
        f"hard_cons={metrics['hard_cons']:.4f}"
    )


if __name__ == "__main__":
    main()
