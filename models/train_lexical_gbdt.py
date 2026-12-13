"""Directionally-symmetric feature-engineered TF-IDF + GBDT/LR model for DiCo-NLI."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from common.data import LABELS
from common.logging_utils import append_experiment_row
from common.seeds import set_all_seeds
from evaluation_functions.scorer import score_files
from models.equivariant_nli import ID2LABEL, LABEL2ID, REV_PERM
from models.train_diconli import augment_negative_reverse, infer_pair_groups, load_rich_csv

NUM_RE = re.compile(r"\d+")
PREPS = {"in", "on", "at", "to", "from", "of", "for", "with", "against", "over", "under", "by", "out", "into", "through"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def extract_pair_features(df: pd.DataFrame) -> np.ndarray:
    """Extract directional + symmetric lexical/structural features from text1, text2."""
    feats = []
    for t1, t2 in zip(df["text1"].tolist(), df["text2"].tolist()):
        s1 = t1.lower().strip()
        s2 = t2.lower().strip()
        w1 = _tokens(s1)
        w2 = _tokens(s2)
        set1, set2 = set(w1), set(w2)

        len_c1, len_c2 = len(s1), len(s2)
        len_w1, len_w2 = len(w1), len(w2)
        inter = len(set1 & set2)
        union = len(set1 | set2)
        jaccard = inter / max(1, union)
        cov_1_in_2 = inter / max(1, len(set1))  # how much of text1 is in text2
        cov_2_in_1 = inter / max(1, len(set2))  # how much of text2 is in text1

        sub_2_in_1 = float(s2 in s1)
        sub_1_in_2 = float(s1 in s2)
        pref_match = float(s1.startswith(s2) or s2.startswith(s1))
        suff_match = float(s1.endswith(s2) or s2.endswith(s1))

        # Character 3-gram Jaccard
        g1 = {s1[i : i + 3] for i in range(max(0, len(s1) - 2))}
        g2 = {s2[i : i + 3] for i in range(max(0, len(s2) - 2))}
        char_jac = len(g1 & g2) / max(1, len(g1 | g2))
        char_cov_2_in_1 = len(g1 & g2) / max(1, len(g2))
        char_cov_1_in_2 = len(g1 & g2) / max(1, len(g1))

        # Number comparison
        nums1 = [float(x) for x in NUM_RE.findall(s1)]
        nums2 = [float(x) for x in NUM_RE.findall(s2)]
        has_num1 = float(len(nums1) > 0)
        has_num2 = float(len(nums2) > 0)
        num_diff = (nums1[0] - nums2[0]) if (nums1 and nums2) else 0.0
        num_eq = float(nums1 == nums2 and len(nums1) > 0)

        # Preposition overlap/mismatch
        p1 = set1 & PREPS
        p2 = set2 & PREPS
        prep_diff = float(p1 != p2)

        # Ordered word containment (subsequence)
        it1 = iter(w1)
        subseq_2_in_1 = float(all(tok in it1 for tok in w2))
        it2 = iter(w2)
        subseq_1_in_2 = float(all(tok in it2 for tok in w1))

        feats.append([
            len_c1 - len_c2,
            (len_c1 - len_c2) / max(1, len_c1 + len_c2),
            len_w1 - len_w2,
            (len_w1 - len_w2) / max(1, len_w1 + len_w2),
            jaccard,
            cov_2_in_1 - cov_1_in_2,
            cov_2_in_1,
            cov_1_in_2,
            sub_2_in_1 - sub_1_in_2,
            sub_2_in_1,
            sub_1_in_2,
            subseq_2_in_1 - subseq_1_in_2,
            subseq_2_in_1,
            subseq_1_in_2,
            pref_match,
            suff_match,
            char_jac,
            char_cov_2_in_1 - char_cov_1_in_2,
            has_num1 - has_num2,
            num_diff,
            num_eq,
            prep_diff,
            float(s1 == s2),
        ])
    return np.asarray(feats, dtype=np.float32)


def fit_predict_lr_symmetric(
    train_df: pd.DataFrame, eval_df: pd.DataFrame, seed: int
) -> np.ndarray:
    """Fit char+word TF-IDF LR with negative-reverse aug and return symmetric log-probs."""
    aug_train = augment_negative_reverse(train_df)

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    all_texts = aug_train["text1"].tolist() + aug_train["text2"].tolist()
    char_vec.fit(all_texts)
    word_vec.fit(all_texts)

    def featurize(df: pd.DataFrame):
        c1 = char_vec.transform(df["text1"].tolist())
        c2 = char_vec.transform(df["text2"].tolist())
        w1 = word_vec.transform(df["text1"].tolist())
        w2 = word_vec.transform(df["text2"].tolist())
        lex = extract_pair_features(df)
        return hstack([c1, c2, c1 - c2, abs(c1 - c2), w1, w2, w1 - w2, abs(w1 - w2), lex])

    x_tr = featurize(aug_train)
    y_tr = np.array([LABEL2ID[l] for l in aug_train["label"].tolist()])

    clf = LogisticRegression(C=2.0, max_iter=2000, random_state=seed)
    clf.fit(x_tr, y_tr)

    # Symmetric evaluation
    x_ev_fwd = featurize(eval_df)
    rev_df = eval_df.rename(columns={"text1": "text2", "text2": "text1"})
    x_ev_rev = featurize(rev_df)

    lp_fwd = clf.predict_log_proba(x_ev_fwd)
    lp_rev = clf.predict_log_proba(x_ev_rev)[:, list(REV_PERM)]
    return 0.5 * (lp_fwd + lp_rev)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strong symmetric lexical+GBDT CV model.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--train", type=Path, default=Path("final_data/train/dico_nli_train_track1_reference.csv"))
    parser.add_argument("--dev", type=Path, default=Path("final_data/dev/dico_nli_dev_track1_reference.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("experiments/lexical_sym_cv5_seed42"))
    args = parser.parse_args()

    set_all_seeds(args.seed)
    train_df = load_rich_csv(args.train.resolve(), require_label=True)
    dev_df = load_rich_csv(args.dev.resolve(), require_label=True)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = infer_pair_groups(train_df)
    splitter = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)

    oof_lr = np.zeros((len(train_df), len(LABELS)), dtype=np.float64)
    dev_lr = np.zeros((len(dev_df), len(LABELS)), dtype=np.float64)
    oof_xgb = np.zeros((len(train_df), len(LABELS)), dtype=np.float64)
    dev_xgb = np.zeros((len(dev_df), len(LABELS)), dtype=np.float64)

    # Precompute structural lexical features
    lex_train_fwd = extract_pair_features(train_df)
    lex_dev_fwd = extract_pair_features(dev_df)
    lex_dev_rev = extract_pair_features(dev_df.rename(columns={"text1": "text2", "text2": "text1"}))

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(train_df, train_df["label"], groups), start=1):
        tr_fold = train_df.iloc[tr_idx].reset_index(drop=True)
        va_fold = train_df.iloc[va_idx].reset_index(drop=True)

        oof_lr[va_idx] = fit_predict_lr_symmetric(tr_fold, va_fold, args.seed + fold_idx)
        dev_lr += fit_predict_lr_symmetric(tr_fold, dev_df, args.seed + fold_idx) / args.n_folds

        # Train XGBoost on structural features + TF-IDF LR out-of-fold/in-fold signals
        aug_tr = augment_negative_reverse(tr_fold)
        x_tr_xgb = extract_pair_features(aug_tr)
        y_tr_xgb = np.array([LABEL2ID[l] for l in aug_tr["label"].tolist()])
        xgb = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=args.seed + fold_idx,
            eval_metric="mlogloss",
        )
        xgb.fit(x_tr_xgb, y_tr_xgb)

        va_rev = va_fold.rename(columns={"text1": "text2", "text2": "text1"})
        p_va = 0.5 * (
            np.log(np.clip(xgb.predict_proba(lex_train_fwd[va_idx]), 1e-7, 1.0))
            + np.log(np.clip(xgb.predict_proba(extract_pair_features(va_rev)), 1e-7, 1.0))[:, list(REV_PERM)]
        )
        oof_xgb[va_idx] = p_va

        p_dv = 0.5 * (
            np.log(np.clip(xgb.predict_proba(lex_dev_fwd), 1e-7, 1.0))
            + np.log(np.clip(xgb.predict_proba(lex_dev_rev), 1e-7, 1.0))[:, list(REV_PERM)]
        )
        dev_xgb += p_dv / args.n_folds

    # Blend 0.75 * LR + 0.25 * XGB
    oof_logits = 0.75 * oof_lr + 0.25 * oof_xgb
    dev_logits = 0.75 * dev_lr + 0.25 * dev_xgb

    np.savez(out_dir / "oof_logits.npz", instance_id=np.asarray(train_df["instance_id"].tolist(), dtype=str), logits=oof_logits)
    np.savez(out_dir / "dev_logits.npz", instance_id=np.asarray(dev_df["instance_id"].tolist(), dtype=str), logits=dev_logits)

    dev_preds = [ID2LABEL[int(i)] for i in np.argmax(dev_logits, axis=-1)]
    pred_path = out_dir / "dev_predictions.csv"
    pd.DataFrame({"instance_id": dev_df["instance_id"], "label": dev_preds}).to_csv(pred_path, index=False)

    report = score_files(args.dev.resolve(), pred_path, output_dir=out_dir / "scores")
    print(
        f"Symmetric Lexical+XGB (5-fold CV) | weighted_f1={report.weighted_f1:.4f} "
        f"macro_f1={report.classification.macro_f1:.4f} "
        f"soft_cons={report.soft_cons:.4f} hard_cons={report.hard_cons:.4f}"
    )

    append_experiment_row(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": f"lexical_sym_cv5_seed{args.seed}",
            "track": 1,
            "method": "lexical_sym_lr_xgb",
            "backbone": "tfidf+lex+xgb",
            "seed": args.seed,
            "lam": "",
            "lr": "",
            "epochs": "",
            "batch_size": "",
            "max_length": "",
            "dev_weighted_f1": report.weighted_f1,
            "dev_soft_cons": report.soft_cons,
            "dev_hard_cons": report.hard_cons,
            "dev_macro_f1": report.classification.macro_f1,
            "dev_accuracy": report.classification.accuracy,
            "config_path": "",
            "predictions_path": str(pred_path),
        }
    )


if __name__ == "__main__":
    main()
