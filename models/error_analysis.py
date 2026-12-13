"""Quantitative and qualitative error analysis for SemEval-2027 DiCo-NLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.data import LABELS, REVERSE
from evaluation_functions.scorer import score_files


def jaccard_tokens(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def analyze_run(gold_path: Path, pred_path: Path, out_md: Path) -> str:
    """Generate a detailed Markdown error analysis report."""
    gold_df = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    pred_df = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    report = score_files(gold_path, pred_path, output_dir=None, write_outputs=False)

    merged = gold_df.merge(
        pred_df.rename(columns={"label": "pred"}), on="instance_id", how="inner"
    )
    merged["correct"] = merged["label"] == merged["pred"]
    merged["w1"] = merged["text1"].str.split().str.len()
    merged["w2"] = merged["text2"].str.split().str.len()
    merged["w_diff"] = merged["w1"] - merged["w2"]
    merged["jaccard"] = [
        jaccard_tokens(a, b) for a, b in zip(merged["text1"], merged["text2"])
    ]

    lines = [
        f"# Error Analysis: `{pred_path.parent.name}`",
        "",
        "## 1. Overall Official Metrics",
        "",
        f"- **Weighted F1**: {report.weighted_f1:.4f}",
        f"- **Macro F1**: {report.classification.macro_f1:.4f}",
        f"- **Accuracy**: {report.classification.accuracy:.4f} ({int(merged['correct'].sum())}/{len(merged)})",
        f"- **SoftCons**: {report.soft_cons:.4f} ({report.consistency.soft_consistent_pairs}/{report.consistency.reversible_pairs})",
        f"- **HardCons**: {report.hard_cons:.4f} ({report.consistency.hard_correct_pairs}/{report.consistency.reversible_pairs})",
        "",
        "## 2. Per-Label Breakdown",
        "",
        "| Label | Support | Predicted | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl in LABELS:
        m = report.classification.per_label[lbl]
        lines.append(
            f"| `{lbl}` | {m.support} | {m.predicted} | {m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} |"
        )

    lines.extend(["", "## 3. Confusion Matrix (Rows=Gold, Cols=Pred)", ""])
    lines.append("| Gold \\\\ Pred | " + " | ".join(LABELS) + " |")
    lines.append("| :--- | " + " | ".join(["---:"] * len(LABELS)) + " |")
    for g in LABELS:
        row_vals = [str(report.classification.confusion_matrix[g][p]) for p in LABELS]
        lines.append(f"| `{g}` | " + " | ".join(row_vals) + " |")

    errors = merged[~merged["correct"]].copy()
    lines.extend(
        [
            "",
            f"## 4. Error Characteristics ({len(errors)} total misclassified rows)",
            "",
            f"- Mean Jaccard similarity: correct={merged[merged['correct']]['jaccard'].mean():.3f} vs error={errors['jaccard'].mean():.3f}",
            f"- Mean |word_len_diff|: correct={merged[merged['correct']]['w_diff'].abs().mean():.2f} vs error={errors['w_diff'].abs().mean():.2f}",
            "",
            "### Top Confusion Pairs",
            "",
            "| Gold | Predicted | Count |",
            "| :--- | :--- | ---: |",
        ]
    )
    conf_counts = (
        errors.groupby(["label", "pred"]).size().sort_values(ascending=False)
    )
    for (g, p), cnt in conf_counts.items():
        lines.append(f"| `{g}` | `{p}` | {cnt} |")

    lines.extend(["", "## 5. Qualitative Failure Examples", ""])
    for (g, p), _ in conf_counts.head(6).items():
        sub = errors[(errors["label"] == g) & (errors["pred"] == p)].head(5)
        lines.append(f"### `{g}` -> `{p}`")
        lines.append("")
        lines.append("| `text1` | `text2` | `instance_id` |")
        lines.append("| :--- | :--- | :--- |")
        for _, r in sub.iterrows():
            t1 = r["text1"].replace("|", "\\|")
            t2 = r["text2"].replace("|", "\\|")
            lines.append(f"| {t1} | {t2} | `{r['instance_id']}` |")
        lines.append("")

    content = "\n".join(lines)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(content, encoding="utf-8")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DiCo-NLI dev predictions.")
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("final_data/dev/dico_nli_dev_track1_reference.csv"),
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    analyze_run(args.gold.resolve(), args.predictions.resolve(), args.out.resolve())
    print(f"Error analysis written to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
