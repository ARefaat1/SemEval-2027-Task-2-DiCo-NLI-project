"""CPU-only Track 1 baselines: majority and TF-IDF pair logistic regression.

This module imports neither torch nor transformers, directly or through ``src``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import REPO_ROOT, RESULTS_ROOT, TRACK_DIR
from src.data import load_split
from src.results_log import append_row, read_header
from src.scoring import read_scores, score_predictions
from src.seeds import set_all_seeds

TRACK = 1


def majority_predict(train_df: pd.DataFrame, dev_df: pd.DataFrame) -> list[str]:
    """Predict the most frequent training label for every dev instance."""
    majority_label = train_df["label"].value_counts().idxmax()
    return [majority_label] * len(dev_df)


def tfidf_pair_lr_predict(
    train_df: pd.DataFrame, dev_df: pd.DataFrame, seed: int
) -> list[str]:
    """Character TF-IDF on text1/text2 plus their absolute difference."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    vectorizer.fit(train_df["text1"].tolist() + train_df["text2"].tolist())

    v1_train = vectorizer.transform(train_df["text1"].tolist())
    v2_train = vectorizer.transform(train_df["text2"].tolist())
    x_train = hstack([v1_train, v2_train, abs(v1_train - v2_train)])

    v1_dev = vectorizer.transform(dev_df["text1"].tolist())
    v2_dev = vectorizer.transform(dev_df["text2"].tolist())
    x_dev = hstack([v1_dev, v2_dev, abs(v1_dev - v2_dev)])

    classifier = LogisticRegression(max_iter=2000, random_state=seed)
    classifier.fit(x_train, train_df["label"].tolist())
    return classifier.predict(x_dev).tolist()


def _row_for_header(header: list[str], values: dict) -> dict:
    """Fill exactly the existing experiment-log header."""
    row = {column: values.get(column, "") for column in header}
    if "is_smoke" in row:
        row["is_smoke"] = "no"
    return row


def _score_system(system_name, predictions, dev_df, reference, args, header):
    """Write one system's predictions, score them, and append its log row."""
    run_name = f"{system_name}_seed{args.seed}"
    run_dir = RESULTS_ROOT / "baselines" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = run_dir / "dev_predictions.csv"

    output = pd.DataFrame({"instance_id": dev_df["instance_id"], "label": predictions})
    assert list(output.columns) == ["instance_id", "label"]
    assert output["instance_id"].is_unique
    output.to_csv(prediction_path, index=False)

    score_predictions(prediction_path, reference, run_dir / "scores")
    metrics = read_scores(run_dir / "scores")
    try:
        predictions_display = str(prediction_path.relative_to(REPO_ROOT))
    except ValueError:
        predictions_display = str(prediction_path)
    values = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "track": TRACK,
        "method": system_name,
        "backbone": "none",
        "seed": args.seed,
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
        "config_path": "",
        "predictions_path": predictions_display,
    }
    append_row(RESULTS_ROOT / "experiment_log.csv", _row_for_header(header, values))
    return metrics


def _print_results(results, seed):
    """Print the compact baseline comparison table."""
    print(f"\nTrack 1 dev results (seed={seed}):")
    print(
        f"{'system':<16}{'weighted_f1':>12}{'soft_cons':>11}"
        f"{'hard_cons':>11}{'macro_f1':>10}{'accuracy':>10}"
    )
    print("-" * 70)
    for result in results:
        print(
            f"{result['system']:<16}{result['weighted_f1']:>12.4f}"
            f"{result['soft_cons']:>11.4f}{result['hard_cons']:>11.4f}"
            f"{result['macro_f1']:>10.4f}{result['accuracy']:>10.4f}"
        )


def main() -> None:
    """Run both baselines and append their official-scorer rows."""
    parser = argparse.ArgumentParser(description="Run Track 1 CPU baselines.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    set_all_seeds(args.seed)
    train_df = load_split(track=TRACK, split="train")
    dev_df = load_split(track=TRACK, split="dev")
    reference = TRACK_DIR / "dev" / "dico_nli_dev_track1_reference.csv"
    header = read_header(RESULTS_ROOT / "experiment_log.csv")

    systems = {
        "majority": lambda: majority_predict(train_df, dev_df),
        "tfidf_pair_lr": lambda: tfidf_pair_lr_predict(train_df, dev_df, args.seed),
    }
    results = []
    for system_name, runner in systems.items():
        metrics = _score_system(
            system_name, runner(), dev_df, reference, args, header
        )
        results.append({"system": system_name, **metrics})
    _print_results(results, args.seed)


if __name__ == "__main__":
    main()
