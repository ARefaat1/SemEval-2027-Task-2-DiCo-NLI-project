"""Argument parsing for ``python -m src.train``.  No torch at import time."""

from __future__ import annotations

import argparse

from .config import DEFAULTS


def build_parser() -> argparse.ArgumentParser:
    """Build the training CLI without importing torch."""
    parser = argparse.ArgumentParser(
        description="Train one Track 1 DiCo-NLI configuration."
    )
    parser.add_argument("--method", choices=["A", "B", "C"], default="C",
                        help="Training method: A, B, or C.")
    parser.add_argument("--lam", type=float, default=DEFAULTS["lam"],
                        help="Consistency weight for method C; ignored for A/B.")
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"],
                        help="Peak learning rate.")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"],
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"],
                        help="Training batch size in groups.")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"],
                        help="Random seed.")
    parser.add_argument("--model", default="microsoft/mdeberta-v3-base",
                        help="Hugging Face model name.")
    parser.add_argument("--track", type=int, default=1,
                        help="Task track; only Track 1 is supported.")
    parser.add_argument("--trial", default="manual",
                        help="Trial id appended to the run folder name.")
    parser.add_argument("--limit_rows", type=int, default=None,
                        help="Smoke mode: train on the first N rows and write under smoke/.")
    parser.add_argument("--amp", action="store_true", default=DEFAULTS["amp"],
                        help="Enable CUDA float16 automatic mixed precision.")
    parser.add_argument("--save_model", action="store_true",
                        default=DEFAULTS["save_model"],
                        help="Save model.pt in the run folder.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run training with a deferred torch import."""
    args = build_parser().parse_args(argv)
    from .train import TrainingSettings, run_training

    settings = TrainingSettings(
        method=args.method,
        lam=args.lam,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        model=args.model,
        track=args.track,
        trial=args.trial,
        limit_rows=args.limit_rows,
        amp=args.amp,
        save_model=args.save_model,
    )
    run_training(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
