"""Run train_deberta without its default experiment-log append.

The grid notebook records trial rows with pre-registered run names, so the
training script's own log row is suppressed here to avoid duplicate rows.
"""

from __future__ import annotations

import common.logging_utils as logging_utils

logging_utils.append_experiment_row = lambda row: None

from models.train_deberta import main


if __name__ == "__main__":
    main()
