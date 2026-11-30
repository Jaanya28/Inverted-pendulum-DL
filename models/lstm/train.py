#!/usr/bin/env python3
"""Train the fixed-pivot pendulum LSTM and evaluate a validation-selected checkpoint."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models import training as shared_training
from models.inference import normalize_windows, predict_windows
from models.lstm.model import LSTMEstimator, load_estimator
from models.training import (
    FEATURES, ROOT, SPLITS, TARGETS, align_ekf_predictions, digest, load_split,
    loss_on_dataset, metric_row, plot_results, read_manifest, write_json,
)

MODEL_DIR = Path(__file__).resolve().parent


def train_model(training, validation, normalization, output_dir, config, provenance):
    return shared_training.train_model(
        training, validation, normalization, output_dir, config, provenance,
        estimator_class=LSTMEstimator, checkpoint_loader=load_estimator,
        model_name="LSTM", validation_loss_function=loss_on_dataset,
    )


def run(args):
    return shared_training.run(args, model_name="LSTM", model_dir=MODEL_DIR, train_function=train_model)


def main():
    parser = shared_training.create_parser(__doc__, MODEL_DIR)
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"LSTM run failed: {error}\n")


if __name__ == "__main__":
    main()
