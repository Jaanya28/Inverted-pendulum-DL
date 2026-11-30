#!/usr/bin/env python3
"""Train the current-sample MLP baseline on the prepared episode splits."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models import training as shared_training
from models.mlp.model import MLPEstimator, load_estimator
from models.training import ROOT, loss_on_dataset

MODEL_DIR = Path(__file__).resolve().parent


def train_model(training, validation, normalization, output_dir, config, provenance):
    return shared_training.train_model(
        training, validation, normalization, output_dir, config, provenance,
        estimator_class=MLPEstimator, checkpoint_loader=load_estimator,
        model_name="MLP", validation_loss_function=loss_on_dataset,
    )


def run(args):
    return shared_training.run(
        args, model_name="MLP", model_dir=MODEL_DIR, train_function=train_model,
        dependency_paths=(ROOT / "gru_model.py",),
    )


def main():
    parser = shared_training.create_parser(__doc__, MODEL_DIR, layer_choices=[1])
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"MLP run failed: {error}\n")


if __name__ == "__main__":
    main()
