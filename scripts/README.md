# Scripts

Place repeatable command-line entry points here, such as simulation runs, dataset generation, and validation. Scripts should use explicit configuration and write outputs to documented locations. Document example commands in the root README.

`preprocessing.py` validates the corrected five-episode export, aligns torque with sensor timing, fits normalization on episodes 1–3, and saves physical-unit split tables and normalized sequence arrays under `dataset/processed/`. Run it from the repository root with

```bash
python3 scripts/preprocessing.py
```

See [preprocessing documentation](../documentation/preprocessing.md) for the schema, inspection findings, settings, and estimator usage.

The LSTM implementation and training entry point are in `models/lstm/`. Training selects a checkpoint using episode 4 and evaluates episode 5. Run

```bash
python3 -m models.lstm.train
```

Each run saves weights, metrics, predictions, learning curves and provenance under `models/lstm/results/`. `--ekf-predictions` accepts an existing EKF CSV for evaluation at matching episode/timestamp pairs. See [LSTM baseline documentation](../models/lstm/README.md) for the completed baseline, comparison conditions, and checkpoint inference.

The vanilla RNN uses the same prepared windows, splits and training defaults:

```bash
python3 -m models.rnn.train
python3 -m models.rnn.compare_lstm
```

The comparison command defaults to the committed seed-42 baselines. Supply a new `--output-dir` when reproducing a comparison, because existing results are never overwritten. See [RNN documentation](../models/rnn/README.md) for results and limitations.
