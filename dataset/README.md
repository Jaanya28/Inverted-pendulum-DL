# Dataset

- `raw/`: original, unmodified exports. Large generated files are ignored by Git by default; use Git LFS or agreed shared storage when needed.
- `processed/`: cleaned or transformed datasets. Keep scripts and metadata that reproduce transformations.
- `sample/`: small representative files that teammates can use to test analysis code.

Document column definitions and units in `documentation/dataset_format.md`. Do not commit sensitive, personal, or unrelated data.

The corrected source is `raw/pendulum_dataset_5episodes_gt.csv`. Generate the prepared episode splits and input sequences with `python3 scripts/preprocessing.py` from the repository root. See [preprocessing documentation](../documentation/preprocessing.md) for the actual source schema, synchronization, training-only normalization, sequence format, and inspection results.
