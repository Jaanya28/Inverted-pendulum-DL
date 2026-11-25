# Dataset

- `raw/`: original, unmodified exports. Large generated files are ignored by Git by default; use Git LFS or agreed shared storage when needed.
- `processed/`: cleaned or transformed datasets. Keep scripts and metadata that reproduce transformations.
- `sample/`: small representative files that teammates can use to test analysis code.

Document column definitions and units in `documentation/dataset_format.md`. Do not commit sensitive, personal, or unrelated data.
