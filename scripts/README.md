# Scripts

Place repeatable command-line entry points here, such as simulation runs, dataset generation, and validation. Scripts should use explicit configuration and write outputs to documented locations. Document example commands in the root README.

`preprocessing.py` validates the corrected five-episode export, aligns torque with sensor timing, fits normalization on episodes 1–3, and saves physical-unit split tables and normalized sequence arrays under `dataset/processed/`. Run it from the repository root with

```bash
python3 scripts/preprocessing.py
```

See [preprocessing documentation](../documentation/preprocessing.md) for the schema, inspection findings, settings, and estimator usage.
