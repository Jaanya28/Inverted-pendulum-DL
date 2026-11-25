# Contributing

Thanks for contributing to the inverted-pendulum project.

## Before starting

- Clone the repository and pull the latest `main`.
- Create and activate a Python virtual environment.
- Install dependencies with `pip install -r requirements.txt`.
- Read the model and dataset documentation before changing equations or data formats.

## Branches and commits

Use a descriptive branch name, for example:

- `feature/pendulum-dynamics`
- `feature/dataset-generator`
- `analysis/model-validation`
- `docs/methodology`

Keep commits focused. Suggested commit style: `Add nonlinear pendulum dynamics model`.

## Before opening a pull request

- Explain what changed and why.
- Include the command/configuration used to reproduce relevant results.
- Run tests with `pytest`.
- Do not commit virtual environments, caches, credentials, or temporary files.
- For changed datasets, document their source, schema, units, and generation settings.

## Dataset rules

- Keep raw exports immutable.
- Put cleaned/transformed data in `dataset/processed/`.
- Commit small representative examples to `dataset/sample/`.
- Discuss large files with the team and use Git LFS or approved shared storage where appropriate.
