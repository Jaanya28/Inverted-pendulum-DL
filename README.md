# Inverted Pendulum — Deep Learning Project

A shared workspace for the team's inverted-pendulum project. This repository is intended to keep the simulation, generated datasets, analysis, results, and technical documentation version-controlled in one place.

## Estimator experiments

The local implementation includes GRU training, an EKF comparison, and dedicated LSTM, MLP and vanilla RNN baselines:

- [GRU experiment results](documentation/gru_results.md)
- [EKF versus GRU results](documentation/ekf_comparison.md)
- [EKF equations and evaluation protocol](documentation/ekf_methodology.md)
- [Reproducing the GRU experiments](documentation/gru_experiments.md)
- [MLP, LSTM and EKF under sensor perturbations](results/model_comparison/current_baselines/README.md)
- [Noise-trained MLP and LSTM results](results/model_comparison/noise_training_seed42/README.md)
- [LSTM baseline](models/lstm/README.md)
- [RNN baseline and comparison with LSTM](models/rnn/README.md)
- [Matched EKF, LSTM, RNN and GRU comparison](documentation/four_estimator_comparison.md)

Run `python -m pytest -q` for the pipeline checks and `python compare_ekf_gru.py` to reproduce the EKF comparison against the saved GRU predictions. Results use the existing dataset; corrected-geometry and fresh-simulation validation remain pending. The scaffold guidance below predates these implementations.

> **Project status:** Repository scaffold created. The exact pendulum configuration, governing equations, parameter values, controller/estimator design, and dataset schema must be recorded in the project documentation before simulation results are treated as final.

## Repository layout

```text
Inverted-pendulum-DL/
├── analysis/                 # Data processing, metrics, and plotting
├── models/                   # Estimators grouped by model family
│   ├── lstm/                 # LSTM code, documentation, and saved runs
│   ├── mlp/                  # MLP code, documentation, and saved runs
│   └── rnn/                  # Vanilla RNN code and matched LSTM comparison
├── dataset/
│   ├── raw/                  # Unmodified simulation/experimental exports
│   ├── processed/            # Cleaned or transformed datasets
│   └── sample/               # Small examples for quick tests
├── documentation/            # Problem statement, model, methodology, literature
├── results/
│   ├── figures/              # Exported plots
│   └── metrics/              # Evaluation tables and summaries
├── scripts/                  # Reproducible run and dataset-generation entry points
├── simulation/
│   ├── models/               # Pendulum equations and dynamics
│   ├── controllers/           # Control algorithms
│   └── config/               # Explicit simulation configurations
├── tests/                    # Unit and regression tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Jaanya28/Inverted-pendulum-DL.git
cd Inverted-pendulum-DL
```

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## LSTM baseline

Train and evaluate the LSTM on the prepared episode splits with

```bash
python3 -m models.lstm.train
```

The [LSTM baseline documentation](models/lstm/README.md) records the model, training protocol, saved results, and optional matched-time EKF comparison.

## MLP baseline

Train the feedforward estimator on the prepared episode splits with

```bash
python3 -m models.mlp.train
```

The [MLP baseline documentation](models/mlp/README.md) records the architecture, first completed run, and comparison with the saved LSTM and EKF baselines.

## Reproducibility expectations

Every dataset or result committed to this repository should be traceable to:
- the simulation/model version or commit;
- the configuration and physical parameter values;
- the initial conditions and input/controller settings;
- the integration method and time step (where applicable);
- the random seed (if randomness is used);
- the units and meaning of every dataset column.

Do not silently overwrite raw data. Keep raw exports unchanged and place transformations in `dataset/processed/`. Record the command and configuration used to generate each result.

## Dataset policy

Small, useful CSV datasets can be committed directly. For large datasets, use Git LFS or an approved shared storage location and commit a manifest describing the file, size, source, schema, and generation settings. Do not commit virtual environments, caches, temporary files, or unrelated personal files.

## Team workflow

1. Pull the latest `main` branch before starting.
2. Create a short-lived branch for each task (for example, `feature/simulation-model` or `analysis/dataset-validation`).
3. Keep commits focused and descriptive.
4. Open a pull request for review before merging substantial changes into `main`.
5. Never commit passwords, access tokens, private keys, or personal credentials.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the collaboration workflow.

## Project documentation

Start with:
- [Problem statement](documentation/problem_statement.md)
- [Model definition and assumptions](documentation/model_definition.md)
- [Methodology](documentation/methodology.md)
- [Dataset format](documentation/dataset_format.md)
- [Literature review](documentation/literature_review.md)

## Current implementation status

This initial commit creates the shared project structure and documentation templates. Simulation code and datasets should be added only after the team confirms the pendulum configuration and records the actual model and parameter values.
