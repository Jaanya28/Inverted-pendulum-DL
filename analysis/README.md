# Analysis

Place analysis scripts and notebooks here. Prefer scripts that can be rerun from the repository root. Label plot axes with units and save report-ready figures under `results/figures/`. Record metric definitions and evaluation conditions.

`compare_estimators.py` compares the frozen MLP, LSTM and current EKF baselines on matched episode-5 timestamps under noise, bias, drift and timing changes. See the [comparison report](../results/model_comparison/current_baselines/README.md) for the protocol, results and reproduction command.

`compare_noise_training.py` adds the noise-trained MLP and LSTM checkpoints to that benchmark. See the [noise-training results](../results/model_comparison/noise_training_seed42/README.md) for clean/noisy training comparisons and the updated six-estimator ranking.
