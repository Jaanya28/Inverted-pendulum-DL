# Five-estimator temporal selector

This package implements the complete two-stage study and online inference. It does not change the historical GRU, LSTM, MLP or RNN checkpoints.

```bash
python -m models.selector.experiment --output-dir results/selector_study
python -m models.selector.report --output-dir results/selector_study
python -m models.selector.verify --output-dir results/selector_study
python -m pytest tests/test_selector.py -q
```

The run includes all four neural estimators with/without gyro, clean/augmented training, clean/noisy evaluation; a separate estimator bundle for selector training; and shallow clean-only/mixed temporal selectors. Input windows never cross episode boundaries. Noise is generated per whole episode before window creation, so overlapping windows share the same sensor sample.

Individual comparison: train episodes 1–3, validate 4, test 5. Selector comparison: train frozen base estimators on 1–2 for a fixed 100 epochs, train selector on 3, validate on 4, test on 5. No ground truth is an inference input. Selector models contain approximately 1,600 parameters, seven samples of history, and select an entire angle/velocity pair. The no-gyro variant excludes that sensor from both paths.

The result report explicitly distinguishes these new controlled reference runs from earlier saved baselines. The five-episode dataset is small and episode 5 is already known from previous experiments. This is not fresh-trajectory validation.

## Inference

```python
from models.selector.inference import SelectedEstimator
pipeline = SelectedEstimator('results/selector_study', subset='A', training='mixed')
# At each 100 Hz step; previous_torque is the torque over the preceding interval:
result = pipeline.step({'acc_x': ax, 'acc_y': ay, 'gyro_z': gz}, previous_torque)
# None for the first 55 samples; then theta, omega, selected, log_error_scores.
# Call pipeline.reset() before starting a new episode.
```

Subset B does not require or read gyro_z. The current study assumes finite readings; handling missing samples or variable sampling intervals is outside this implementation. All five candidates run continuously, so selection does not save their inference cost.

The runner also evaluates a fixed sensor-residual switching rule and a separately clean-calibrated EKF reference. These are reported separately from the five candidate models. The mixed selector is trained on separate clean and noisy episode-3 realizations; within-trajectory noise transitions are not yet a tested condition.

At the default three noise trials, mixed selector training weights one clean and three noisy realizations equally (25% clean / 75% noisy samples). Loss and reported angle errors use the original unwrapped joint angle. The clean-only selector is selected on clean validation; the mixed selector and its BestFixed baseline are selected on that same 1:3 condition mixture.

See [completed results](../../results/selector_study/README.md) for metrics, limitations and plots.
