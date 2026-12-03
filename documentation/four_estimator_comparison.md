# EKF, LSTM, RNN and GRU comparison

Recomputed from frozen predictions on the same 2,796 episode-5 samples, from 2.05 to 30.00 seconds. All models use accelerometer X/Y, gyro Z and previous torque; GRU additionally receives a validity mask. Scores use the same original reference values.

| Model | Angle RMSE (rad) | Angle MAE (rad) | Velocity RMSE (rad/s) | Velocity MAE (rad/s) |
|---|---:|---:|---:|---:|
| EKF | 0.000002216 | 0.000001777 | 0.000000676 | 0.000000475 |
| LSTM | 0.000433384 | 0.000345929 | 0.000850826 | 0.000663461 |
| RNN | 0.001107872 | 0.000910789 | 0.001307199 | 0.001080354 |
| GRU | 0.001283062 | 0.001036853 | 0.003015475 | 0.002367462 |

Lower is better. RMSE emphasizes larger errors; MAE is average absolute error. EKF wins both outputs on this clean benchmark. LSTM is best among the saved neural models, followed by RNN, then GRU. This does not establish a universal architecture ranking.

GRU values average five independently trained models' errors, not ensemble predictions. LSTM and RNN each use one seed. GRU used 32 hidden units, up to 35 epochs and training stride 5; LSTM/RNN used 64 hidden units, up to 100 epochs and every prepared window. Software versions also differ. EKF uses known simulator physics and continuous episode history; neural models use 50-sample windows. These differences prevent attributing performance solely to architecture.

LSTM/RNN scores differ from their earlier reports because those included timestamps from 0.50 seconds; here all models start at 2.05 seconds. No models were retrained or selected using test scores.

## Where each method is useful in the existing evidence

- **EKF:** best clean-data accuracy with and without gyro in the existing EKF/GRU experiments. Its physical model closely matches this simulator. With calibrated synthetic noise and gyro available, it also beats the augmented GRU in the combined-noise test.
- **LSTM:** best neural estimator on this matched clean test. Its noise and no-gyro performance has not been evaluated in the dedicated baseline.
- **RNN:** second-best neural estimator on this test, with 4,610 parameters versus LSTM's 18,050. This demonstrates a smaller model, not a measured speed advantage across implementations.
- **GRU:** in the earlier combined-noise experiment without gyro, the augmented GRU beats the augmented EKF: angle RMSE 0.013842 versus 0.143982 rad; velocity RMSE 0.071277 versus 0.369274 rad/s. LSTM and RNN were not evaluated there, so GRU cannot be called the best of all four under noise.

The clean gyro equals true angular velocity exactly, giving a direct-sensor velocity RMSE of zero. Neural velocity accuracy here does not demonstrate noise rejection. The five similar simulated episodes and known geometry limitations do not establish real-hardware performance. Further architecture comparisons should use matched training budgets, multiple seeds and the same no-gyro/noise scenarios.

## Reproduce and inspect

Run `python compare_four_estimators.py` from the repository root. It validates endpoint coverage, finite predictions and reference agreement, then saves per-run metrics, summaries, aligned predictions, input-file hashes and the plot in `results/four_estimator_comparison/`.

![Matched clean-test RMSE](../results/four_estimator_comparison/rmse_comparison.png)

See [EKF/GRU robustness details](ekf_comparison.md) and [RNN/LSTM baseline details](../models/rnn/README.md).
