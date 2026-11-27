# EKF implementation and comparison design

The estimator state is `x = [theta, omega]`. It consumes acceleration X/Y, optionally gyro Z, and the **previous** torque command. It never consumes the true angle, true angular rate, episode ID, excitation phase or controller feedback equation.

## Physical model

For the existing Webots geometry, mass `m = 0.5 kg`, offset/sensor radius `r = 0.55 m`, cylinder radius `R = 0.035 m`, and gravity `g = 9.81 m/s²`:

```text
I = m*r² + m*R²/2 = 0.15155625 kg m²
alpha = (m*g*r*sin(theta) + torque)/I
omega_next = omega + dt*alpha
theta_next = theta + dt*omega_next
dt = 0.01 s
```

This matches the offset cylinder actually in the world, rather than silently assuming an upright uniform rod. The existing geometry issue is documented separately in `gru_results.md`. Physical constants come from the world; EKF dynamics coefficients are not fitted to test labels.

The semi-implicit update is checked against training episodes. The saved `calibration.json` reports one-step state residuals in radians and radians/second. A small model-error floor is applied before validation tuning so a nearly exact simulator does not produce singular zero process covariance.

## Measurement model

Let `theta, omega` be the current predicted state, and `u` the preceding torque command. Reconstruct:

```text
theta_previous = theta - dt*omega
omega_previous = omega - dt*(m*g*r*sin(theta_previous) + u)/I
delta = dt*omega

acc_x = -r/dt*(omega - omega_previous*cos(delta)) + g*sin(theta)
acc_y = -r/dt*omega_previous*sin(delta) + g*cos(theta)
gyro_z = omega
```

The acceleration model differences tangential sensor velocities and projects the result into the current sensor frame, adding the gravity reaction. It approximates the simulator's finite-step acceleration update; it is not claimed to reproduce the IMU exactly. Training-only measurement residuals establish its mismatch and the starting measurement covariance.

Analytic transition and measurement Jacobians are checked against central finite differences. The EKF uses a linear solve for the innovation covariance and the Joseph covariance update. Covariance is symmetrized after each step. Positive covariance, equilibrium, synthetic convergence, missing-observation behavior, and independence from future/target values are tested.

## Calibration and fairness

- `Q`: training-only one-step prediction residual mean squares, floored at `[1e-12, 1e-10]`.
- `R`: training-only sensor residual mean squares, floored at `[1e-8, 1e-8, 1e-10]` for acceleration X/Y and gyro.
- Separate clean and augmented sensor-residual calibrations are created. The augmented calibration includes noise and fixed bias; it does not estimate bias as an additional filter state.
- Each calibration/subset has a predefined 4×4 search over covariance multipliers, selected using clean validation episode 4 and target-standardized MSE.
- Initial mean is `[0, 0]`, never the true initial state. Initial covariance is `diag(0.25², 1²)`.
- All comparisons use identical episode-5 timestamps beginning at 2.05 s. Saved GRU predictions are joined by episode/timestamp, and their errors are recalculated against the original targets.
- Main EKF carries memory through the episode. A separate 50-sample reset experiment exposes the effect of history length; it reuses the streaming-selected settings without further test tuning.
- Missing/stale readings skip the observation update using the same validity signal provided to the GRU. Delayed readings remain a deliberately mismatched stress condition.
- Previous torque is treated as a known command. The torque-noise stress test does not add a correlated process/measurement input-noise covariance model.
- Five GRU seeds are compared with one deterministic EKF per selected configuration. No misleading EKF seed variation is manufactured.
- The already inspected episode 5 is an existing benchmark, not a fresh blinded test. New independent episodes remain necessary for generalization claims.

## Reproduce

```bash
python -m pytest -q
python compare_ekf_gru.py
```

Use an environment with the repository requirements installed. `results/ekf_comparison/implementation.json` records versions and source hashes. The comparison restores no simulator state and does not require Webots.

References: [EKF derivation](https://hankyang.seas.harvard.edu/OptimalControlEstimation/output-feedback.html), [Webots R2025a Cylinder](https://raw.githubusercontent.com/cyberbotics/webots/R2025a/docs/reference/cylinder.md).
