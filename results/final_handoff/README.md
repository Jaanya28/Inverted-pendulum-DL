# Inverted Pendulum — Dataset Documentation

## Project
Learning-Based State Estimation for a Nonlinear Inverted Pendulum:
Neural Network (GRU) vs Extended Kalman Filter (EKF).

## Dataset
File: pendulum_dataset_5episodes_gt.csv

Number of episodes: 5
Total samples: 14,997
Sampling interval: approximately 0.01 seconds (100 Hz)
Simulation platform: Webots R2025a

Each episode is a separate 30-second simulation run.

## Experimental setup
- Fixed-pivot, torque-actuated inverted pendulum.
- Rod length: 1.1 m.
- Rod mass: 0.5 kg.
- IMU mounted on the pendulum.
- Pendulum operated using a feedback controller with sinusoidal excitation.
- Initial angles varied across five episodes.

## CSV columns

| Column | Description | Intended use |
|---|---|---|
| timestamp | Time since episode recording began (s) | Synchronisation |
| acc_x | Accelerometer X | Model input |
| acc_y | Accelerometer Y | Model input |
| acc_z | Accelerometer Z | Model input |
| gyro_x | Gyroscope X | Model input |
| gyro_y | Gyroscope Y | Model input |
| gyro_z | Gyroscope Z | Model input |
| torque | Applied motor torque | Model input |
| true_theta | Position sensor angle (rad) | Ground-truth target |
| true_omega | Supervisor angular velocity Z (rad/s) | Ground-truth target |
| episode_id | Episode identifier | Grouping and splitting |

## Ground truth
- true_theta is obtained from the Webots position sensor.
- true_omega is obtained from the Webots Supervisor API using
  the pendulum Solid's world angular velocity Z component.
- Ground-truth columns must not be included in model inputs.

## Episode-wise preliminary split
- Training: Episodes 1, 2, 3
- Validation: Episode 4
- Testing: Episode 5

Never create sliding windows across episode boundaries.
Fit normalization parameters on training data only.

## Important limitations
1. This is a preliminary simulated dataset with five episodes.
2. The pendulum is operated under feedback control and sinusoidal excitation.
3. The tested angle range is approximately -0.213 to +0.214 rad.
4. The simulated gyro Z closely matches Supervisor angular velocity.
   This creates a risk of trivial angular-velocity prediction.
5. Sensor noise and bias must be modelled and documented before
   making realistic sensor-estimation claims.
6. Results from this dataset alone do not establish generalisation
   to real hardware or substantially different trajectories.

## Data integrity
Original raw episodes and earlier datasets are retained separately.
The corrected dataset is the common starting point for the team.
