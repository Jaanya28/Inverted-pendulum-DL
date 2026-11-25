from controller import Robot
import csv
import math
from pathlib import Path

robot = Robot()
timestep = int(robot.getBasicTimeStep())

motor = robot.getDevice("pendulum_motor")
position_sensor = robot.getDevice("pendulum_position")
accelerometer = robot.getDevice("imu_accelerometer")
gyro = robot.getDevice("imu_gyro")

position_sensor.enable(timestep)
accelerometer.enable(timestep)
gyro.enable(timestep)

motor.setPosition(float("inf"))
motor.setVelocity(20.0)

output_path = Path.home() / "Desktop/Pendulum_Project/data/pendulum_imu_groundtruth.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

previous_theta = None
previous_time = None

with output_path.open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "timestamp",
        "acc_x", "acc_y", "acc_z",
        "gyro_x", "gyro_y", "gyro_z",
        "torque",
        "true_theta", "true_omega",
        "episode_id"
    ])

    while robot.step(timestep) != -1:
        t = robot.getTime()
        theta = position_sensor.getValue()

        acc = accelerometer.getValues()
        gyr = gyro.getValues()

        # Skip first sample to allow sensors to initialise.
        if previous_theta is None:
            previous_theta = theta
            previous_time = t
            continue

        dt = t - previous_time
        if dt <= 0:
            continue

        true_omega = (theta - previous_theta) / dt

        # Richer excitation for training trajectories.
        excitation = (
            1.2 * math.sin(2.0 * math.pi * 0.35 * t)
            + 0.6 * math.sin(2.0 * math.pi * 0.80 * t)
        )

        kp = 8.0
        kd = 2.5

        torque = -kp * theta - kd * true_omega + excitation
        torque = max(-9.5, min(9.5, torque))

        motor.setTorque(torque)

        writer.writerow([
            f"{t:.5f}",
            *[f"{v:.8f}" for v in acc],
            *[f"{v:.8f}" for v in gyr],
            f"{torque:.8f}",
            f"{theta:.8f}",
            f"{true_omega:.8f}",
            0
        ])

        previous_theta = theta
        previous_time = t

        if int(t / 0.01) % 100 == 0:
            file.flush()
