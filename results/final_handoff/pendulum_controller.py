from controller import Supervisor

import csv
import math
import os
from pathlib import Path

robot = Supervisor()

timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

motor = robot.getDevice("pendulum_motor")
position_sensor = robot.getDevice("pendulum_position")
accelerometer = robot.getDevice("imu_accelerometer")
gyro = robot.getDevice("imu_gyro")

position_sensor.enable(timestep)
accelerometer.enable(timestep)
gyro.enable(timestep)

# Independent physics-state reference
pendulum_node = robot.getFromDef("PENDULUM_LINK")

if pendulum_node is None:
    raise RuntimeError("PENDULUM_LINK not found in the world.")

episode_id = int(os.environ.get("EPISODE_ID", "1"))
initial_angle = float(os.environ.get("INITIAL_ANGLE", "0.0"))

duration = 30.0

# Position pendulum at requested initial angle
motor.setVelocity(1.0)
motor.setPosition(initial_angle)

stable_count = 0
previous_theta = None
previous_time = None
settled = False

print(f"Episode {episode_id}: moving to {initial_angle:.4f} rad")

for _ in range(int(8.0 / dt)):
    if robot.step(timestep) == -1:
        break

    theta = position_sensor.getValue()
    now = robot.getTime()

    if previous_theta is not None:
        omega = (theta - previous_theta) / (now - previous_time)

        if abs(theta - initial_angle) < 0.01 and abs(omega) < 0.05:
            stable_count += 1
        else:
            stable_count = 0

    previous_theta = theta
    previous_time = now

    if stable_count >= 10:
        settled = True
        break

if not settled:
    motor.setTorque(0.0)
    raise RuntimeError(
        f"Could not reach initial angle {initial_angle:.4f} rad. "
        f"Last measured angle: {theta:.4f} rad"
    )

print(f"Initial angle verified: {theta:.5f} rad")

# Switch motor to torque control
motor.setPosition(float("inf"))
motor.setTorque(0.0)

if robot.step(timestep) == -1:
    raise RuntimeError("Simulation stopped before recording.")

start_time = robot.getTime()
phase = episode_id * 0.7

# Preserve existing files by writing new filenames
output_path = (
    Path.home()
    / "Desktop/Pendulum_Project/data"
    / f"episode_gt_{episode_id:02d}.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

sample_count = 0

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
        elapsed = robot.getTime() - start_time

        if elapsed > duration:
            break

        theta = position_sensor.getValue()
        acc = accelerometer.getValues()
        gyr = gyro.getValues()

        # Supervisor physics-state angular velocity
        true_omega = pendulum_node.getVelocity()[5]

        # Same feedback and excitation as the original controller
        excitation = (
            1.2 * math.sin(2 * math.pi * 0.35 * elapsed + phase)
            + 0.6 * math.sin(2 * math.pi * 0.80 * elapsed + phase)
        )

        torque = -8.0 * theta - 2.5 * true_omega + excitation
        torque = max(-9.5, min(9.5, torque))

        motor.setTorque(torque)

        writer.writerow([
            f"{elapsed:.5f}",
            *[f"{v:.8f}" for v in acc],
            *[f"{v:.8f}" for v in gyr],
            f"{torque:.8f}",
            f"{theta:.8f}",
            f"{true_omega:.8f}",
            episode_id
        ])

        sample_count += 1

print(f"Episode {episode_id} finished: {sample_count} samples")
print(f"Saved to: {output_path}")
