from controller import Supervisor
import csv
import math
import os
from pathlib import Path

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

# Devices
motor = robot.getDevice("pendulum_motor")
position = robot.getDevice("pendulum_position")
gyro = robot.getDevice("imu_gyro")

position.enable(timestep)
gyro.enable(timestep)

# Independent Webots ground-truth velocity source
node = robot.getFromDef("PENDULUM_LINK")
if node is None:
    raise RuntimeError("PENDULUM_LINK not found in the world.")

# Configuration
initial_angle = float(os.environ.get("INITIAL_ANGLE", "0.10"))
episode_id = int(os.environ.get("EPISODE_ID", "99"))
phase = episode_id * 0.7
duration = 30.0

# Position the pendulum and wait for it to settle
motor.setVelocity(1.0)
motor.setPosition(initial_angle)

previous_theta = None
previous_time = None
stable_count = 0
settled = False

print(f"Positioning pendulum at {initial_angle:.3f} rad...")

while robot.step(timestep) != -1:
    t = robot.getTime()
    theta = position.getValue()

    if previous_theta is not None:
        dt = t - previous_time
        omega = (theta - previous_theta) / dt if dt > 0 else float("inf")

        if abs(theta - initial_angle) < 0.01 and abs(omega) < 0.05:
            stable_count += 1
        else:
            stable_count = 0

        if stable_count >= 10:
            settled = True
            break

    previous_theta = theta
    previous_time = t

    if t > 8.0:
        break

if not settled:
    raise RuntimeError("Pendulum did not settle. Check the motor and position sensor.")

# Switch from position control to torque control
motor.setPosition(float("inf"))
motor.setTorque(0.0)

output = Path.home() / "Desktop/Pendulum_Project/data/angular_velocity_validation.csv"
output.parent.mkdir(parents=True, exist_ok=True)

print("Pendulum settled. Starting 30-second validation run...")

start_time = robot.getTime()
previous_theta = None
previous_time = None
sample_count = 0

with output.open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "timestamp",
        "position_theta",
        "finite_difference_omega",
        "gyro_z",
        "supervisor_omega_z",
        "torque"
    ])

    while robot.step(timestep) != -1:
        t = robot.getTime()
        elapsed = t - start_time

        if elapsed >= duration:
            break

        theta = position.getValue()
        gyro_z = gyro.getValues()[2]

        # Independent angular velocity from Webots physics state
        supervisor_omega_z = node.getVelocity()[5]

        if previous_theta is None:
            previous_theta = theta
            previous_time = t
            continue

        dt = t - previous_time
        if dt <= 0:
            continue

        # Finite-difference angular velocity
        omega_fd = (theta - previous_theta) / dt

        # Same feedback and excitation used in the main controller
        excitation = (
            1.2 * math.sin(2.0 * math.pi * 0.35 * elapsed + phase)
            + 0.6 * math.sin(2.0 * math.pi * 0.8 * elapsed + phase)
        )

        torque = -8.0 * theta - 2.5 * omega_fd + excitation
        torque = max(-9.5, min(9.5, torque))

        motor.setTorque(torque)

        writer.writerow([
            f"{elapsed:.5f}",
            f"{theta:.8f}",
            f"{omega_fd:.8f}",
            f"{gyro_z:.8f}",
            f"{supervisor_omega_z:.8f}",
            f"{torque:.8f}"
        ])

        previous_theta = theta
        previous_time = t
        sample_count += 1

print("\nAngular velocity validation complete.")
print("Samples recorded:", sample_count)
print("Saved to:", output)
