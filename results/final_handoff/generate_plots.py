import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("data/final_handoff/pendulum_dataset_5episodes_gt.csv")
OUT = Path("data/final_handoff/figures")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

episodes = sorted(df["episode_id"].unique())

# 1. Pendulum angle
plt.figure(figsize=(12, 5))
for ep in episodes:
    d = df[df.episode_id == ep]
    plt.plot(d.timestamp, d.true_theta, label=f"Episode {ep}")
plt.xlabel("Time (s)")
plt.ylabel("Angle (rad)")
plt.title("Inverted Pendulum: Angular Position")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT / "01_angle.png", dpi=200)
plt.close()

# 2. Angular velocity
plt.figure(figsize=(12, 5))
for ep in episodes:
    d = df[df.episode_id == ep]
    plt.plot(d.timestamp, d.true_omega, label=f"Episode {ep}")
plt.xlabel("Time (s)")
plt.ylabel("Angular velocity (rad/s)")
plt.title("Inverted Pendulum: Angular Velocity")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT / "02_angular_velocity.png", dpi=200)
plt.close()

# 3. Applied torque
plt.figure(figsize=(12, 5))
for ep in episodes:
    d = df[df.episode_id == ep]
    plt.plot(d.timestamp, d.torque, label=f"Episode {ep}")
plt.xlabel("Time (s)")
plt.ylabel("Torque (N m)")
plt.title("Applied Control Torque")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT / "03_torque.png", dpi=200)
plt.close()

# 4. IMU measurements
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

for ep in episodes:
    d = df[df.episode_id == ep]
    axes[0].plot(d.timestamp, d.acc_x, label=f"Episode {ep}")
    axes[1].plot(d.timestamp, d.gyro_z, label=f"Episode {ep}")

axes[0].set_ylabel("Acceleration X (m/s²)")
axes[0].set_title("Accelerometer X")
axes[1].set_ylabel("Angular rate Z (rad/s)")
axes[1].set_xlabel("Time (s)")
axes[1].set_title("Gyroscope Z")

for ax in axes:
    ax.grid(True)
    ax.legend()

fig.tight_layout()
fig.savefig(OUT / "04_imu_measurements.png", dpi=200)
plt.close(fig)

print("Plots saved in:", OUT)
for f in sorted(OUT.glob("*.png")):
    print(f.name, f.stat().st_size, "bytes")
