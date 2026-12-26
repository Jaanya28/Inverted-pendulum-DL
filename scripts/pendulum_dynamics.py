#!/usr/bin/env python3
"""Nonlinear fixed-pivot inverted-pendulum dynamics and IMU model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class PendulumParameters:
    """Physical parameters and IMU lever arm used by the dataset model."""

    length: float = 0.55       # m, pivot to pendulum/IMU reference point
    mass: float = 0.50         # kg
    gravity: float = 9.81      # m/s^2
    damping: float = 0.0       # N m s/rad
    dt: float = 0.01           # s
    imu_arm: float = 0.55      # m, pivot to accelerometer reference point


class InvertedPendulumModel:
    """Nonlinear dynamics, state Jacobian, and IMU measurement model."""

    def __init__(self, params: Optional[PendulumParameters] = None):
        self.p = params or PendulumParameters()

    def angular_acceleration(self, state: Array, torque: float) -> float:
        """Return alpha(theta, omega, torque) from the nonlinear EOM."""
        theta, omega = np.asarray(state, dtype=float)
        p = self.p
        return (
            (p.gravity / p.length) * np.sin(theta)
            - (p.damping / (p.mass * p.length**2)) * omega
            + torque / (p.mass * p.length**2)
        )

    def dynamics(self, state: Array, torque: float) -> Array:
        """Continuous-time f(x,u)."""
        theta, omega = np.asarray(state, dtype=float)
        return np.array([omega, self.angular_acceleration(state, torque)], dtype=float)

    def dynamics_jacobian(self, state: Array, torque: float) -> Array:
        """Continuous-time A = df/dx."""
        del torque
        theta, _ = np.asarray(state, dtype=float)
        p = self.p
        return np.array(
            [
                [0.0, 1.0],
                [p.gravity / p.length * np.cos(theta),
                 -p.damping / (p.mass * p.length**2)],
            ],
            dtype=float,
        )

    def step_rk4(self, state: Array, torque: float) -> Array:
        """Propagate the nonlinear state by one fixed dt using RK4."""
        x = np.asarray(state, dtype=float)
        dt = self.p.dt
        k1 = self.dynamics(x, torque)
        k2 = self.dynamics(x + 0.5 * dt * k1, torque)
        k3 = self.dynamics(x + 0.5 * dt * k2, torque)
        k4 = self.dynamics(x + dt * k3, torque)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def transition_jacobian(self, state: Array, torque: float) -> Array:
        """First-order discrete Jacobian F = I + dt A."""
        return np.eye(2) + self.p.dt * self.dynamics_jacobian(state, torque)

    def measurement(self, state: Array, torque: float) -> Array:
        """Predict [acc_x, acc_y, gyro_z] for the dataset IMU convention.

        The accelerometer reports specific force in the pendulum body frame:
        acc_x = -r*alpha + g*sin(theta),
        acc_y = g*cos(theta) - r*omega^2.
        The gyro z-axis measures omega.
        """
        theta, omega = np.asarray(state, dtype=float)
        p = self.p
        alpha = self.angular_acceleration(state, torque)
        acc_x = -p.imu_arm * alpha + p.gravity * np.sin(theta)
        acc_y = p.gravity * np.cos(theta) - p.imu_arm * omega**2
        return np.array([acc_x, acc_y, omega], dtype=float)

    def measurement_jacobian(self, state: Array, torque: float) -> Array:
        """Measurement Jacobian H = dh/dx for [acc_x, acc_y, gyro_z]."""
        theta, omega = np.asarray(state, dtype=float)
        p = self.p
        damping_rate = p.damping / (p.mass * p.length**2)
        alpha_theta = (p.gravity / p.length) * np.cos(theta)
        alpha_omega = -damping_rate
        return np.array(
            [
                [-p.imu_arm * alpha_theta + p.gravity * np.cos(theta),
                 -p.imu_arm * alpha_omega],
                [-p.gravity * np.sin(theta), -2.0 * p.imu_arm * omega],
                [0.0, 1.0],
            ],
            dtype=float,
        )
