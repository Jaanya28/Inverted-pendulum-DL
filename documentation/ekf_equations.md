# Dataset EKF equations and Jacobians

The attached CSV is treated as a sensor/input dataset. The columns
`true_theta` and `true_omega` are reference states used only after the EKF
has finished, for error metrics and plots. They are not EKF measurements.

## State and nonlinear dynamics

\[
x_k = \begin{bmatrix}\theta_k \\ \omega_k\end{bmatrix},
\qquad \omega = \dot{\theta}.
\]

With `theta = 0` at the upright equilibrium, pendulum length `l`, mass `m`,
gravity `g`, viscous damping `b`, and applied pivot torque `u`,

\[
\dot{\theta} = \omega,
\]

\[
\dot{\omega} = \alpha(\theta,\omega,u)
 = \frac{g}{l}\sin\theta
 - \frac{b}{m l^2}\omega
 + \frac{u}{m l^2}.
\]

The implementation uses RK4 for the nonlinear state prediction.

## State transition Jacobian

The continuous-time Jacobian is

\[
A_k = \frac{\partial f}{\partial x}
= \begin{bmatrix}
0 & 1 \\
\frac{g}{l}\cos\theta_k & -\frac{b}{m l^2}
\end{bmatrix}.
\]

The EKF covariance uses the first-order discrete approximation

\[
F_k \approx I + \Delta t A_k,
\qquad
P_{k+1|k}=F_kP_{k|k}F_k^T+Q.
\]

## IMU measurement model

The available non-reference sensor channels are `acc_x`, `acc_y`, and
`gyro_z`. For a body-frame accelerometer at radius `r` from the fixed pivot,
the specific-force model used here is

\[
h_a(x_k,u_k) =
\begin{bmatrix}
-r\alpha(\theta_k,\omega_k,u_k)+g\sin\theta_k \\
g\cos\theta_k-r\omega_k^2
\end{bmatrix},
\]

and the gyro model is

\[
h_g(x_k)=\omega_k.
\]

Therefore,

\[
z_k = h(x_k,u_k)+v_k,
\qquad
h=\begin{bmatrix}h_{a,x} & h_{a,y} & h_g\end{bmatrix}^T.
\]

Let

\[
c=\frac{b}{m l^2},
\qquad
\alpha_\theta=\frac{g}{l}\cos\theta,
\qquad
\alpha_\omega=-c.
\]

The measurement Jacobian is

\[
H_k=\frac{\partial h}{\partial x}=
\begin{bmatrix}
-r\alpha_\theta+g\cos\theta & -r\alpha_\omega \\
-g\sin\theta & -2r\omega \\
0 & 1
\end{bmatrix}.
\]

## EKF correction

\[
y_k=z_k-h(\hat{x}_{k|k-1},u_k),
\]

\[
S_k=H_kP_{k|k-1}H_k^T+R,
\qquad
K_k=P_{k|k-1}H_k^TS_k^{-1},
\]

\[
\hat{x}_{k|k}=\hat{x}_{k|k-1}+K_ky_k.
\]

The code uses the Joseph covariance form:

\[
P_{k|k}=(I-KH)P_{k|k-1}(I-KH)^T+KRK^T.
\]

## Dataset configuration

The implementation uses `l = r = 0.55 m`, `m = 0.50 kg`, `g = 9.81 m/s²`,
zero nominal damping, and `dt = 0.01 s`. The filter consumes only
`acc_x`, `acc_y`, `gyro_z`, and `torque`. The first gyro sample initializes
the angular-rate estimate; the angle starts from zero with broad covariance.
