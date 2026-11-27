"""Two-state EKF for the existing R2025a world (offset Z-axis cylinder).

State: [angle rad, angular velocity rad/s]. Input: previous motor torque N m.
No ground truth, timestamp, controller law, or episode identifier enters the filter.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PendulumPhysics:
    mass: float = .5
    sensor_radius: float = .55
    cylinder_radius: float = .035
    gravity: float = 9.81
    dt: float = .01

    @property
    def inertia(self):
        # Cylinder axis and hinge axis are both Z in the original world.
        return self.mass*self.sensor_radius**2 + .5*self.mass*self.cylinder_radius**2

    @property
    def a(self): return self.mass*self.gravity*self.sensor_radius/self.inertia

    @property
    def b(self): return 1/self.inertia

    def transition(self,x,torque):
        theta,omega=x
        next_omega=omega+self.dt*(self.a*np.sin(theta)+self.b*torque)
        return np.array([theta+self.dt*next_omega,next_omega])

    def transition_jacobian(self,x):
        c=self.a*np.cos(x[0]); dt=self.dt
        return np.array([[1+dt*dt*c,dt],[dt*c,1.]])

    def measurement(self,x,torque,gyro=True):
        """Finite-step specific acceleration in the rotating IMU frame.

        Reconstruct the preceding angle from the semi-implicit position update,
        and preceding angular rate from dynamics. Difference the tangential
        sensor velocities, project into the current body frame, then add the
        gravity reaction. This remains an approximation to Webots' sensor update.
        """
        theta,omega=x; dt=self.dt; r=self.sensor_radius
        previous_theta=theta-dt*omega
        previous_omega=omega-dt*(self.a*np.sin(previous_theta)+self.b*torque)
        delta=dt*omega
        ax=-r/dt*(omega-previous_omega*np.cos(delta))+self.gravity*np.sin(theta)
        ay=-r/dt*previous_omega*np.sin(delta)+self.gravity*np.cos(theta)
        return np.array([ax,ay,omega] if gyro else [ax,ay])

    def measurement_jacobian(self,x,torque,gyro=True):
        theta,omega=x; dt=self.dt; r=self.sensor_radius
        previous_theta=theta-dt*omega
        previous_omega=omega-dt*(self.a*np.sin(previous_theta)+self.b*torque)
        c=self.a*np.cos(previous_theta)
        dw=np.array([-dt*c,1+dt*dt*c]); dd=np.array([0.,dt]); delta=dt*omega
        hx=-r/dt*(np.array([0.,1.])-dw*np.cos(delta)+previous_omega*np.sin(delta)*dd)
        hx+=np.array([self.gravity*np.cos(theta),0.])
        hy=-r/dt*(dw*np.sin(delta)+previous_omega*np.cos(delta)*dd)
        hy-=np.array([self.gravity*np.sin(theta),0.])
        return np.vstack([hx,hy,[0.,1.]] if gyro else [hx,hy])

class PendulumEKF:
    def __init__(self,q_diag,r_diag,gyro=True,physics=None):
        self.physics=physics or PendulumPhysics(); self.gyro=gyro
        self.Q=np.diag(np.asarray(q_diag,dtype=float)); self.R=np.diag(np.asarray(r_diag,dtype=float))
        if self.Q.shape!=(2,2) or self.R.shape!=((3,3) if gyro else (2,2)):
            raise ValueError('Incorrect noise covariance dimensions')
        if np.any(np.diag(self.Q)<=0) or np.any(np.diag(self.R)<=0):
            raise ValueError('Covariance diagonals must be positive')
        self.x=np.zeros(2); self.P=np.diag([.25**2,1.**2])

    def step(self,torque,measurement,valid=True):
        F=self.physics.transition_jacobian(self.x)
        self.x=self.physics.transition(self.x,float(torque))
        self.P=F@self.P@F.T+self.Q
        if valid:
            H=self.physics.measurement_jacobian(self.x,torque,self.gyro)
            residual=np.asarray(measurement)-self.physics.measurement(self.x,torque,self.gyro)
            S=H@self.P@H.T+self.R
            K=np.linalg.solve(S,H@self.P).T
            self.x=self.x+K@residual
            A=np.eye(2)-K@H
            self.P=A@self.P@A.T+K@self.R@K.T  # Joseph covariance update
        self.P=(self.P+self.P.T)/2
        if not np.isfinite(self.x).all() or not np.isfinite(self.P).all():
            raise FloatingPointError('EKF diverged')
        return self.x.copy()

def estimate_episode(frame,config,window=None):
    """Streaming by default; window resets provide an equal-history sensitivity test."""
    gyro=config['subset']=='A'
    columns=['acc_x','acc_y']+(['gyro_z'] if gyro else [])
    z=frame[columns].to_numpy(float); u=frame.torque.to_numpy(float)
    valid=frame.sensor_valid.to_numpy()>0
    predictions=np.full((len(frame),2),np.nan)
    filt=PendulumEKF(config['q_diag'],config['r_diag'],gyro=gyro)
    if window is None:
        for i in range(len(frame)): predictions[i]=filt.step(u[i],z[i],valid[i])
    else:
        for end in range(window-1,len(frame)):
            filt=PendulumEKF(config['q_diag'],config['r_diag'],gyro=gyro)
            for i in range(end-window+1,end+1): state=filt.step(u[i],z[i],valid[i])
            predictions[end]=state
    return predictions
