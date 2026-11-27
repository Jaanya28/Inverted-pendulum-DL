"""Reproducible fresh-episode collector; configured through PENDULUM_SCENARIO."""
from controller import Supervisor
import csv
import json
import math
import os
from pathlib import Path

cfg=json.loads(Path(os.environ['PENDULUM_SCENARIO']).read_text())
robot=Supervisor(); dt=int(robot.getBasicTimeStep()); step=dt/1000
motor=robot.getDevice('pendulum_motor'); pos=robot.getDevice('pendulum_position')
acc=robot.getDevice('imu_accelerometer'); gyro=robot.getDevice('imu_gyro')
for sensor in (pos,acc,gyro): sensor.enable(dt)
node=robot.getFromDef('PENDULUM_LINK')
out=Path(cfg['output']); out.parent.mkdir(parents=True,exist_ok=True)
if out.exists(): raise RuntimeError('Refusing to overwrite an episode')
motor.setVelocity(1.); motor.setPosition(cfg['initial_angle'])
previous=None; stable=0; settled=False
for _ in range(round(8/step)):
    if robot.step(dt)==-1: break
    theta=pos.getValue()
    if previous is not None:
        stable=stable+1 if abs(theta-cfg['initial_angle'])<.01 and abs(theta-previous)/step<.05 else 0
    previous=theta
    if stable>=10: settled=True; break
status={'settled':settled,'samples':0,'unstable':False,'config':cfg}
if not settled:
    out.with_suffix('.status.json').write_text(json.dumps(status,indent=2)); robot.simulationQuit(2)
else:
    motor.setPosition(float('inf')); motor.setTorque(0.)
    if cfg.get('initial_omega',0):
        node.setVelocity([0,0,0,0,0,cfg['initial_omega']])
    robot.step(dt)
    with out.open('x',newline='') as f:
        writer=csv.writer(f); writer.writerow(['timestamp','acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','torque','true_theta','true_omega','episode_id'])
        for i in range(1,round(cfg['duration']/step)+1):
            if robot.step(dt)==-1: break
            elapsed=i*step; theta=pos.getValue(); omega=node.getVelocity()[5]
            excitation=sum(a*math.sin(2*math.pi*freq*elapsed+cfg['phase']) for a,freq in zip(cfg['amplitudes'],cfg['frequencies']))
            torque=max(-9.5,min(9.5,-cfg['kp']*theta-cfg['kd']*omega+excitation))
            motor.setTorque(torque)
            # External disturbance is deliberately not reported as actuator torque.
            if cfg.get('disturbance',0) and 10<=elapsed<10.2:
                node.addTorque([0,0,cfg['disturbance']],False)
            writer.writerow([f'{elapsed:.5f}',*acc.getValues(),*gyro.getValues(),torque,theta,omega,cfg['episode_id']])
            status['samples']+=1
            if abs(theta)>1.2:
                status['unstable']=True; break
    out.with_suffix('.status.json').write_text(json.dumps(status,indent=2))
    robot.simulationQuit(0 if not status['unstable'] else 3)
