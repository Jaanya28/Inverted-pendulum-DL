"""Training-only empirical consistency diagnostic; not an EKF or a physical validation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from preprocess import ROOT, read_data
from train_gru import json_write

def main():
    rows=[]; rates=[]
    df=read_data()
    for ep,g in df[df.episode_id.isin([1,2,3])].groupby('episode_id'):
        g=g[g.timestamp>3]
        rows.append(np.c_[np.sin(g.true_theta.iloc[:-1]),g.torque.iloc[:-1],g.true_omega.iloc[:-1],np.ones(len(g)-1)])
        rates.append(np.diff(g.true_omega)/.01)
    x=np.concatenate(rows); y=np.concatenate(rates); coeff=np.linalg.lstsq(x,y,rcond=None)[0]
    inertia=.5*(1.1**2/3+.035**2/4)
    expected=np.array([.5*9.81*.55/inertia,1/inertia,0,0])
    actual_inertia=.5*.55**2+.5*.5*.035**2
    axial=np.array([.5*9.81*.55/actual_inertia,1/actual_inertia,0,0])
    result=dict(columns=['sin_theta','previous_torque','omega','intercept'],fitted=coeff.tolist(),
        ideal_uniform_cylinder=expected.tolist(),identified_acceleration_rmse=float(np.sqrt(np.mean((x@coeff-y)**2))),
        ideal_model_acceleration_rmse=float(np.sqrt(np.mean((x@expected-y)**2))),
        actual_world_axial_cylinder=axial.tolist(),actual_world_acceleration_rmse=float(np.sqrt(np.mean((x@axial-y)**2))),
        source='https://raw.githubusercontent.com/cyberbotics/webots/R2025a/docs/reference/cylinder.md',
        note='R2025a Cylinder axis is local Z. Existing world offsets cylinder along Y without rotating it. '
        'Its pivot inertia is m*(L/2)^2 + m*radius^2/2, not the intended upright rod inertia. '
        'The fitted dynamics closely match this actual-world geometry. Existing data and world remain unchanged. '
        'A corrected-geometry scenario rotates both visual and collision cylinders about X by -pi/2.')
    json_write(ROOT/'results/gru/dynamics_audit.json',result)

if __name__=='__main__': main()
