import numpy as np
import pytest
from ekf_model import PendulumPhysics, PendulumEKF, estimate_episode
from preprocess import read_data,prepare

def numerical_jacobian(f,x):
    eps=1e-6
    return np.column_stack([(f(x+eps*d)-f(x-eps*d))/(2*eps) for d in np.eye(2)])

@pytest.mark.parametrize('x',[[0.,0.],[.2,-.7],[-.15,.4]])
def test_jacobians(x):
    p=PendulumPhysics(); x=np.array(x)
    np.testing.assert_allclose(p.transition_jacobian(x),numerical_jacobian(lambda z:p.transition(z,.6),x),atol=1e-8)
    for gyro in (False,True):
        np.testing.assert_allclose(p.measurement_jacobian(x,.6,gyro),numerical_jacobian(lambda z:p.measurement(z,.6,gyro),x),atol=1e-7)

def test_equilibrium_and_inertia():
    p=PendulumPhysics()
    np.testing.assert_array_equal(p.transition([0,0],0),[0,0])
    np.testing.assert_allclose(p.measurement([0,0],0),[0,9.81,0])
    assert abs(p.inertia-.15155625)<1e-10

def test_convergence_and_positive_covariance():
    p=PendulumPhysics(); actual=np.array([.12,0.]); f=PendulumEKF([1e-10,1e-8],[1e-6,1e-6,1e-8])
    for i in range(300):
        torque=-8*actual[0]-2.5*actual[1]+.3*np.sin(i*.03)
        actual=p.transition(actual,torque); estimate=f.step(torque,p.measurement(actual,torque))
        assert np.linalg.eigvalsh(f.P).min()>-1e-12
    np.testing.assert_allclose(estimate,actual,atol=1e-5)

def test_filter_does_not_read_targets_or_future():
    g=prepare(read_data()); g=g[g.episode_id==1].iloc[:100].copy()
    cfg=dict(subset='B',q_diag=[1e-9,1e-7],r_diag=[1e-4,1e-4])
    first=estimate_episode(g,cfg)
    g[['true_theta','true_omega','episode_id','timestamp']]=999
    np.testing.assert_array_equal(first,estimate_episode(g,cfg))
    g.loc[g.index[60:],['acc_x','acc_y','torque']]=999
    np.testing.assert_array_equal(first[:60],estimate_episode(g,cfg)[:60])

def test_missing_observation_is_not_used():
    a=PendulumEKF([1e-9,1e-7],[1e-4,1e-4],gyro=False)
    b=PendulumEKF([1e-9,1e-7],[1e-4,1e-4],gyro=False)
    np.testing.assert_array_equal(a.step(.3,[np.nan,np.nan],False),b.step(.3,[100,100],False))

def test_angle_branch_diagnostic_preserves_primary_error():
    import pandas as pd
    from compare_ekf_gru import score
    frame=pd.DataFrame(dict(episode_id=[5],timestamp=[2.05],true_theta=[0.],true_omega=[0.]))
    rows,_=score(frame,np.array([[2*np.pi,0.]]),'B','EKF','clean','clean',1)
    angle=rows[0]
    assert np.isclose(angle['rmse'],2*np.pi)
    assert angle['wrapped_angle_rmse']<1e-12
    assert angle['angle_branch_fraction']==1.

def test_calibration_excludes_validation_and_test():
    from compare_ekf_gru import calibrate
    raw=read_data(); first=calibrate(raw)
    raw.loc[raw.episode_id.isin([4,5]),['true_theta','true_omega','acc_x','acc_y','gyro_z','torque']]=1e8
    assert calibrate(raw)==first
