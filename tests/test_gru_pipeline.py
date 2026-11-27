import numpy as np
import pandas as pd
import pytest
from preprocess import read_data, prepare, fit_scaler, windows, FEATURES, TARGETS
from train_gru import train
from evaluate_gru import load_run, infer

def test_windows_are_causal_and_episode_local():
    df=prepare(read_data())
    scaler=fit_scaler(df,FEATURES['A'],TARGETS,[1,2,3])
    x,y,m=windows(df,[1,2],scaler,50,stride=53)
    for i,row in m.iterrows():
        g=df[(df.episode_id==row.episode_id)&(df.timestamp<=row.timestamp)].tail(50)
        np.testing.assert_allclose(x[i]*scaler['x_std']+scaler['x_mean'],g[FEATURES['A']],atol=2e-6)
        np.testing.assert_allclose(y[i]*scaler['y_std']+scaler['y_mean'],g[TARGETS].iloc[-1],atol=1e-7)

def test_scaling_ignores_validation_and_test():
    df=prepare(read_data()); before=fit_scaler(df,FEATURES['A'],TARGETS,[1,2,3])
    df.loc[df.episode_id.isin([4,5]),FEATURES['A']+TARGETS]=1e9
    assert fit_scaler(df,FEATURES['A'],TARGETS,[1,2,3])==before

def test_lag_and_corruption_preserve_targets():
    raw=read_data(); clean=prepare(raw); noisy=prepare(raw,corruption='augmentation')
    np.testing.assert_array_equal(clean[TARGETS],noisy[TARGETS])
    for ep,g in clean.groupby('episode_id'):
        np.testing.assert_array_equal(g.torque,raw[raw.episode_id==ep].torque.iloc[:-1])
    scaler=fit_scaler(clean,FEATURES['A']+['sensor_valid'],TARGETS,[1,2,3])
    x,_,_=windows(noisy,[1],scaler,10)
    assert np.isfinite(x).all() and set(np.unique(x[:,:,-1])) <= {0.,1.}

@pytest.mark.parametrize('kind',['gru','lstm','cnn','mlp','window_mlp','ridge','mean'])
def test_checkpoint_roundtrip(tmp_path,kind):
    config=dict(kind=kind,epochs=1,window=10,hidden=8,train_stride=50)
    train(config,tmp_path)
    ck,model=load_run(tmp_path)
    x,_,_=windows(prepare(read_data()),[4],ck['scaler'],10,stride=100)
    first=infer(ck,model,x); ck2,m2=load_run(tmp_path)
    np.testing.assert_array_equal(first,infer(ck2,m2,x))
    assert first.shape==(len(x),2) and np.isfinite(first).all()

def test_test_episode_cannot_be_used_for_training(tmp_path):
    with pytest.raises(ValueError,match='sealed'):
        train(dict(train_episodes=[1,2,5]),tmp_path)
