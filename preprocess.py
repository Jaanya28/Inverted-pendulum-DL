"""Episode-safe, causal preprocessing. Raw files are never modified."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results/final_handoff/pendulum_dataset_5episodes_gt.csv'
TARGETS = ['true_theta', 'true_omega']
FEATURES = {
    'A': ['acc_x', 'acc_y', 'gyro_z', 'torque'],
    'B': ['acc_x', 'acc_y', 'torque'],
    'C': ['acc_x', 'acc_y', 'gyro_z'],
    'D': ['acc_x', 'acc_y'],
    'E': ['gyro_z', 'torque'],
    'F': ['gyro_z'],
    'G': ['torque'],
}

def read_data(path=DATA):
    df = pd.read_csv(path)
    required = ['timestamp', 'episode_id', *TARGETS, 'acc_x', 'acc_y', 'gyro_z', 'torque']
    if not set(required).issubset(df):
        raise ValueError('Missing required dataset columns')
    if not np.isfinite(df[required].to_numpy()).all():
        raise ValueError('Nonfinite data')
    if df.duplicated(['episode_id', 'timestamp']).any():
        raise ValueError('Duplicate episode/timestamp')
    for _, ep in df.groupby('episode_id', sort=False):
        if not np.allclose(np.diff(ep.timestamp), .01, atol=1e-7):
            raise ValueError('Expected ordered 100 Hz samples inside each episode')
    return df

def audit(out):
    df = read_data()
    report = {'dataset': str(DATA.relative_to(ROOT)), 'sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
              'rows': len(df), 'columns': list(df), 'constant_channels': [c for c in df if df[c].nunique() == 1],
              'gyro_max_abs_target_error': float((df.gyro_z-df.true_omega).abs().max()), 'episodes': {}}
    for ep, g in df.groupby('episode_id'):
        raw = pd.read_csv(ROOT / f'dataset/raw/episode_gt_{ep:02d}.csv')
        shared = raw.merge(g, on=['episode_id', 'timestamp'], suffixes=('_raw','_combined'))
        cols = [c for c in TARGETS + FEATURES['A']]
        mismatches = np.zeros(len(shared), dtype=bool)
        for c in cols:
            mismatches |= ~np.isclose(shared[c+'_raw'], shared[c+'_combined'], atol=1e-10, rtol=0)
        report['episodes'][str(ep)] = {'rows': len(g), 'start': float(g.timestamp.iloc[0]),
            'end': float(g.timestamp.iloc[-1]), 'initial_theta': float(g.true_theta.iloc[0]),
            'theta_min': float(g.true_theta.min()), 'theta_max': float(g.true_theta.max()),
            'raw_rows': len(raw), 'shared_rows_different': int(mismatches.sum()),
            'raw_initial_theta': float(raw.true_theta.iloc[0])}
    report['provenance_limitation'] = ('Episode 1 in combined data differs from retained raw episode. '
        'No reconstruction script or replacement source is available. Combined handoff is used as supplied, '
        'not claimed to be reconstructed or independently validated simulation output.')
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out)/'dataset_audit.json').write_text(json.dumps(report, indent=2))
    return report

def prepare(df, lag=1, corruption='clean', seed=910, scale=1.):
    """Perturb whole episode streams before windows; never touch targets.

    Units: acceleration m/s², angular rate rad/s, torque N m. Synthetic stress
    levels are protocol choices, not calibrated specifications of a real IMU.
    """
    pieces = []
    for ep, original in df.groupby('episode_id', sort=True):
        g = original.copy()
        rng = np.random.default_rng(seed + int(ep)*1009)
        cols = ['acc_x','acc_y','gyro_z','torque']
        n = len(g)
        mask = np.ones(n)
        if corruption in ('noise', 'acc_noise', 'gyro_noise', 'augmentation'):
            for c, sigma in [('acc_x',.15),('acc_y',.15),('gyro_z',.03)]:
                if corruption == 'acc_noise' and c == 'gyro_z': continue
                if corruption == 'gyro_noise' and c != 'gyro_z': continue
                g[c] += rng.normal(0,sigma*scale,n)
        if corruption in ('bias', 'augmentation'):
            for c, bias in [('acc_x',.15),('acc_y',-.10),('gyro_z',.03)]:
                g[c] += bias*scale
        if corruption == 'drift':
            for c, drift in [('acc_x',.3),('acc_y',-.2),('gyro_z',.06)]:
                g[c] += np.linspace(0,drift*scale,n)
        if corruption == 'torque_noise':
            g['torque'] += rng.normal(0,.1*scale,n)
        if corruption in ('dropout', 'augmentation'):
            missing = rng.random(n) < .05
            if corruption == 'dropout':
                for start in range(300,n,700): missing[start:start+20] = True
            missing[0] = False
            g.loc[g.index[missing],cols[:3]] = np.nan
            g[cols[:3]] = g[cols[:3]].ffill()
            mask[missing] = 0
        if corruption in ('delay', 'rate50', 'rate25'):
            if corruption == 'delay':
                # Causal delay; trim unavailable prefix below.
                g[cols[:3]] = g[cols[:3]].shift(3)
                mask[:3] = 0
            else:
                factor = 2 if corruption == 'rate50' else 4
                missing = np.arange(n) % factor != 0
                g.loc[g.index[missing],cols[:3]] = np.nan
                g[cols[:3]] = g[cols[:3]].ffill()
                mask[missing] = 0
        g['sensor_valid'] = mask
        if lag:
            g['torque'] = g.torque.shift(lag)
        # Uniform loss of lag rows in every feature subset keeps alignment fair.
        g = g.dropna(subset=cols).copy()
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)

def fit_scaler(df, features, targets, train_episodes):
    train = df[df.episode_id.isin(train_episodes)]
    if train.empty: raise ValueError('No training samples')
    def stats(cols):
        a = train[cols].to_numpy(float)
        return a.mean(0).tolist(), np.maximum(a.std(0),1e-6).tolist()
    xm,xs = stats(features); ym,ys = stats(targets)
    if 'sensor_valid' in features:
        i=features.index('sensor_valid'); xm[i]=0.; xs[i]=1.
    return dict(features=features, targets=targets, x_mean=xm,x_std=xs,y_mean=ym,y_std=ys)

def windows(df, episodes, scaler, length, stride=1, shuffle_history=False, seed=0):
    if length < 1 or stride < 1: raise ValueError('Invalid window parameters')
    xx, yy, metadata = [], [], []
    rng = np.random.default_rng(seed)
    for ep,g in df[df.episode_id.isin(episodes)].groupby('episode_id',sort=True):
        x = ((g[scaler['features']].to_numpy()-scaler['x_mean'])/scaler['x_std']).astype('float32')
        y = ((g[scaler['targets']].to_numpy()-scaler['y_mean'])/scaler['y_std']).astype('float32')
        for end in range(length-1,len(g),stride):
            a = x[end-length+1:end+1].copy()
            if shuffle_history and length>2: a[:-1] = a[rng.permutation(length-1)]
            xx.append(a); yy.append(y[end])
            metadata.append((int(ep),float(g.timestamp.iloc[end])))
    if not xx: raise ValueError('No windows available')
    return np.stack(xx),np.stack(yy),pd.DataFrame(metadata,columns=['episode_id','timestamp'])
