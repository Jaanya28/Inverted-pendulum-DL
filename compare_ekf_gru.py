"""Validation-selected EKF versus frozen GRU runs on exactly matched timestamps.

No test-episode labels enter calibration or tuning. Episode 5 is already a known
benchmark from the GRU study, so this is not a newly blinded test-set experiment.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/pendulum-matplotlib')
import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ekf_model import PendulumPhysics,estimate_episode
from preprocess import ROOT,DATA,TARGETS,read_data,prepare

OUT=ROOT/'results/ekf_comparison'
CONDITIONS=[('clean',1),('acc_noise',1),('gyro_noise',1),('noise',1),('noise',3),
    ('bias',1),('drift',1),('dropout',1),('delay',1),('rate50',1),('rate25',1),('torque_noise',1)]

def save(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def calibrate(raw):
    p=PendulumPhysics(); transition_errors=[]; sensor_errors=[]
    clean=prepare(raw[raw.episode_id.isin([1,2,3])])
    noisy=prepare(raw[raw.episode_id.isin([1,2,3])],corruption='augmentation',seed=10000)
    for _,g in raw[raw.episode_id.isin([1,2,3])].groupby('episode_id'):
        x=g[TARGETS].to_numpy(); u=g.torque.to_numpy()
        transition_errors.extend(x[i]-p.transition(x[i-1],u[i-1]) for i in range(1,len(g)))
    result={'physics':asdict(p),'inertia':p.inertia,'training_episodes':[1,2,3],
        'q_base':np.maximum(np.mean(np.asarray(transition_errors)**2,axis=0),[1e-12,1e-10]).tolist(),
        'transition_rmse':np.sqrt(np.mean(np.asarray(transition_errors)**2,axis=0)).tolist(),
        'target_scale':clean[TARGETS].std(ddof=0).to_list()}
    for name,df in [('clean',clean),('augmented',noisy)]:
        residual=[]
        for row in df.itertuples():
            if row.sensor_valid==0: continue
            residual.append(np.array([row.acc_x,row.acc_y,row.gyro_z])-p.measurement([row.true_theta,row.true_omega],row.torque))
        mse=np.mean(np.asarray(residual)**2,axis=0)
        result['r_base_'+name]=np.maximum(mse,[1e-8,1e-8,1e-10]).tolist()
        result['sensor_rmse_'+name]=np.sqrt(mse).tolist()
    return result

def score(frame,pred,subset,method,training,condition,scale,seed=-1):
    keep=(frame.timestamp.to_numpy()>=2.05)&np.isfinite(pred).all(1)
    g=frame.loc[keep].copy(); pred=pred[keep]
    actual=g[TARGETS].to_numpy(); rows=[]
    for j,target in enumerate(TARGETS):
        error=pred[:,j]-actual[:,j]
        rows.append(dict(subset=subset,method=method,training=training,condition=condition,scale=scale,seed=seed,
            output=target,n=len(g),rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
            bias=float(error.mean()),p95_abs_error=float(np.quantile(abs(error),.95)),
            wrapped_angle_rmse=float(np.sqrt(np.mean(np.arctan2(np.sin(error),np.cos(error))**2))) if target=='true_theta' else None,
            angle_branch_fraction=float(np.mean(abs(error)>np.pi)) if target=='true_theta' else None))
        g['pred_'+target]=pred[:,j]; g['error_'+target]=error
    return rows,g[['episode_id','timestamp']+TARGETS+['pred_'+t for t in TARGETS]+['error_'+t for t in TARGETS]]

def tune(raw,calibration):
    selected={}; results=[]
    val=prepare(raw[raw.episode_id==4]); keep=val.timestamp.to_numpy()>=2.05
    truth=val[TARGETS].to_numpy()[keep]; scales=np.asarray(calibration['target_scale'])
    for subset in 'AB':
        for regime in ['clean','augmented']:
            candidates=[]
            for qm,rm in itertools.product([1.,100.,10000.,1000000.],[.1,1.,10.,100.]):
                cfg=dict(subset=subset,q_diag=(np.asarray(calibration['q_base'])*qm).tolist(),
                    r_diag=(np.asarray(calibration['r_base_'+regime])[:3 if subset=='A' else 2]*rm).tolist(),
                    q_multiplier=qm,r_multiplier=rm,calibration=regime)
                try:
                    pred=estimate_episode(val,cfg)[keep]
                    loss=float(np.mean(((pred-truth)/scales)**2))
                    if not np.isfinite(loss): raise FloatingPointError('Nonfinite validation score')
                    candidates.append((loss,cfg)); status='ok'
                except (FloatingPointError,np.linalg.LinAlgError): loss=None; status='diverged'
                results.append(dict(**cfg,validation_mse=loss,status=status))
            loss,cfg=min(candidates,key=lambda pair:pair[0])
            cfg['validation_mse']=loss; selected[subset+'_'+regime]=cfg
            print('Selected',subset,regime,'validation MSE',loss,flush=True)
    save(OUT/'validation_search.json',results); save(OUT/'frozen_ekf_configs.json',selected)
    return selected

def report(summary,rows):
    clean=summary[(summary.condition=='clean')&(summary.training=='clean')&(summary.method.isin(['EKF','GRU']))]
    lines=['# EKF versus GRU','',
        'The comparison uses the existing simulated dataset, not newly generated or corrected-geometry data. '
        'Both methods use the same channels and previous torque, and are scored on identical episode-5 timestamps from 2.05 s.','',
        '## Clean test results','',
        '| Inputs | Method | Output | RMSE | MAE |','|---|---|---|---:|---:|']
    for r in clean.sort_values(['subset','output','method']).itertuples():
        unit='rad' if r.output=='true_theta' else 'rad/s'
        lines.append(f'| {r.subset} | {r.method} | {r.output} ({unit}) | {r.rmse_mean:.8f} | {r.mae_mean:.8f} |')
    lines+=['','GRU values average five saved training seeds. EKF is deterministic and has one result per configuration, so no artificial seed standard deviation is reported.','',
        '## Limited-history sensitivity','',
        'These filters reset their mean and covariance at the beginning of every 50-sample window. '
        'They reuse the streaming-selected covariance settings; this is a sensitivity check, not a separately optimized windowed EKF.','',
        '| Inputs | Output | 50-sample EKF RMSE |','|---|---|---:|']
    for r in summary[(summary.method=='EKF_window50')&(summary.training=='clean')].sort_values(['subset','output']).itertuples():
        lines.append(f'| {r.subset} | {r.output} | {r.rmse_mean:.8f} |')
    lines+=['','## Combined sensor-noise test','',
        'Acceleration noise SD 0.15 m/s² and gyro noise SD 0.03 rad/s; identical corrupted input streams. '
        'Clean means clean-trained GRU or clean-residual-calibrated EKF; augmented means the synthetic augmentation calibration/training.','',
        '| Inputs | Method | Calibration/training | Output | RMSE |','|---|---|---|---|---:|']
    for r in summary[(summary.condition=='noise')&(summary.scale==1)].sort_values(['subset','training','output','method']).itertuples():
        lines.append(f'| {r.subset} | {r.method} | {r.training} | {r.output} | {r.rmse_mean:.8f} |')
    lines+=['',
        '## Observed tradeoffs','',
        '- The streaming EKF is substantially more accurate on clean A and B for this closely matched simulator.',
        '- In no-gyro B, resetting the EKF every 50 samples worsens its result; the selected GRU is more accurate than this reset EKF. The reset EKF was not separately retuned.',
        '- The clean-calibrated EKF is overconfident under added noise. Some angle estimates select an incorrect nonlinear branch, including offsets near a full revolution.',
        '- With augmented calibration/training, EKF is stronger in the combined-noise A test; GRU is stronger in the combined-noise B test. These rankings are conditional, not universal.',
        '- Primary angle errors are unwrapped joint-angle errors, matching the original GRU task. `wrapped_angle_rmse` is an additional orientation-only diagnostic, and `angle_branch_fraction` records errors exceeding pi. Full-revolution offsets can inflate unwrapped errors while representing similar orientation. No state estimates were altered after seeing test results.','',
        '## Protocol','',
        '- A: accelerometer X/Y + gyro Z + previous torque. B: accelerometer X/Y + previous torque.',
        '- Physical constants come from the existing world: mass 0.5 kg, sensor radius 0.55 m, cylinder radius 0.035 m, gravity 9.81 m/s² and timestep 0.01 s.',
        '- Existing geometry has cylinder axis parallel to hinge Z. Inertia is m*r_sensor² + m*r_cylinder²/2 = 0.15155625 kg m². This is not the intended upright-rod inertia.',
        '- Process residuals and measurement residuals are calibrated using episodes 1–3 only. No dynamics coefficients are fitted to episode 5.',
        '- Each A/B and clean/augmented covariance calibration has 16 Q/R scale candidates selected on clean episode 4, using target-standardized MSE.',
        '- Clean and augmented covariance calibrations are separate. Augmented calibration uses the same synthetic augmentation family as the GRU, with seed 10000. It is a stress-test calibration, not a real sensor specification.',
        '- All configurations are frozen before test evaluation. No GRUs are retrained, and no EKF parameters are changed based on test results.',
        '- Episode 5 results were already known from the earlier GRU work. This is a validation-tuned comparison on an existing benchmark, not a newly blinded test.',
        '- Initial EKF mean is [0, 0], with covariance diag(0.25², 1²). True initial states are never supplied.',
        '- Main EKF carries its state through each episode; the GRU uses its selected 50-sample window. EKF_window50 resets the filter for each window as an equal-history sensitivity check.',
        '- The measurement function approximates the IMU acceleration using finite-step tangential velocities projected into the current body frame, plus gravity reaction. Its mismatch is measured on training data and represented in R.',
        '- Joseph-form covariance updates and linear solves are used. Missing/stale measurements identified by the shared validity mask skip the EKF observation update; prediction continues.',
        '- Twelve corruption conditions reproduce the saved GRU experiments, including noise, bias, drift, dropout, delay, slower sensor updates and torque noise. EKF covariances stay fixed across conditions.',
        '- Torque uncertainty is not modeled as a shared process/measurement noise cross-covariance; the torque-noise scenario is a sensitivity test of this simplified EKF.',
        '- Invalid/divergent candidates are recorded. The filter does not use the feedback-control equation to reconstruct the targets.','',
        '## Interpretation limits','',
        'This EKF has access to the simulator physics and geometry, whereas the GRU learns from examples. '
        'Performance on this nearly noise-free, closely matched simulator can strongly favor a model-based filter. '
        'That does not establish the same ranking under unknown physics or on real hardware. '
        'The direct gyro remains an exact velocity baseline for clean A. '
        'B removes that direct measurement, but feedback torque still contains state-related information for both methods. '
        'Episode-1 provenance and the original world geometry limitations remain unchanged.','',
        '## Files','',
        '- `comparison_metrics.csv`: every evaluated method, subset, condition and seed.',
        '- `comparison_summary.csv`: means and seed variability, with distinct configurations kept separate.',
        '- `calibration.json`, `validation_search.json`, `frozen_ekf_configs.json`, `protocol.json`: calibration and selection evidence.',
        '- `predictions/`: all EKF prediction CSVs and truth/GRU/EKF overlay plots.',
        '- `clean_rmse_comparison.png`: clean-test summary figure.',
        '- `documentation/ekf_comparison.md`: a copy of this report.','',
        'Run `.venv/bin/python compare_ekf_gru.py` from the repository root. '
        'It reuses frozen configs and refuses dataset/protocol changes in an existing output directory.','',
        'References: [EKF equations](https://hankyang.seas.harvard.edu/OptimalControlEstimation/output-feedback.html), '
        '[R2025a cylinder geometry](https://raw.githubusercontent.com/cyberbotics/webots/R2025a/docs/reference/cylinder.md).','']
    text='\n'.join(lines); (OUT/'README.md').write_text(text); (ROOT/'documentation/ekf_comparison.md').write_text(text)

def main():
    OUT.mkdir(parents=True,exist_ok=True); raw=read_data()
    protocol=dict(dataset_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),train=[1,2,3],validation=[4],test=[5],
        score_start=2.05,conditions=CONDITIONS,corruption_seed=910,q_grid=[1.,100.,10000.,1000000.],r_grid=[.1,1.,10.,100.],
        model='offset-cylinder discrete kinematics v1',history_sensitivity=50)
    if (OUT/'protocol.json').exists():
        if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(protocol)):
            raise ValueError('Protocol/data changed: use a separate output directory')
    save(OUT/'protocol.json',protocol)
    import platform
    import importlib.metadata
    save(OUT/'implementation.json',dict(python=platform.python_version(),
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','matplotlib']},
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ['ekf_model.py','compare_ekf_gru.py','preprocess.py']}))
    calibration=calibrate(raw); save(OUT/'calibration.json',calibration)
    configs=json.loads((OUT/'frozen_ekf_configs.json').read_text()) if (OUT/'frozen_ekf_configs.json').exists() else tune(raw,calibration)
    rows=[]
    for subset in 'AB':
        for regime in ['clean','augmented']:
            cfg=configs[subset+'_'+regime]
            for condition,scale in CONDITIONS:
                df=prepare(raw[raw.episode_id==5],corruption=condition,scale=scale)
                start=time.perf_counter(); pred=estimate_episode(df,cfg); latency=(time.perf_counter()-start)*1000/len(df)
                m,frame=score(df,pred,subset,'EKF',regime,condition,scale)
                for r in m: r['streaming_ms_per_step']=latency
                rows.extend(m)
                dest=OUT/'predictions'/f'{subset}_{regime}_{condition}_{scale}'; dest.mkdir(parents=True,exist_ok=True)
                frame.to_csv(dest/'ekf_results.csv',index=False)
                gru_frames=[]
                for seed in range(5):
                    path=ROOT/'results/gru/runs'/f'final_{subset}_{regime}_s{seed}'/'test'/f'{condition}_{scale}'/'gru_results.csv'
                    g=pd.read_csv(path)
                    aligned=frame[['episode_id','timestamp']+TARGETS].merge(g[['episode_id','timestamp']+['pred_'+t for t in TARGETS]],
                        on=['episode_id','timestamp'],validate='one_to_one',how='inner',sort=False)
                    if len(aligned)!=len(frame) or len(g)!=len(frame): raise ValueError('Comparison timestamps differ')
                    metrics,_=score(aligned,aligned[['pred_'+t for t in TARGETS]].to_numpy(),subset,'GRU',regime,condition,scale,seed)
                    rows.extend(metrics); gru_frames.append(aligned)
                if condition=='clean':
                    mean_gru=np.mean([g[['pred_'+t for t in TARGETS]].to_numpy() for g in gru_frames],axis=0)
                    for j,target in enumerate(TARGETS):
                        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
                        t=frame.timestamp; actual=frame[target]
                        axes[0].plot(t,actual,label='Ground truth',color='black',lw=1.4)
                        axes[0].plot(t,frame['pred_'+target],label='EKF',lw=1.)
                        axes[0].plot(t,mean_gru[:,j],label='GRU: mean prediction of 5 seeds',lw=1.,alpha=.8)
                        axes[1].plot(t,frame['pred_'+target]-actual,label='EKF error')
                        axes[1].plot(t,mean_gru[:,j]-actual,label='GRU mean-prediction error',alpha=.8)
                        unit='rad' if target=='true_theta' else 'rad/s'
                        axes[0].set_ylabel(unit); axes[0].legend(); axes[1].set(xlabel='Time (s)',ylabel='Error ('+unit+')'); axes[1].legend()
                        fig.suptitle(f'{subset} — {regime} calibration/training — clean episode 5'); fig.tight_layout()
                        fig.savefig(dest/(target+'_comparison.png'),dpi=150); plt.close(fig)
                print('Evaluated',subset,regime,condition,scale,flush=True)
            # Clean equal-history comparison with the already selected streaming config.
            df=prepare(raw[raw.episode_id==5]); pred=estimate_episode(df,cfg,window=50)
            m,frame=score(df,pred,subset,'EKF_window50',regime,'clean',1); rows.extend(m)
            frame.to_csv(OUT/'predictions'/f'{subset}_{regime}_window50.csv',index=False)
    d=pd.DataFrame(rows); d.to_csv(OUT/'comparison_metrics.csv',index=False)
    group=['subset','method','training','condition','scale','output']
    summary=d.groupby(group).agg(rmse_mean=('rmse','mean'),rmse_std=('rmse','std'),mae_mean=('mae','mean'),n=('n','min'),runs=('rmse','count')).reset_index()
    summary.to_csv(OUT/'comparison_summary.csv',index=False)
    angle_diagnostics=d[d.output=='true_theta'].groupby(['subset','method','training','condition','scale']).agg(
        wrapped_rmse_mean=('wrapped_angle_rmse','mean'),branch_fraction_mean=('angle_branch_fraction','mean')).reset_index()
    angle_diagnostics.to_csv(OUT/'angle_diagnostics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,target in zip(axes,TARGETS):
        g=summary[(summary.condition=='clean')&(summary.training=='clean')&(summary.output==target)]
        ax.bar([f'{r.subset}\n{r.method}' for r in g.itertuples()],g.rmse_mean)
        ax.set_yscale('log'); ax.set(title='Angle' if target=='true_theta' else 'Angular velocity',ylabel='RMSE (log scale)')
        ax.tick_params(axis='x',labelsize=8)
    fig.tight_layout(); fig.savefig(OUT/'clean_rmse_comparison.png',dpi=150); plt.close(fig)
    report(summary,rows)
    print('Completed:',len(rows),'metric rows.',flush=True)

if __name__=='__main__': main()
