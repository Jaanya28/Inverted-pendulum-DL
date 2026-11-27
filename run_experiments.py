"""Resumable bounded experiment programme; freezes selection before test evaluation."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
import pandas as pd
from preprocess import ROOT, DATA, audit, read_data, FEATURES
from train_gru import train, DEFAULT, json_write, plt
from evaluate_gru import evaluate

OUT=ROOT/'results/gru'

def schedule():
    jobs=[]
    def add(family, configs, seeds=range(3)):
        for c in configs:
            for seed in seeds: jobs.append(dict(family=family,config=dict(c,seed=seed)))
    add('sensor_ablation',[dict(subset=s) for s in FEATURES])
    add('baseline',[dict(kind=k,subset=s,window=1 if k in ('mean','ridge','mlp') else 50)
        for s in 'AB' for k in ('mean','ridge','mlp','window_mlp','lstm','cnn')])
    add('history',[dict(subset=s,window=w) for s in 'AB' for w in (1,10,25,100,200)])
    add('torque_timing',[dict(subset=s,lag=0) for s in ('A','B','G')])
    add('single_target',[dict(subset=s,targets=[target]) for s in 'AB' for target in ('true_theta','true_omega')])
    add('shuffled_history_training',[dict(subset=s,shuffle_history=True) for s in 'AB'])
    # Bounded balanced alternatives, not an exhaustive Cartesian product.
    candidates=[dict(hidden=16),dict(hidden=64),dict(hidden=128),dict(layers=2,dropout=.15),
        dict(lr=.0003),dict(lr=.003),dict(batch=32),dict(batch=64),
        dict(weight_decay=.001),dict(loss='huber')]
    add('tuning',[dict(subset=s,**v) for s in 'AB' for v in candidates])
    for j in jobs:
        raw=json.dumps(j,sort_keys=True).encode(); j['id']=j['family']+'_'+hashlib.sha256(raw).hexdigest()[:10]
    return jobs

def execute(job,epochs):
    c=dict(DEFAULT,**job['config']); c['epochs']=epochs
    run=OUT/'runs'/job['id']; start=time.time()
    result=train(c,run)
    if not (run/'validation/metrics.json').exists(): evaluate(run,output=run/'validation',plots=False)
    print(f"{job['id']}: val={result['best_val_mse']:.6f}, {time.time()-start:.1f}s",flush=True)
    result=dict(result); result['epochs_completed']=result.pop('epochs')
    return dict(id=job['id'],family=job['family'],**c,**result)

def main(epochs=35):
    OUT.mkdir(parents=True,exist_ok=True); audit(OUT)
    env=dict(python=platform.python_version(),platform=platform.platform(),
        dataset_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        packages=subprocess.check_output([str(ROOT/'.venv/bin/python'),'-m','pip','freeze'],text=True).splitlines())
    json_write(OUT/'environment.json',env)
    jobs=schedule(); json_write(OUT/'planned_experiments.json',jobs)
    records=[]
    for job in jobs:
        records.append(execute(job,epochs))
        pd.DataFrame(records).to_csv(OUT/'development_summary.csv',index=False)
    # Select from primary causal joint GRUs only, averaging validation scores across seeds.
    frozen_path=OUT/'frozen_selection.json'
    if frozen_path.exists(): selected=json.loads(frozen_path.read_text())
    else:
        selected={}
        for subset in 'AB':
            groups={}
            for r in records:
                if r['subset']!=subset or r['kind']!='gru' or r['lag']!=1 or r['targets']!=DEFAULT['targets'] or r['shuffle_history']: continue
                config={k:r[k] for k in DEFAULT if k!='seed'}
                key=json.dumps(config,sort_keys=True); groups.setdefault(key,[]).append(r['best_val_mse'])
            key=min(groups,key=lambda k:np.mean(groups[k])); selected[subset]=json.loads(key)
        json_write(frozen_path,dict(selected,selection_rule='Mean episode-4 standardized MSE across three seeds; no test scores used'))
        selected=json.loads(frozen_path.read_text())
    # Cross-validation of fixed selected configurations: sensitivity check, not further tuning.
    for subset in 'AB':
        for held in (1,2,3):
            job=dict(id=f'cv_{subset}_held{held}',family='cross_validation',config=dict(selected[subset],
                train_episodes=[i for i in (1,2,3,4) if i!=held],val_episodes=[held],seed=0))
            c=dict(DEFAULT,**job['config']); run=OUT/'runs'/job['id']
            r=train(c,run)
            evaluate(run,episodes=[held],output=run/'validation',plots=False)
            r=dict(r); r['epochs_completed']=r.pop('epochs')
            records.append(dict(id=job['id'],family=job['family'],**c,**r))
            print(job['id'],r['best_val_mse'],flush=True)
    # Final frozen configurations; five independent initializations for clean and augmented training.
    finals=[]
    for subset in 'AB':
        for augmented in (False,True):
            for seed in range(5):
                job=dict(id=f'final_{subset}_{"augmented" if augmented else "clean"}_s{seed}',family='final',
                    config=dict(selected[subset],seed=seed,augmentation=augmented))
                record=execute(job,epochs); records.append(record); finals.append(record)
    pd.DataFrame(records).to_csv(OUT/'development_summary.csv',index=False)
    # Test gate: every selection and robustness condition is fixed before entering this section.
    conditions=[('clean',1),('acc_noise',1),('gyro_noise',1),('noise',1),('noise',3),('bias',1),
        ('drift',1),('dropout',1),('delay',1),('rate50',1),('rate25',1),('torque_noise',1)]
    json_write(OUT/'test_protocol.json',dict(episodes=[5],start_time=2.05,conditions=conditions,
        corruption_seed=910,selected=selected,training_seed_count=5,
        note='Synthetic robustness only. Rate experiments hold sensor values at 100 Hz inference; they are not retraining at a lower timestep.'))
    rows=[]
    # Evaluate all development alternatives once after freezing; no test-based retraining.
    for r in records:
        if r['family']=='cross_validation': continue
        run=OUT/'runs'/r['id']
        isfinal=r['family']=='final'
        for condition,scale in (conditions if isfinal else [('clean',1)]):
            path=run/'test'/f'{condition}_{scale}'
            if (path/'metrics.json').exists(): result=json.loads((path/'metrics.json').read_text())
            else: result=evaluate(run,episodes=[5],corruption=condition,scale=scale,output=path,plots=isfinal and condition=='clean')
            for metric in result:
                rows.append(dict(run=r['id'],family=r['family'],kind=r['kind'],subset=r['subset'],seed=r['seed'],
                    augmentation=r['augmentation'],window=r['window'],condition=condition,scale=scale,**metric))
        if isfinal:
            result=evaluate(run,episodes=[5],output=run/'test/shuffled_history',shuffle_history=True,plots=False)
            for metric in result: rows.append(dict(run=r['id'],family=r['family'],kind=r['kind'],subset=r['subset'],
                seed=r['seed'],augmentation=r['augmentation'],window=r['window'],condition='shuffled_history',scale=1,**metric))
        pd.DataFrame(rows).to_csv(OUT/'experiment_summary.csv',index=False)
        print('Evaluated',r['id'],flush=True)
    # Direct gyro baseline shares the same time interval and corruption realizations.
    from preprocess import prepare
    from evaluate_gru import metrics
    for condition,scale in conditions:
        df=prepare(read_data(),corruption=condition,scale=scale)
        frame=df[(df.episode_id==5)&(df.timestamp>=2.05)].copy(); frame['pred_true_omega']=frame.gyro_z
        for m in metrics(frame,['true_omega']): rows.append(dict(run='direct_gyro',family='baseline',kind='direct_gyro',subset='F',seed=0,
            augmentation=False,window=1,condition=condition,scale=scale,**m))
    table=pd.DataFrame(rows); table.to_csv(OUT/'experiment_summary.csv',index=False)
    group=['family','kind','subset','augmentation','window','condition','scale','output','segment']
    summary=table.groupby(group,dropna=False).agg(rmse_mean=('rmse','mean'),rmse_std=('rmse','std'),
        mae_mean=('mae','mean'),runs=('rmse','count')).reset_index()
    summary.to_csv(OUT/'aggregate_metrics.csv',index=False)
    final=summary[(summary.family=='final')&(summary.segment=='all')&(summary.condition=='clean')]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,target in zip(axes,['true_theta','true_omega']):
        g=final[final.output==target]; labels=[f"{r.subset} {'aug' if r.augmentation else 'clean'}" for r in g.itertuples()]
        ax.bar(labels,g.rmse_mean,yerr=g.rmse_std.fillna(0),capsize=4); ax.set(title=target,ylabel='RMSE (rad)' if target=='true_theta' else 'RMSE (rad/s)')
    fig.tight_layout(); fig.savefig(OUT/'model_comparison.png',dpi=150); plt.close(fig)
    print('Completed experiment programme:',len(records),'trained runs;',len(table),'metric rows.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=35); a=p.parse_args(); main(a.epochs)
