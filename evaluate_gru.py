"""Physical-unit metrics, aligned causal predictions, and reusable saved-model inference."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from train_gru import predict, json_write, plt
from gru_model import make_model
from preprocess import DATA, read_data, prepare, windows

def load_run(run):
    ck=torch.load(Path(run)/'gru_model.pth',map_location='cpu',weights_only=True)
    c,s=ck['config'],ck['scaler']
    torch.set_num_threads(c['threads'])
    if c['kind'] in ('mean','ridge'): model=None
    else:
        model=make_model(c,len(s['features']),len(s['targets']))
        model.load_state_dict(ck['state_dict']); model.eval()
    return ck,model

def infer(ck,model,x):
    if model is None:
        st=ck['state_dict']; return x[:,-1]@st['coef'].numpy().T+st['intercept'].numpy()
    return predict(model,x)

def metrics(frame,targets):
    rows=[]
    for ep in sorted(frame.episode_id.unique()):
        for segment,select in [('all',frame.timestamp>=2.05),('transient',frame.timestamp.between(2.05,5, inclusive='left')),('later',frame.timestamp>=5)]:
            g=frame[(frame.episode_id==ep)&select]
            if len(g)==0: continue
            for target in targets:
                e=g['pred_'+target].to_numpy()-g[target].to_numpy()
                rows.append(dict(episode_id=int(ep),segment=segment,output=target,n=len(e),
                    rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(np.abs(e))),bias=float(e.mean()),
                    p95_abs_error=float(np.quantile(np.abs(e),.95))))
    return rows

def evaluate(run,episodes=(4,),corruption='clean',scale=1.,seed=910,output=None,data_path=DATA,plots=True,shuffle_history=False):
    ck,model=load_run(run); c,s=ck['config'],ck['scaler']
    df=prepare(read_data(data_path),lag=c['lag'],corruption=corruption,scale=scale,seed=seed)
    x,y,meta=windows(df,episodes,s,c['window'],shuffle_history=shuffle_history,seed=seed)
    keep=meta.timestamp.to_numpy()>=2.05; x,y,meta=x[keep],y[keep],meta.loc[keep].reset_index(drop=True)
    # Warm up, then measure repeat single-window CPU inference (not batched throughput).
    infer(ck,model,x[:1]); t=time.perf_counter()
    for _ in range(10): infer(ck,model,x[:1])
    latency=(time.perf_counter()-t)*1000/10
    pred=infer(ck,model,x)*s['y_std']+s['y_mean']
    frame=meta.merge(df[['episode_id','timestamp']+s['targets']],on=['episode_id','timestamp'],validate='one_to_one',sort=False)
    for i,target in enumerate(s['targets']):
        frame['pred_'+target]=pred[:,i]; frame['error_'+target]=pred[:,i]-frame[target]
    rows=metrics(frame,s['targets'])
    for r in rows: r['latency_ms']=latency
    out=Path(output) if output else Path(run)/('evaluation_'+corruption)
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'gru_results.csv',index=False); json_write(out/'metrics.json',rows)
    if plots:
        for target,label in [('true_theta','Angle (rad)'),('true_omega','Angular velocity (rad/s)')]:
            if target not in frame: continue
            fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
            for ep,g in frame.groupby('episode_id'):
                axes[0].plot(g.timestamp,g[target],label=f'Truth, episode {ep}',linewidth=1)
                axes[0].plot(g.timestamp,g['pred_'+target],label=f'Prediction, episode {ep}',linewidth=1,alpha=.8)
                axes[1].plot(g.timestamp,g['error_'+target],linewidth=.8)
            axes[0].set_ylabel(label); axes[0].legend(); axes[1].set(xlabel='Time (s)',ylabel='Prediction error')
            fig.suptitle(f"{c['kind'].upper()} {c['subset']} — {corruption}"); fig.tight_layout()
            fig.savefig(out/('angle_prediction.png' if target=='true_theta' else 'velocity_prediction.png'),dpi=130); plt.close(fig)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); p.add_argument('--episodes',type=int,nargs='+',default=[4]); p.add_argument('--output',type=Path)
    a=p.parse_args(); print(evaluate(a.run,a.episodes,output=a.output))
