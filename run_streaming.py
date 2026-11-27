"""Additional fixed-architecture streaming GRU experiment with truncated BPTT.

Unlike fixed windows, hidden state persists within each episode. Training uses
100-step chunks and detaches hidden state between chunks. No test selection.
"""
from pathlib import Path
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from preprocess import read_data, prepare, fit_scaler, FEATURES, TARGETS
from gru_model import GRUEstimator
from train_gru import json_write, plt
from evaluate_gru import metrics

OUT=Path(__file__).resolve().parent/'results/gru/streaming'

def arrays(df,ep,s):
    g=df[df.episode_id==ep]
    x=torch.tensor(((g[s['features']].to_numpy()-s['x_mean'])/s['x_std']).astype('float32'))[None]
    y=torch.tensor(((g[TARGETS].to_numpy()-s['y_mean'])/s['y_std']).astype('float32'))[None]
    return x,y,g

def stream(model,x):
    model.eval()
    with torch.no_grad():
        z,_=model.rnn(x)
        return model.head(z).squeeze(0).numpy()

def run(subset,seed,epochs=35):
    out=OUT/f'{subset}_s{seed}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists(): return json.loads((out/'metrics.json').read_text())
    torch.set_num_threads(2); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    df=prepare(read_data()); s=fit_scaler(df,FEATURES[subset]+['sensor_valid'],TARGETS,[1,2,3])
    model=GRUEstimator(len(s['features'])); opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    vx,vy,vg=arrays(df,4,s); keep=vg.timestamp.to_numpy()>=2.05
    best=float('inf'); history=[]; stale=0; start=time.perf_counter()
    for epoch in range(1,epochs+1):
        total=0.; n=0
        for ep in np.random.default_rng(seed+epoch).permutation([1,2,3]):
            x,y,_=arrays(df,ep,s); h=None
            for offset in range(0,x.shape[1],100):
                model.train(); opt.zero_grad(set_to_none=True)
                chunk=x[:,offset:offset+100]; target=y[:,offset:offset+100]
                z,h=model.rnn(chunk,h); pred=model.head(z)
                loss=((pred-target)**2).mean(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); h=h.detach()
                total+=loss.item()*chunk.shape[1]; n+=chunk.shape[1]
        val=float(np.mean((stream(model,vx)[keep]-vy.numpy()[0,keep])**2))
        history.append(dict(epoch=epoch,train_loss=total/n,val_loss=val))
        if val<best-1e-7: best=val; beststate=copy.deepcopy(model.state_dict()); stale=0; bestepoch=epoch
        else: stale+=1
        if stale>=7: break
    model.load_state_dict(beststate)
    json_write(out/'config.json',dict(subset=subset,seed=seed,hidden=32,layers=1,chunk=100,epochs=epochs,
        best_epoch=bestepoch,best_val_mse=best,training_seconds=time.perf_counter()-start,train=[1,2,3],validation=[4],test=[5]))
    json_write(out/'preprocessing.json',s)
    torch.save(dict(state_dict=beststate,scaler=s,subset=subset,seed=seed,streaming=True),out/'gru_model.pth')
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    fig,ax=plt.subplots(); ax.plot([h['train_loss'] for h in history],label='Train'); ax.plot([h['val_loss'] for h in history],label='Validation')
    ax.set(xlabel='Epoch index',ylabel='Standardized MSE'); ax.legend(); fig.tight_layout(); fig.savefig(out/'training_loss.png'); plt.close(fig)
    x,y,g=arrays(df,5,s); pred=stream(model,x)*s['y_std']+s['y_mean']; frame=g[['episode_id','timestamp']+TARGETS].copy()
    for i,target in enumerate(TARGETS): frame['pred_'+target]=pred[:,i]
    frame=frame[frame.timestamp>=2.05]; frame.to_csv(out/'gru_results.csv',index=False)
    result=metrics(frame,TARGETS)
    for r in result: r.update(subset=subset,seed=seed)
    json_write(out/'metrics.json',result); print('Streaming',subset,seed,'val',best,flush=True)
    return result

if __name__=='__main__':
    rows=[]
    for subset in 'AB':
        for seed in range(3): rows.extend(run(subset,seed))
    pd.DataFrame(rows).to_csv(OUT/'streaming_metrics.csv',index=False)
