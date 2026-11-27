"""Train without touching test episode 5; checkpoints include preprocessing."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time
os.environ.setdefault('MPLCONFIGDIR', '/tmp/pendulum-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge
from preprocess import DATA, FEATURES, TARGETS, read_data, prepare, fit_scaler, windows
from gru_model import make_model

DEFAULT = dict(kind='gru', subset='A', window=50, hidden=32, layers=1, dropout=0.,
    lr=.001, batch=128, weight_decay=.0001, loss='mse', epochs=35, patience=7,
    seed=0, lag=1, train_episodes=[1,2,3], val_episodes=[4], train_stride=5,
    augmentation=False, shuffle_history=False, targets=TARGETS, threads=2)

def json_write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def predict(model,x,batch=512):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i+batch])).numpy() for i in range(0,len(x),batch)])

def train(config, output, data_path=DATA):
    c = dict(DEFAULT,**config)
    if set(c['train_episodes']) & set(c['val_episodes']): raise ValueError('Overlapping splits')
    if 5 in c['train_episodes']+c['val_episodes']: raise ValueError('Episode 5 is sealed for test')
    out = Path(output); out.mkdir(parents=True,exist_ok=True)
    checkpoint = out/'gru_model.pth'
    if checkpoint.exists():
        previous = json.loads((out/'config.json').read_text())
        if previous != c: raise ValueError(f'Existing run configuration differs: {out}')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['dataset_sha256'] != hashlib.sha256(Path(data_path).read_bytes()).hexdigest():
            raise ValueError('Dataset changed since this checkpoint was trained')
        return json.loads((out/'fit_summary.json').read_text())
    torch.set_num_threads(c['threads'])
    random.seed(c['seed']); np.random.seed(c['seed']); torch.manual_seed(c['seed'])
    torch.use_deterministic_algorithms(True)
    df = read_data(data_path)
    features = FEATURES[c['subset']]+['sensor_valid']
    clean = prepare(df,lag=c['lag'])
    scaler = fit_scaler(clean,features,c['targets'],c['train_episodes'])
    training = prepare(df,lag=c['lag'],corruption='augmentation',seed=c['seed']+10000) if c['augmentation'] else clean
    x,y,_ = windows(training,c['train_episodes'],scaler,c['window'],c['train_stride'],c['shuffle_history'],c['seed'])
    vx,vy,meta = windows(clean,c['val_episodes'],scaler,c['window'])
    # Fixed metric interval across all candidate history lengths.
    keep = meta.timestamp.to_numpy() >= 2.05
    vx,vy = vx[keep],vy[keep]
    start = time.perf_counter()
    history=[]; best_epoch=0
    if c['kind'] in ('mean','ridge'):
        if c['kind']=='mean':
            coef=np.zeros((len(c['targets']),len(features))); intercept=y.mean(0)
        else:
            reg=Ridge(alpha=1.).fit(x[:,-1],y)
            coef=reg.coef_; intercept=reg.intercept_
        prediction=vx[:,-1]@coef.T+intercept
        best=float(np.mean((prediction-vy)**2))
        state={'coef':torch.tensor(coef),'intercept':torch.tensor(intercept)}
        count=int(coef.size+intercept.size)
        history=[dict(epoch=0,train_loss=float(np.mean((x[:,-1]@coef.T+intercept-y)**2)),val_loss=best)]
    else:
        model=make_model(c,len(features),len(c['targets']))
        count=sum(p.numel() for p in model.parameters())
        optimizer=torch.optim.Adam(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        criterion=torch.nn.MSELoss() if c['loss']=='mse' else torch.nn.HuberLoss()
        tx,ty=torch.from_numpy(x),torch.from_numpy(y)
        best=float('inf'); stale=0
        for epoch in range(1,c['epochs']+1):
            model.train(); total=0.
            perm=torch.randperm(len(tx))
            for idx in perm.split(c['batch']):
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(model(tx[idx]),ty[idx]); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step(); total+=float(loss.detach())*len(idx)
            # Select every model using the same standardized MSE even for Huber training.
            val=float(np.mean((predict(model,vx)-vy)**2))
            history.append(dict(epoch=epoch,train_loss=total/len(tx),val_loss=val))
            if val < best-1e-7:
                best=val; state=copy.deepcopy(model.state_dict()); stale=0; best_epoch=epoch
            else: stale+=1
            if stale>=c['patience']: break
    summary=dict(best_val_mse=best,best_epoch=best_epoch,epochs=len(history),parameters=count,
        training_seconds=time.perf_counter()-start,train_windows=len(x),val_windows=len(vx))
    json_write(out/'config.json',c); json_write(out/'preprocessing.json',scaler)
    json_write(out/'fit_summary.json',summary)
    import pandas as pd
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Training objective')
    ax.plot([r['epoch'] for r in history],[r['val_loss'] for r in history],label='Validation standardized MSE')
    ax.set(xlabel='Epoch',ylabel='Loss'); ax.legend(); fig.tight_layout(); fig.savefig(out/'training_loss.png',dpi=130); plt.close(fig)
    torch.save(dict(config=c,scaler=scaler,state_dict=state,dataset_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest()),checkpoint)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',type=Path); p.add_argument('--output',type=Path,default=Path('results/gru/manual'))
    p.add_argument('--subset',choices=FEATURES,default='A'); p.add_argument('--epochs',type=int,default=35)
    a=p.parse_args(); c=json.loads(a.config.read_text()) if a.config else dict(subset=a.subset,epochs=a.epochs)
    print(train(c,a.output))
