"""Matched A/B estimator experiments and leakage-separated shallow selector study.

Run: python -m models.selector.experiment --output-dir results/selector_study
Existing runs are resumed only when their fixed protocol matches.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from ekf_model import PendulumPhysics, estimate_episode
from models.selector.model import CANDIDATES, TemporalSelector, choose, error_targets, features

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ["true_theta", "true_omega"]
WINDOW = 50
HISTORY = 7


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sensor_columns(subset):
    return ["acc_x", "acc_y"] + (["gyro_z"] if subset == "A" else []) + ["torque"]


def read_episodes():
    path = ROOT / "dataset/raw/pendulum_dataset_5episodes_gt.csv"
    raw = pd.read_csv(path)
    if raw.duplicated(["episode_id", "timestamp"]).any():
        raise ValueError("Duplicate source timestamps")
    episodes = {}
    for ep, frame in raw.groupby("episode_id"):
        frame = frame.reset_index(drop=True).copy()
        if not np.allclose(np.diff(frame.timestamp), .01, atol=1e-7):
            raise ValueError("Expected 100 Hz episode")
        frame["torque"] = frame.torque.shift().fillna(0.)
        frame["sensor_valid"] = 1.
        episodes[int(ep)] = frame
    return episodes, hashlib.sha256(path.read_bytes()).hexdigest()


def corrupt(frame, condition, seed):
    frame = frame.copy()
    rng = np.random.default_rng(seed)
    if condition == "noise":
        frame[["acc_x", "acc_y"]] += rng.normal(0, .15, (len(frame), 2))
        frame["gyro_z"] += rng.normal(0, .03, len(frame))
    elif condition != "clean":
        raise ValueError(condition)
    return frame


def window_array(values, length=WINDOW):
    values = np.asarray(values)
    return np.lib.stride_tricks.sliding_window_view(values, length, axis=0).transpose(0, 2, 1).copy()


class Expert(nn.Module):
    def __init__(self, kind, inputs, hidden=64):
        super().__init__()
        self.config = dict(kind=kind, inputs=inputs, hidden=hidden)
        self.kind = kind
        if kind == "MLP":
            self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU())
        else:
            self.encoder = getattr(nn, kind)(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        z = self.encoder(x[:, -1]) if self.kind == "MLP" else self.encoder(x)[0][:, -1]
        return self.head(z)


@torch.inference_mode()
def batched(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in torch.as_tensor(x, dtype=torch.float32).split(512)]).numpy()


def stats(episodes, train_ids, subset):
    train = pd.concat([episodes[i] for i in train_ids])
    cols = sensor_columns(subset)
    xm = train[cols].mean().to_numpy()
    xs = np.maximum(train[cols].std(ddof=0).to_numpy(), 1e-8)
    ym = train[TARGETS].mean().to_numpy()
    ys = np.maximum(train[TARGETS].std(ddof=0).to_numpy(), 1e-8)
    return dict(columns=cols, x_mean=xm.tolist(), x_std=xs.tolist(), y_mean=ym.tolist(), y_std=ys.tolist())


def arrays(episodes, ids, norm, condition, seed):
    x, y = [], []
    for ep in ids:
        frame = corrupt(episodes[ep], condition, seed + ep)
        values = (frame[norm["columns"]].to_numpy() - norm["x_mean"]) / norm["x_std"]
        x.append(window_array(values).astype("float32"))
        y.append(((frame[TARGETS].to_numpy()[WINDOW-1:] - norm["y_mean"]) / norm["y_std"]).astype("float32"))
    return np.concatenate(x), np.concatenate(y)


def train_expert(episodes, kind, subset, regime, train_ids, val_ids, directory, epochs, seed):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "model.pt"
    if checkpoint.exists():
        data = torch.load(checkpoint, weights_only=True)
        model = Expert(**data["config"])
        model.load_state_dict(data["state"])
        return model, data["normalization"]
    torch.manual_seed(seed)
    norm = stats(episodes, train_ids, subset)
    model = Expert(kind, len(norm["columns"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    validation = arrays(episodes, val_ids, norm, "clean", 0) if val_ids else None
    history, best, stale, best_state, best_epoch = [], float("inf"), 0, None, 0
    for epoch in range(epochs):
        x, y = arrays(episodes, train_ids, norm, "noise" if regime == "augmented" else "clean", seed*10000 + epoch*10)
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256, shuffle=True, generator=generator)
        total = 0.
        model.train()
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (model(inputs) - targets).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(inputs)
        val = float(np.mean((batched(model, validation[0])-validation[1])**2)) if validation else None
        history.append(dict(epoch=epoch+1, training_loss=total/len(x), validation_loss=val))
        if (epoch+1)%10==0:
            print(f"{directory.name}: epoch {epoch+1}/{epochs}",flush=True)
        # Selector experts use a predeclared fixed budget: no episode-3/4 selection.
        if val is None or val < best - 1e-6:
            best = val if val is not None else 0.
            best_epoch = epoch+1
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if validation and stale >= 15:
            break
    model.load_state_dict(best_state)
    torch.save(dict(config=model.config, state=best_state, normalization=norm,
                    train_episodes=train_ids, validation_episodes=val_ids, best_epoch=best_epoch,
                    regime=regime, subset=subset, seed=seed), checkpoint)
    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    plot_history(history, directory / "training_loss.png")
    print(f"Trained {directory.name}: {kind}/{subset}/{regime}, epoch {best_epoch}", flush=True)
    return model, norm


def plot_history(history, path):
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(frame.epoch, frame.training_loss, label="Training")
    if frame.validation_loss.notna().any():
        ax.plot(frame.epoch, frame.validation_loss, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Loss", yscale="log")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def predict_expert(model, norm, frame):
    x = (frame[norm["columns"]].to_numpy() - norm["x_mean"]) / norm["x_std"]
    return batched(model, window_array(x)) * norm["y_std"] + norm["y_mean"]


def calibrate_ekf(episodes, ids, subset, regime):
    physics = PendulumPhysics()
    transition, residual = [], []
    gyro = subset == "A"
    cols = ["acc_x", "acc_y"] + (["gyro_z"] if gyro else [])
    for ep in ids:
        frame = episodes[ep]
        truth = frame[TARGETS].to_numpy()
        u = frame.torque.to_numpy()
        transition.extend(truth[i]-physics.transition(truth[i-1], u[i]) for i in range(1,len(frame)))
        residual.extend(frame[cols].to_numpy()[i]-physics.measurement(truth[i],u[i],gyro) for i in range(1,len(frame)))
    q = np.maximum(np.mean(np.square(transition),axis=0), [1e-12,1e-10])
    r = np.maximum(np.mean(np.square(residual),axis=0), [1e-8,1e-8]+([1e-10] if gyro else []))
    if regime == "augmented":
        r += np.array([.15**2,.15**2]+([.03**2] if gyro else []))
    return dict(subset=subset,q_diag=q.tolist(),r_diag=r.tolist(),calibration_episodes=ids, regime=regime)


def metric(truth, pred, scale):
    error = pred-truth
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite output")
    return dict(theta_rmse=float(np.sqrt(np.mean(error[:,0]**2))), omega_rmse=float(np.sqrt(np.mean(error[:,1]**2))),
                theta_mae=float(np.mean(abs(error[:,0]))),omega_mae=float(np.mean(abs(error[:,1]))),
                joint_mse=float(np.mean((error/scale)**2)))


def make_case(episodes, ep, subset, condition, seed, experts, ekf):
    frame = corrupt(episodes[ep], condition, seed+ep)
    predictions = [predict_expert(*experts[kind], frame) for kind in CANDIDATES[:-1]]
    predictions.append(estimate_episode(frame, ekf)[WINDOW-1:])
    predictions = np.stack(predictions,axis=1)
    sensors = frame[sensor_columns(subset)].to_numpy()[WINDOW-1:]
    return dict(features=features(sensors,predictions), predictions=predictions,
                truth=frame[TARGETS].to_numpy()[WINDOW-1:], timestamp=frame.timestamp.to_numpy()[WINDOW-1:],
                episode=ep, condition=condition, seed=seed)


def train_selector(cases, validation, directory, scales, epochs, seed):
    directory.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    flat = np.concatenate([c["features"] for c in cases])
    mean, std = flat.mean(0), np.maximum(flat.std(0),1e-8)
    def pack(items):
        return (np.concatenate([window_array((c["features"]-mean)/std,HISTORY) for c in items]).astype("float32"),
                np.concatenate([error_targets(c["predictions"],c["truth"],scales)[HISTORY-1:] for c in items]).astype("float32"))
    x,y = pack(cases); vx,vy = pack(validation)
    model = TemporalSelector(x.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    loader = DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=256,shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history=[]; best=float("inf"); stale=0; best_state=None
    for epoch in range(epochs):
        model.train(); total=0.
        for inputs,target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=(model(inputs)-target).square().mean()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step(); total+=loss.item()*len(inputs)
        val=float(np.mean((batched(model,vx)-vy)**2))
        history.append(dict(epoch=epoch+1,training_loss=total/len(x),validation_loss=val))
        if val < best-1e-7:
            best=val; best_epoch=epoch+1; stale=0
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=15: break
    model.load_state_dict(best_state)
    torch.save(dict(config=model.config,state=best_state,input_mean=mean.tolist(),input_std=std.tolist(),
                    target_scales=scales.tolist(),candidate_order=CANDIDATES,history=HISTORY,
                    train_episodes=[3],validation_episodes=[4],best_epoch=best_epoch),directory/"selector.pt")
    pd.DataFrame(history).to_csv(directory/"history.csv",index=False)
    plot_history(history,directory/"training_loss.png")
    return model,mean,std


def score_case(case, model, mean, std):
    scores=batched(model,window_array((case["features"]-mean)/std,HISTORY))
    return scores,case["predictions"][HISTORY-1:],case["truth"][HISTORY-1:]


def selector_study(episodes, subset, out, epochs, seed, trials):
    # A single noise-trained candidate set is shared by clean-only and mixed selectors.
    experts={}
    for kind in CANDIDATES[:-1]:
        experts[kind]=train_expert(episodes,kind,subset,"augmented",[1,2],[],out/f"experts/{subset}_{kind}",epochs,seed)
    ekf=calibrate_ekf(episodes,[1,2],subset,"augmented")
    save_json(out/f"experts/{subset}_ekf.json",ekf)
    scales=np.array(experts["RNN"][1]["y_std"])
    splits={}
    for split,ep,base in [("train",3,10000),("validation",4,20000),("test",5,30000)]:
        splits[split]=[make_case(episodes,ep,subset,"clean",base,experts,ekf)]
        splits[split]+=[make_case(episodes,ep,subset,"noise",base+i,experts,ekf) for i in range(trials)]
    rows=[]
    for regime in ["clean","mixed"]:
        directory=out/f"selectors/{subset}_{regime}"
        train=[c for c in splits["train"] if regime=="mixed" or c["condition"]=="clean"]
        validation=[c for c in splits["validation"] if regime=="mixed" or c["condition"]=="clean"]
        model,mean,std=train_selector(train,validation,directory,scales,epochs,seed)
        val=[score_case(c,model,mean,std) for c in validation]
        fixed_errors=np.mean([np.mean(((p-y[:,None,:])/scales)**2,axis=(0,2)) for _,p,y in val],axis=0)
        fixed=int(fixed_errors.argmin())
        candidates=[]
        for margin in [0.,.05,.15]:
            for hold in [1,10,25]:
                errors=[]; switches=[]
                for scores,p,y in val:
                    idx=choose(scores,margin,hold)
                    errors.append(metric(y,p[np.arange(len(p)),idx],scales)["joint_mse"])
                    switches.append(float(np.mean(idx[1:]!=idx[:-1])))
                candidates.append(dict(margin=margin,hold=hold,validation_objective=float(np.mean(errors)+.001*np.mean(switches))))
        policy=min(candidates,key=lambda r:r["validation_objective"])
        save_json(directory/"policy.json",dict(**policy,best_fixed=CANDIDATES[fixed],search=candidates,
                    parameters=sum(p.numel() for p in model.parameters()),switch_penalty=.001))
        for split in ["validation","test"]:
            for case in splits[split]:
                scores,p,y=score_case(case,model,mean,std)
                idx=choose(scores,policy["margin"],policy["hold"])
                oracle=error_targets(p,y,scales).argmin(1)
                choices={name:np.full(len(y),i) for i,name in enumerate(CANDIDATES)}
                choices.update(TCN=idx,BestFixed=np.full(len(y),fixed),Oracle=oracle)
                for name,selection in choices.items():
                    pred=p[np.arange(len(p)),selection]
                    rows.append(dict(subset=subset,selector_training=regime,split=split,condition=case["condition"],
                                     seed=case["seed"],method=name,samples=len(y),switches=int(np.sum(selection[1:]!=selection[:-1])),
                                     **metric(y,pred,scales)))
                selected=p[np.arange(len(p)),idx]
                df=pd.DataFrame(dict(timestamp=case["timestamp"][HISTORY-1:],true_theta=y[:,0],true_omega=y[:,1],
                                     theta_est=selected[:,0],omega_est=selected[:,1],selected=[CANDIDATES[i] for i in idx]))
                for j,name in enumerate(CANDIDATES):
                    df[name+"_score"]=scores[:,j]
                    df[name+"_theta"]=p[:,j,0];df[name+"_omega"]=p[:,j,1]
                df.to_csv(directory/f"{split}_{case['condition']}_{case['seed']}.csv",index=False)
        print(f"Selector {subset}/{regime} complete",flush=True)
    return rows


def run(args):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/pendulum-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    episodes,source_hash=read_episodes()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    protocol=dict(schema=1,source_sha256=source_hash,epochs=args.epochs,seed=args.seed,trials=args.trials,
                  individual_split=dict(train=[1,2,3],validation=[4],test=[5]),
                  selector_split=dict(expert_train=[1,2],selector_train=[3],selector_validation=[4],test=[5]),
                  selector_expert_training="Fixed-budget Gaussian augmentation; no early stopping or tuning on episodes 3–5",
                  subsets=dict(A=sensor_columns("A"),B=sensor_columns("B")),window=WINDOW,selector_history=HISTORY,
                  noise=dict(acc_std=.15,gyro_std=.03),candidate_order=CANDIDATES,
                  limitations=["Previously examined episode 5; exploratory, not a fresh blinded test.",
                               "One training seed; noise repetitions do not provide independent physical trajectories.",
                               "Surrogate geometry and episode-1 provenance limitations persist.",
                               "Gaussian noise only; no claim about real hardware, bias, dropout or closed-loop stability."],
                  python=platform.python_version(),torch=torch.__version__)
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=protocol:
        raise ValueError("Output protocol differs; use a new directory")
    save_json(out/"protocol.json",protocol)
    rows=[]
    for subset in ["A","B"]:
        for regime in ["clean","augmented"]:
            for kind in CANDIDATES[:-1]:
                directory=out/f"individual/{subset}_{regime}_{kind}"
                model,norm=train_expert(episodes,kind,subset,regime,[1,2,3],[4],directory,args.epochs,args.seed)
                for condition in ["clean","noise"]:
                    for trial in range(args.trials if condition=="noise" else 1):
                        frame=corrupt(episodes[5],condition,30000+trial+5)
                        pred=predict_expert(model,norm,frame); truth=frame[TARGETS].to_numpy()[WINDOW-1:]
                        rows.append(dict(model=kind,subset=subset,training=regime,condition=condition,trial=trial,
                                         samples=len(truth),**metric(truth,pred,np.array(norm["y_std"]))))
                        pd.DataFrame(dict(timestamp=frame.timestamp.to_numpy()[WINDOW-1:],true_theta=truth[:,0],
                                          true_omega=truth[:,1],theta_est=pred[:,0],omega_est=pred[:,1])).to_csv(directory/f"test_{condition}_{trial}.csv",index=False)
                pd.DataFrame(rows).to_csv(out/"individual_metrics.csv",index=False)
    selection=[]
    for subset in ["A","B"]:
        selection+=selector_study(episodes,subset,out,args.epochs,args.seed,args.trials)
        pd.DataFrame(selection).to_csv(out/"selector_metrics.csv",index=False)
    summary=pd.DataFrame(selection).query("split == 'test'").groupby(["subset","selector_training","condition","method"])[["theta_rmse","omega_rmse","joint_mse","switches"]].mean()
    summary.to_csv(out/"selector_summary.csv")
    save_json(out/"completion.json",dict(status="complete",individual_rows=len(rows),selector_rows=len(selection)))
    print(summary.to_string(),flush=True)
    from models.selector.baselines import evaluate
    from models.selector.report import report
    from models.selector.verify import verify
    evaluate(out)
    report(out)
    verify(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"results/selector_study")
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--trials",type=int,default=3)
    args=parser.parse_args()
    if args.epochs<1 or args.trials<1:parser.error("epochs and trials must be positive")
    run(args)
