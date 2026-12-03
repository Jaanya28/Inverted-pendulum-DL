"""Add predeclared sensor-residual switching and clean-calibrated EKF references.

The rule has no learned parameters or access to true states. Its margin (.05)
and minimum holding time (10 steps) are fixed before evaluation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ekf_model import PendulumPhysics,estimate_episode
from models.selector.experiment import read_episodes,corrupt,calibrate_ekf,metric
from models.selector.model import choose,CANDIDATES


def evaluate(root):
    episodes,_=read_episodes();physics=PendulumPhysics()
    metrics=pd.read_csv(root/'selector_metrics.csv')
    metrics=metrics[~metrics.method.isin(['ResidualRule','EKF_clean_reference'])]
    rows=[]
    for subset in ['A','B']:
        clean_config=calibrate_ekf(episodes,[1,2],subset,'clean')
        noise_config=json.loads((root/'experts'/f'{subset}_ekf.json').read_text())
        for regime in ['clean','mixed']:
            directory=root/'selectors'/f'{subset}_{regime}'
            import torch
            info=torch.load(directory/'selector.pt',weights_only=True)
            scales=np.array(info['target_scales'])
            for split,ep in [('validation',4),('test',5)]:
                for file in directory.glob(f'{split}_*.csv'):
                    parts=file.stem.split('_')
                    if len(parts)!=3:continue
                    condition=parts[1];seed=int(parts[2]);data=pd.read_csv(file)
                    frame=corrupt(episodes[ep],condition,seed+ep)
                    relevant=frame.iloc[55:]
                    np.testing.assert_allclose(data.timestamp,relevant.timestamp)
                    cols=['acc_x','acc_y']+(['gyro_z'] if subset=='A' else [])
                    sensors=relevant[cols].to_numpy();torque=relevant.torque.to_numpy()
                    predictions=np.stack([data[[name+'_theta',name+'_omega']].to_numpy() for name in CANDIDATES],axis=1)
                    scores=np.zeros((len(data),5))
                    for i in range(len(data)):
                        for j in range(5):
                            residual=sensors[i]-physics.measurement(predictions[i,j],torque[i],subset=='A')
                            scores[i,j]=np.mean(residual**2/np.array(noise_config['r_diag']))
                    selected=choose(scores,.05,10)
                    rule=predictions[np.arange(len(data)),selected]
                    clean=estimate_episode(frame,clean_config)[55:]
                    truth=relevant[['true_theta','true_omega']].to_numpy()
                    for name,pred,switches in [('ResidualRule',rule,int(np.sum(selected[1:]!=selected[:-1]))),('EKF_clean_reference',clean,0)]:
                        rows.append(dict(subset=subset,selector_training=regime,split=split,condition=condition,seed=seed,
                                         method=name,samples=len(data),switches=switches,**metric(truth,pred,scales)))
                    destination=directory/'baselines';destination.mkdir(exist_ok=True)
                    pd.DataFrame(dict(timestamp=data.timestamp,rule_selected=[CANDIDATES[i] for i in selected],
                                      rule_theta=rule[:,0],rule_omega=rule[:,1],clean_ekf_theta=clean[:,0],clean_ekf_omega=clean[:,1])).to_csv(destination/file.name,index=False)
    metrics=pd.concat([metrics,pd.DataFrame(rows)],ignore_index=True)
    metrics.to_csv(root/'selector_metrics.csv',index=False)
    summary=metrics.query("split == 'test'").groupby(['subset','selector_training','condition','method'])[['theta_rmse','omega_rmse','joint_mse','switches']].mean()
    summary.to_csv(root/'selector_summary.csv')
    (root/'baseline_protocol.json').write_text(json.dumps(dict(rule='Normalized sensor residuals',margin=.05,hold=10,calibration_episodes=[1,2],ground_truth_inputs=False),indent=2)+'\n')
    completion=json.loads((root/'completion.json').read_text())
    completion['selector_rows']=len(metrics)
    (root/'completion.json').write_text(json.dumps(completion,indent=2)+'\n')
    print(f'Added {len(rows)} sensor-rule and clean-EKF reference rows.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=Path('results/selector_study'))
    evaluate(parser.parse_args().output_dir)
