"""Load a selector bundle and estimate a state online without ground truth."""
from collections import deque
from pathlib import Path
import json
import numpy as np
import torch
from ekf_model import PendulumEKF
from models.selector.experiment import Expert, WINDOW, HISTORY, sensor_columns
from models.selector.model import CANDIDATES, TemporalSelector, features


class SelectedEstimator:
    """One independent instance per episode; call reset() before each new run.

    step receives current IMU values and torque applied during the preceding
    interval, not a future command. Returns None during its 55-sample warm-up.
    In subset B, gyro_z is neither required nor read.
    """
    def __init__(self, study_dir, subset='A', training='mixed'):
        if subset not in ('A','B') or training not in ('clean','mixed'):
            raise ValueError('Unknown selector configuration')
        root=Path(study_dir)
        directory=root/'selectors'/f'{subset}_{training}'
        self.selector_data=torch.load(directory/'selector.pt',map_location='cpu',weights_only=True)
        if self.selector_data.get('candidate_order',CANDIDATES)!=CANDIDATES:
            raise ValueError('Checkpoint candidate order mismatch')
        self.selector=TemporalSelector(**self.selector_data['config']).eval()
        self.selector.load_state_dict(self.selector_data['state'])
        self.policy=json.loads((directory/'policy.json').read_text())
        self.ekf_config=json.loads((root/'experts'/f'{subset}_ekf.json').read_text())
        self.experts=[]
        for name in CANDIDATES[:-1]:
            saved=torch.load(root/'experts'/f'{subset}_{name}'/'model.pt',map_location='cpu',weights_only=True)
            model=Expert(**saved['config']).eval();model.load_state_dict(saved['state'])
            self.experts.append((model,saved['normalization']))
        self.columns=sensor_columns(subset)
        self.subset=subset
        self.reset()

    def reset(self):
        self.sensors=deque(maxlen=WINDOW)
        self.history=deque(maxlen=HISTORY)
        self.ekf=PendulumEKF(self.ekf_config['q_diag'],self.ekf_config['r_diag'],gyro=self.subset=='A')
        self.selected=None;self.index=0;self.last_switch=0

    @torch.inference_mode()
    def step(self, imu, previous_torque):
        values=np.array([previous_torque if c=='torque' else imu[c] for c in self.columns],dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('This Gaussian-noise study requires finite measurements; dropout handling is not implemented')
        ekf_state=self.ekf.step(previous_torque,values[:-1])
        self.sensors.append(values)
        if len(self.sensors)<WINDOW:return None
        physical=np.asarray(self.sensors)
        predictions=[]
        for model,norm in self.experts:
            x=(physical-norm['x_mean'])/norm['x_std']
            pred=model(torch.tensor(x[None],dtype=torch.float32)).numpy()[0]
            predictions.append(pred*np.array(norm['y_std'])+norm['y_mean'])
        predictions=np.array(predictions+[ekf_state])
        self.history.append(features(values[None],predictions[None])[0])
        if len(self.history)<HISTORY:return None
        x=(np.asarray(self.history)-self.selector_data['input_mean'])/self.selector_data['input_std']
        scores=self.selector(torch.tensor(x[None],dtype=torch.float32)).numpy()[0]
        best=int(scores.argmin())
        if self.selected is None:self.selected=best
        elif (self.index-self.last_switch>=self.policy['hold'] and
              scores[best]<scores[self.selected]*(1-self.policy['margin']) and best!=self.selected):
            self.selected=best;self.last_switch=self.index
        self.index+=1
        return dict(theta=float(predictions[self.selected,0]),omega=float(predictions[self.selected,1]),
                    selected=CANDIDATES[self.selected],log_error_scores=scores.tolist())
