"""Independent checks of saved metrics, safe checkpoint loading and online parity."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models.selector.experiment import read_episodes,metric
from models.selector.inference import SelectedEstimator


def verify(root):
    torch.set_num_threads(2)
    timings={}
    episodes,source_hash=read_episodes()
    protocol=json.loads((root/'protocol.json').read_text())
    assert source_hash==protocol['source_sha256']
    rows=pd.read_csv(root/'individual_metrics.csv')
    assert len(rows)==16*(protocol['trials']+1)
    for row in rows.itertuples():
        directory=root/'individual'/f'{row.subset}_{row.training}_{row.model}'
        checkpoint=torch.load(directory/'model.pt',weights_only=True)
        assert checkpoint['train_episodes']==[1,2,3]
        assert checkpoint['validation_episodes']==[4]
        data=pd.read_csv(directory/f'test_{row.condition}_{row.trial}.csv')
        np.testing.assert_allclose(data[['true_theta','true_omega']],episodes[5][['true_theta','true_omega']].to_numpy()[49:],atol=1e-12,rtol=0)
        scores=metric(data[['true_theta','true_omega']].to_numpy(),data[['theta_est','omega_est']].to_numpy(),np.array(checkpoint['normalization']['y_std']))
        for name,value in scores.items():np.testing.assert_allclose(value,getattr(row,name),rtol=1e-8,atol=1e-12)
    for subset in ['A','B']:
        for training in ['clean','mixed']:
            directory=root/'selectors'/f'{subset}_{training}'
            checkpoint=torch.load(directory/'selector.pt',weights_only=True)
            assert checkpoint['train_episodes']==[3] and checkpoint['validation_episodes']==[4]
            for kind in ['RNN','GRU','LSTM','MLP']:
                expert=torch.load(root/'experts'/f'{subset}_{kind}'/'model.pt',weights_only=True)
                assert expert['train_episodes']==[1,2] and expert['validation_episodes']==[]
                if subset=='B':assert 'gyro_z' not in expert['normalization']['columns']
            online=SelectedEstimator(root,subset,training)
            output=[];durations=[]
            for row in episodes[5].iloc[:100].itertuples():
                start=time.perf_counter()
                result=online.step(dict(acc_x=row.acc_x,acc_y=row.acc_y,gyro_z=row.gyro_z),row.torque)
                elapsed=time.perf_counter()-start
                if result is not None:
                    output.append(result);durations.append(elapsed*1000)
            saved=pd.read_csv(directory/'test_clean_30000.csv').iloc[:len(output)]
            np.testing.assert_allclose([[r['theta'],r['omega']] for r in output],saved[['theta_est','omega_est']],rtol=1e-5,atol=1e-6)
            assert [r['selected'] for r in output]==saved.selected.tolist()
            timings[f'{subset}_{training}']=dict(samples=len(durations),median_ms=float(np.median(durations)),p95_ms=float(np.quantile(durations,.95)))
    (root/'latency.json').write_text(json.dumps(dict(scope='Five estimators, normalization and selector step after warm-up; short local CPU benchmark, two Torch threads; not a deployment guarantee',measurements=timings),indent=2)+'\n')
    source_root=Path(__file__).resolve().parents[2]
    code_hashes={str(p.relative_to(source_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_root/'models/selector').glob('*.py')}
    (root/'implementation.json').write_text(json.dumps(dict(code_sha256=code_hashes),indent=2)+'\n')
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and p.name!='verification.json'}
    report=dict(status='passed',individual_metric_rows_checked=len(rows),online_pipelines_checked=4,output_sha256=hashes)
    (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {len(rows)} metric rows, safe checkpoint loading, split isolation, and four online pipelines.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=Path('results/selector_study'))
    verify(parser.parse_args().output_dir)
