"""Evaluate frozen final models on new Webots episodes without refitting."""
from pathlib import Path
import json
import pandas as pd
from evaluate_gru import evaluate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/gru'

def main():
    manifest=json.loads((OUT/'fresh_simulations/manifest.json').read_text())
    successful=[]; rows=[]; failures=[]
    for entry in manifest:
        path=Path(entry['output']); statuspath=path.with_suffix('.status.json')
        if not statuspath.exists(): failures.append(dict(scenario=entry['name'],reason='not executed')); continue
        status=json.loads(statuspath.read_text())
        if not status['settled'] or status['unstable'] or status['samples']!=3000:
            failures.append(dict(scenario=entry['name'],reason=status)); continue
        successful.append(pd.read_csv(path))
    (OUT/'fresh_simulations/excluded_scenarios.json').write_text(json.dumps(failures,indent=2))
    if not successful: raise RuntimeError('No complete stable fresh simulation episodes')
    data=OUT/'fresh_simulations/combined.csv'; pd.concat(successful,ignore_index=True).to_csv(data,index=False)
    eps=sorted(pd.concat(successful).episode_id.unique().tolist())
    names={e['episode_id']:e['name'] for e in manifest}
    for subset in 'AB':
        for augmented in (False,True):
            for seed in range(5):
                name=f'final_{subset}_{"augmented" if augmented else "clean"}_s{seed}'; run=OUT/'runs'/name
                if not (run/'gru_model.pth').exists(): raise RuntimeError('Final models have not been frozen and trained')
                result=evaluate(run,episodes=eps,data_path=data,output=run/'fresh_simulations',plots=False)
                for r in result: r.update(run=name,subset=subset,augmentation=augmented,seed=seed,scenario=names[r['episode_id']])
                rows.extend(result); print('Fresh evaluation',name,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'fresh_simulation_metrics.csv',index=False)

if __name__=='__main__': main()
