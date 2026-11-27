"""Build isolated Webots worlds and execute a predefined, held-out scenario suite."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def scenarios():
    base=dict(initial_angle=.1,initial_omega=0.,duration=30.,phase=.4,amplitudes=[1.2,.6],
        frequencies=[.35,.8],kp=8.,kd=2.5,mass=.5,length=1.1,disturbance=0.)
    variants=[('reference',{}),('angle_negative',dict(initial_angle=-.25)),('angle_positive',dict(initial_angle=.25)),
        ('velocity_negative',dict(initial_omega=-.3)),('velocity_positive',dict(initial_omega=.3)),
        ('phase_new',dict(phase=2.2)),('frequency_low',dict(frequencies=[.2,.55])),
        ('frequency_high',dict(frequencies=[.5,1.1])),('amplitude_low',dict(amplitudes=[.6,.3])),
        ('amplitude_high',dict(amplitudes=[1.8,.9])),('gain_low',dict(kp=6.,kd=2.)),
        ('gain_high',dict(kp=10.,kd=3.)),('mass_low',dict(mass=.4)),('mass_high',dict(mass=.6)),
        ('length_short',dict(length=.9)),('length_long',dict(length=1.3)),
        ('disturbance_positive',dict(disturbance=1.)),('disturbance_negative',dict(disturbance=-1.)),
        ('combined_1',dict(mass=.6,frequencies=[.25,.65],initial_angle=-.2,phase=1.3)),
        ('combined_2',dict(length=.9,kp=10.,kd=3.,disturbance=.8,phase=2.8)),
        ('corrected_upright_rod',dict(correct_geometry=True))]
    return [dict(base,**v,name=name,episode_id=101+i) for i,(name,v) in enumerate(variants)]

def build(destination):
    destination=Path(destination).resolve(); destination.mkdir(parents=True,exist_ok=True)
    src=ROOT/'simulation/webots'
    controller=destination/'controllers/gru_collection'; controller.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src/'controllers/gru_collection/gru_collection.py',controller/'gru_collection.py')
    worlds=destination/'worlds'; worlds.mkdir(exist_ok=True)
    entries=[]
    for c in scenarios():
        c['output']=str(destination/'data'/f"episode_{c['episode_id']}.csv")
        text=(src/'worlds/inverted_pendulum.wbt').read_text()
        text=text.replace('controller "pendulum_controller"','controller "gru_collection"')
        text=re.sub(r'(jointParameters HingeJointParameters\s*\{\s*position\s+)[^\n]+',r'\g<1>0',text)
        text=re.sub(r'rotation 0 0 1 [^\n]+','rotation 0 0 1 0',text)
        text=re.sub(r'\n\s*(?:linearVelocity|angularVelocity) [^\n]+','',text)
        text=text.replace('mass 0.5',f"mass {c['mass']}")
        text=text.replace('height 1.1',f"height {c['length']}")
        text=text.replace('translation 0 0.55 0',f"translation 0 {c['length']/2} 0")
        if c.get('correct_geometry'):
            # Rotate only the two geometry Pose nodes, not the IMU frames.
            text=re.sub(r'(Pose\s*\{\s*translation 0 '+str(c['length']/2)+r' 0)',
                r'\1\n            rotation 1 0 0 -1.5707963267948966',text)
        world=worlds/f"{c['name']}.wbt"; world.write_text(text)
        config=destination/f"{c['name']}.json"; config.write_text(json.dumps(c,indent=2))
        entries.append(dict(name=c['name'],episode_id=c['episode_id'],world=str(world),config=str(config),output=c['output']))
    (destination/'manifest.json').write_text(json.dumps(entries,indent=2)); return entries

def main():
    p=argparse.ArgumentParser(); p.add_argument('--webots',type=Path); p.add_argument('--output',type=Path,default=ROOT/'results/gru/fresh_simulations')
    a=p.parse_args(); entries=build(a.output)
    if not a.webots: print(f'Prepared {len(entries)} scenarios. Supply --webots to execute.'); return
    statuses=[]
    for item in entries:
        output=Path(item['output']); statuspath=output.with_suffix('.status.json')
        if output.exists() and statuspath.exists():
            statuses.append(json.loads(statuspath.read_text())); continue
        env=dict(os.environ,PENDULUM_SCENARIO=item['config'],WEBOTS_PYTHON_COMMAND=str(ROOT/'.venv/bin/python'))
        cmd=[str(a.webots),'--batch','--mode=fast','--no-rendering','--minimize','--stdout','--stderr',item['world']]
        log=a.output/f"{item['name']}.log"
        try:
            with log.open('w') as f: completed=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=150)
            code=completed.returncode
        except subprocess.TimeoutExpired: code='timeout'
        status=json.loads(statuspath.read_text()) if statuspath.exists() else dict(settled=False,samples=0,execution_failure=code,scenario=item['name'])
        statuses.append(status); print(item['name'],status.get('samples'),code,flush=True)
        (a.output/'execution_summary.json').write_text(json.dumps(statuses,indent=2))
        if not statuspath.exists():
            raise RuntimeError(f'Webots did not produce collector output; inspect {log}')

if __name__=='__main__': main()
