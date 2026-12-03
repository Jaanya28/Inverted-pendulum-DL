"""Video tables from saved neural predictions and frozen validation-selected EKF.
No model is fitted or selected using these test results.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from models.selector.experiment import read_episodes,corrupt
from ekf_model import estimate_episode
OUT=Path(__file__).resolve().parent
STUDY=ROOT/'results/selector_study'
BG='#F5F0E8'; BLUE='#456B8C'; TEXT='#26384A'; PALE='#E4EBF1'; WHITE='#FFFCF7'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':TEXT,'axes.labelcolor':TEXT,'xtick.color':TEXT,'ytick.color':TEXT,'axes.edgecolor':TEXT,'figure.facecolor':BG,'axes.facecolor':WHITE,'savefig.facecolor':BG})
names=['RNN','GRU','LSTM','MLP','EKF']
metrics=['theta_rmse','theta_mae','omega_rmse','omega_mae']
headers=['Model','Angle RMSE\n(rad)','Angle MAE\n(rad)','Velocity RMSE\n(rad/s)','Velocity MAE\n(rad/s)']
cases=[('A','clean','clean','With gyro · clean sensors','with_gyro'),('B','clean','clean','Without gyro · clean sensors','without_gyro'),('B','augmented','noise','Without gyro + sensor noise','without_gyro_noise')]
episodes,source_hash=read_episodes()
configs=json.loads((ROOT/'results/ekf_comparison/frozen_ekf_configs.json').read_text())
rows=[];hashes={}
for subset,training,condition,title,key in cases:
 for trial in range(3 if condition=='noise' else 1):
  frame=corrupt(episodes[5],condition,30000+trial+5)
  truth=frame[['true_theta','true_omega']].to_numpy()[49:]
  times=frame.timestamp.to_numpy()[49:]
  for model in names:
   if model=='EKF':
    pred=estimate_episode(frame,configs[subset+'_'+training])[49:]
    pd.DataFrame(dict(timestamp=times,true_theta=truth[:,0],true_omega=truth[:,1],theta_est=pred[:,0],omega_est=pred[:,1])).to_csv(OUT/f'ekf_{key}_{trial}.csv',index=False)
   else:
    path=STUDY/f'individual/{subset}_{training}_{model}/test_{condition}_{trial}.csv'
    d=pd.read_csv(path)
    np.testing.assert_allclose(d.timestamp,times,atol=1e-12,rtol=0)
    np.testing.assert_allclose(d[['true_theta','true_omega']],truth,atol=1e-12,rtol=0)
    pred=d[['theta_est','omega_est']].to_numpy()
    hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
   if not np.isfinite(pred).all():raise ValueError('Nonfinite predictions')
   e=pred-truth
   rows.append(dict(case=key,condition=title,training=training,model=model,trial=trial,samples=len(truth),theta_rmse=np.sqrt(np.mean(e[:,0]**2)),theta_mae=np.mean(abs(e[:,0])),omega_rmse=np.sqrt(np.mean(e[:,1]**2)),omega_mae=np.mean(abs(e[:,1]))))
per=pd.DataFrame(rows);per.to_csv(OUT/'per_trial_metrics.csv',index=False)
summary=per.groupby(['case','condition','training','model'],sort=False)[metrics].mean().reset_index()
summary.to_csv(OUT/'results_table.csv',index=False)

def fmt(v):return f'{v:.3e}' if v<.0001 else f'{v:.6f}'

def draw_table(ax,group):
 group=group.set_index('model').loc[names]
 cell=[[name]+[fmt(group.loc[name,m]) for m in metrics] for name in names]
 table=ax.table(cellText=cell,colLabels=headers,cellLoc='center',colWidths=[.16,.21,.21,.21,.21],bbox=[0,.03,1,.86])
 table.auto_set_font_size(False);table.set_fontsize(18)
 for (r,c),cell in table.get_celld().items():
  cell.set_edgecolor(BG);cell.set_linewidth(3)
  if r==0:cell.set_facecolor(BLUE);cell.set_text_props(color='white',weight='bold',fontsize=14);cell.set_height(cell.get_height()*1.5)
  else:
   cell.set_facecolor(WHITE if r%2 else '#EFE9DF');cell.set_text_props(color=TEXT)
   if c==0:cell.set_text_props(weight='bold')
 for j,m in enumerate(metrics,1):
  winner=int(np.argmin(group[m].to_numpy()))+1
  table[winner,j].set_facecolor(PALE);table[winner,j].set_text_props(color=BLUE,weight='bold')
 ax.axis('off')

fig,axes=plt.subplots(3,1,figsize=(16,14))
for ax,(_,training,_,title,key) in zip(axes,cases):
 ax.set_title(title+'  |  '+('Noise-trained / noise-calibrated' if training=='augmented' else 'Clean-trained / clean-calibrated'),loc='left',fontsize=19,fontweight='bold',pad=5)
 draw_table(ax,summary[summary.case==key])
fig.suptitle('Estimator results',x=.06,ha='left',fontsize=32,fontweight='bold',y=.98)
fig.text(.06,.925,'Five estimators • Same episode-5 timestamps • Lower is better • Blue cells mark the minimum in each column',fontsize=14)
fig.text(.06,.035,'2,951 samples per run, 0.50–30.00 s. Noise rows: mean of three noise realizations, not three training seeds.',fontsize=12)
fig.text(.06,.015,'Noise: acceleration SD 0.15 m/s²; gyro absent. Different checkpoints across clean/noisy rows. Synthetic benchmark, not hardware validation.',fontsize=11)
fig.subplots_adjust(top=.87,bottom=.065,left=.06,right=.96,hspace=.25)
fig.savefig(OUT/'all_models_results.png',dpi=160);plt.close(fig)
for _,training,_,title,key in cases:
 fig,ax=plt.subplots(figsize=(16,9))
 fig.suptitle(title,x=.06,ha='left',fontsize=30,fontweight='bold',y=.94)
 fig.text(.06,.855,'Five estimators · Lower is better · Blue cells mark the lowest error in each column',fontsize=16)
 draw_table(ax,summary[summary.case==key])
 fig.text(.06,.12,'Training: '+('noise augmentation; EKF uses frozen noise-calibrated settings.' if training=='augmented' else 'clean inputs; EKF uses frozen clean-calibrated settings.'),fontsize=14)
 fig.text(.06,.075,'Episode 5 · 2,951 matching samples · 0.50–30.00 s'+(' · Mean of 3 noise realizations' if training=='augmented' else ''),fontsize=13)
 fig.text(.06,.035,'Models trained/calibrated on episodes 1–3; settings selected on episode 4. One neural-model seed. Different checkpoints across conditions.',fontsize=11)
 fig.subplots_adjust(top=.80,bottom=.18,left=.06,right=.96)
 fig.savefig(OUT/f'{key}_table.png',dpi=160);plt.close(fig)

# Scientific curves for the actual frozen selector bundle; distinct from individual benchmarks.
directory=STUDY/'selectors/A_mixed'
checkpoint=torch.load(directory/'selector.pt',weights_only=True)
d=pd.read_csv(directory/'test_noise_30000.csv');scale=np.array(checkpoint['target_scales'])
y=d[['true_theta','true_omega']].to_numpy()
p=np.stack([d[[name+'_theta',name+'_omega']].to_numpy() for name in names],1)
error=p-y[:,None,:]
score=np.mean((error/scale)**2,axis=2)
index=int(np.flatnonzero(np.isclose(d.timestamp,22.47))[0]);t=float(d.timestamp.iloc[index])
assert d.selected.iloc[index]=='GRU' and names[int(score[index].argmin())]=='GRU'
mask=(d.timestamp>=22.2)&(d.timestamp<=22.75)
styles={'RNN':('#896A9E','--'),'GRU':('#2D6791','-'),'LSTM':('#C16B4A','-.'),'MLP':('#A08332',':'),'EKF':('#4F806E',(0,(5,2)))}
fig,axes=plt.subplots(2,2,figsize=(16,10))
for j,(state,unit) in enumerate([('Angle','rad'),('Angular velocity','rad/s')]):
 ax=axes[0,j];ax.plot(d.timestamp[mask],y[mask,j],color=TEXT,lw=2.6,label='Ground truth',zorder=4)
 for k,name in enumerate(names):
  color,ls=styles[name]
  ax.plot(d.timestamp[mask],p[mask,k,j],color=color,ls=ls,lw=2.7 if name=='GRU' else 1.7,label=name,zorder=5 if name=='GRU' else 3)
  axes[1,j].plot(d.timestamp[mask],error[mask,k,j],color=color,ls=ls,lw=2.7 if name=='GRU' else 1.7,label=name)
 ax.set_title(state+' predictions',loc='left',fontsize=18,fontweight='bold');ax.set_ylabel(unit,fontsize=14)
 axes[1,j].set_title(state+' error: prediction − truth',loc='left',fontsize=18,fontweight='bold')
 axes[1,j].axhline(0,color=TEXT,alpha=.6,lw=1)
 axes[1,j].set(xlabel='Time (s)',ylabel='Error ('+unit+')')
 for row in range(2):
  a=axes[row,j];a.axvline(t,color=BLUE,ls=':',lw=1.5);a.grid(alpha=.14);a.tick_params(labelsize=12)
  val=p[index,1,j] if row==0 else error[index,1,j]
  a.scatter(t,val,s=85,color=styles['GRU'][0],edgecolors=WHITE,lw=2,zorder=8)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.89),ncol=6,frameon=False,fontsize=14)
fig.suptitle('A successful selector decision',x=.06,ha='left',y=.98,fontsize=30,fontweight='bold')
fig.text(.06,.915,'22.47 s · GRU selected · Lowest combined angle/velocity error among all five at this timestamp',fontsize=16)
fig.text(.06,.065,'Why show error curves? Predictions nearly overlap; distance from the zero line makes the differences visible.',fontsize=13)
fig.text(.06,.035,'Gyro included + synthetic noise · Selector-bundle models trained on episodes 1–2 · Ground truth used only for evaluation.',fontsize=11)
fig.text(.06,.013,'Illustrative success selected after evaluation. It does not demonstrate an overall accuracy improvement from the selector.',fontsize=11)
fig.subplots_adjust(top=.79,bottom=.14,left=.07,right=.97,hspace=.36,wspace=.22)
fig.savefig(OUT/'selector_success_curves.png',dpi=180)
fig.savefig(OUT/'selector_success_curves_colored.png',dpi=180);plt.close(fig)
example=pd.DataFrame(dict(model=names,theta=p[index,:,0],omega=p[index,:,1],theta_error=error[index,:,0],omega_error=error[index,:,1],combined_error=score[index]))
example.to_csv(OUT/'selector_success_values.csv',index=False)
protocol=dict(source_sha256=source_hash,scoring=dict(episode=5,start=.5,end=30.,samples=2951),
 neural_models='Saved individual study: train 1–3, validation 4; clean checkpoints for clean cases, augmented checkpoints for noisy case.',
 ekf='Existing frozen configs from results/ekf_comparison/frozen_ekf_configs.json; covariance calibrated on 1–3, Q/R scales selected on 4. These are not selector-bundle EKF configs.',
 noise='Same Gaussian corrupted stream for all five models, seeds 30005/30006/30007 passed to corrupt; acceleration SD 0.15; gyro absent in B.',
 aggregation='Arithmetic mean of per-trial RMSE and MAE across three noise realizations; clean: one deterministic evaluation. Neural training seed 42.',
 limitations=['Different clean/noise checkpoints: this table is not one fixed model evaluated across all conditions.','EKF noise calibration used the earlier broader augmentation family; neural noise training used Gaussian noise.','Known episode-5 benchmark, not a fresh blinded test or real hardware.','Selector-example curves use the separate episode-1–2-trained bundle; do not read their errors as entries in the individual-model table.'],
 source_prediction_sha256=hashes,ekf_configs=configs)
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
print(summary.to_string(index=False))
