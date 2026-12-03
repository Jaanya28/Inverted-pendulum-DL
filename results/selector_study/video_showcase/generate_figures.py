from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent.parent
out=root/'video_showcase'
directory=root/'selectors/A_mixed'
c=torch.load(directory/'selector.pt',weights_only=True)
d=pd.read_csv(directory/'test_noise_30000.csv')
names=c['candidate_order'];scale=np.array(c['target_scales'])
p=np.stack([d[[n+'_theta',n+'_omega']].to_numpy() for n in names],1)
y=d[['true_theta','true_omega']].to_numpy()
e=np.mean(((p-y[:,None,:])/scale)**2,axis=2)
selected=np.array([names.index(n) for n in d.selected]);best=e.argmin(1)
success=int(np.flatnonzero(np.isclose(d.timestamp,22.47))[0]);failure=int(np.argmax(e[np.arange(len(d)),selected]-e.min(1)))
colors=dict(zip(names,['#a855f7','#2563eb','#f97316','#9ca3af','#14b8a6']))
records=[]
for label,index in [('successful_choice',success),('incorrect_choice',failure)]:
 t=d.timestamp.iloc[index];chosen=names[selected[index]];winner=names[best[index]]
 fig=plt.figure(figsize=(14,8),layout='constrained');grid=fig.add_gridspec(2,2,width_ratios=[1.35,1])
 for j,(state,unit) in enumerate([('theta','rad'),('omega','rad/s')]):
  ax=fig.add_subplot(grid[j,0]);mask=abs(d.timestamp-t)<=.6
  ax.plot(d.timestamp[mask],y[mask,j],color='black',lw=2.8,label='Ground truth')
  for k,name in enumerate(names):ax.plot(d.timestamp[mask],p[mask,k,j],color=colors[name],lw=2 if name==chosen else 1,alpha=1 if name==chosen else .6,label=name)
  ax.axvline(t,color='black',ls=':',alpha=.6)
  ax.scatter([t],[p[index,selected[index],j]],s=90,facecolors='none',edgecolors='#dc2626',lw=2,zorder=10)
  ax.set(xlabel='Time (s)',ylabel=f'{state} ({unit})');ax.grid(alpha=.15)
  if j==0:ax.legend(ncol=3,fontsize=9)
 ax=fig.add_subplot(grid[:,1]);bars=ax.bar(names,e[index],color=[colors[n] for n in names])
 bars[selected[index]].set_edgecolor('#dc2626');bars[selected[index]].set_linewidth(3)
 ax.set(yscale='log',ylabel='Actual combined error (log scale; lower is better)',title='Ground truth used here for evaluation only')
 for k,bar in enumerate(bars):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()*1.15,f'{e[index,k]:.3g}',ha='center',fontsize=10)
 ax.set_ylim(max(e[index].min()*.5,1e-12),e[index].max()*2)
 fig.suptitle(f'{label.replace("_"," ").title()} at {t:.2f} s  |  Selected: {chosen}  |  Actual best: {winner}',fontsize=18)
 fig.supxlabel('Mixed-trained selector; gyro included; noisy test seed 30000. Illustrative timestamp selected after evaluation, not an overall performance claim.',fontsize=10)
 fig.savefig(out/f'{label}.png',dpi=160);plt.close(fig)
 table=pd.DataFrame(dict(model=names,theta=p[index,:,0],omega=p[index,:,1],true_theta=y[index,0],true_omega=y[index,1],combined_error=e[index],selected=[n==chosen for n in names]))
 table.to_csv(out/f'{label}.csv',index=False)
 records.append(dict(example=label,timestamp=float(t),selected=chosen,actual_best=winner,combined_errors=dict(zip(names,e[index].tolist()))))
fig,axes=plt.subplots(3,1,figsize=(14,8),sharex=True,layout='constrained')
for j,unit in enumerate(['Angle (rad)','Angular velocity (rad/s)']):
 axes[j].plot(d.timestamp,y[:,j],color='black',lw=1.6,label='Ground truth')
 axes[j].plot(d.timestamp,p[np.arange(len(d)),selected,j],color='#2563eb',lw=1,label='Selected output')
 axes[j].set_ylabel(unit);axes[j].legend(loc='upper right');axes[j].grid(alpha=.15)
axes[2].step(d.timestamp,selected,where='post',color='#2563eb',label='Selected estimator')
axes[2].scatter(d.timestamp[best==selected],selected[best==selected],s=5,color='#16a34a',label='Choice has lowest combined error')
axes[2].set(yticks=range(5),yticklabels=names,xlabel='Time (s)',ylabel='Selection',ylim=(-.4,4.4));axes[2].legend(loc='upper left')
fig.suptitle(f'Full noisy test: selector chose the lowest-error estimator at {100*np.mean(best==selected):.1f}% of samples',fontsize=17)
fig.supxlabel('Gyro included; mixed-trained selector; test seed 30000. Lowest-error choices are identified afterward using ground truth.',fontsize=10)
fig.savefig(out/'full_run_timeline.png',dpi=160);plt.close(fig)
(root/'video_showcase/examples.json').write_text(json.dumps(dict(case='A_mixed/test_noise_30000',choice_match_fraction=float(np.mean(best==selected)),examples=records),indent=2))
print(json.dumps(records,indent=2))
