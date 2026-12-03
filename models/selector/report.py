"""Generate readable summaries and plots from a completed selector study."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(root):
    individual=pd.read_csv(root/'individual_metrics.csv')
    selection=pd.read_csv(root/'selector_metrics.csv')
    agg=individual.groupby(['subset','training','condition','model'])[['theta_rmse','omega_rmse','theta_mae','omega_mae','joint_mse']].mean().reset_index()
    agg.to_csv(root/'individual_summary.csv',index=False)
    def table(frame):
        return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{v:.7g}' if isinstance(v,float) else str(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
    sel=selection[selection.split=='test'].groupby(['subset','selector_training','condition','method'])[['theta_rmse','omega_rmse','joint_mse','switches']].mean().reset_index()
    effect=sel[sel.method=='TCN'].merge(sel[sel.method=='BestFixed'],on=['subset','selector_training','condition'],suffixes=('_tcn','_fixed'))
    effect['joint_error_change_percent']=100*(effect.joint_mse_tcn/effect.joint_mse_fixed-1)
    effect[['subset','selector_training','condition','joint_error_change_percent']].to_csv(root/'selector_effect.csv',index=False)
    usage=[]
    for directory in (root/'selectors').iterdir():
        for path in directory.glob('test_*_*.csv'):
            frame=pd.read_csv(path)
            for name,fraction in frame.selected.value_counts(normalize=True).items():
                usage.append(dict(selector=directory.name,case=path.stem,chosen=name,fraction=fraction))
    pd.DataFrame(usage).to_csv(root/'selector_usage.csv',index=False)
    mixed_effect=effect[effect.selector_training=='mixed']
    worse=int((mixed_effect.joint_error_change_percent>0).sum())
    winning=agg.loc[agg.groupby(['subset','training','condition']).joint_mse.idxmin()]
    relevant=winning[((winning.training=='clean') & (winning.condition=='clean')) | ((winning.training=='augmented') & (winning.condition=='noise'))]
    winner_text='; '.join(f'{r.subset}, {r.training} training, {r.condition} test: {r.model}' for r in relevant.itertuples())
    lines=['# Completed estimator and selector study','',
           f'**Outcome:** All planned clean/noisy and gyro/no-gyro reference runs are complete. The mixed-trained TCN has higher joint test error than the validation-selected fixed candidate in {worse} of {len(mixed_effect)} evaluation conditions. A working selector is not automatically an accuracy improvement; use the baseline comparisons below to assess it.','',
           'Matched neural-model winners by joint error: '+winner_text+'. These are single-seed, existing-dataset findings.','',
           'A includes gyro; B physically excludes gyro from estimators and selector inputs. Clean/noise are evaluation conditions; clean/augmented are estimator training regimes. Noise is Gaussian: acceleration SD 0.15 m/s² and gyro SD 0.03 rad/s. No-noise does not mean no-gyro.','',
           '## Individual models','',
           'Matched reference runs use episodes 1–3 for training, 4 for early stopping, 5 for testing. Four architectures × two sensor subsets × two training regimes = 16 runs. Existing historical results are preserved; these new checkpoints use a common architecture width, budget and pipeline for a comparable reference. One model seed, three noise realizations; noise repetitions are not independent trajectories.','',table(agg),'',
           '## Selector','',
           'To separate the two training stages, eight additional experts (four per sensor subset) use only episodes 1–2, with a fixed training budget and noise augmentation. EKF covariances use only those episodes and the specified noise variances. These are different models from the individual-study checkpoints.','',
           'The clean-only and mixed selectors both use the same frozen augmented expert bundle. Selector training uses episode 3, early stopping and switching thresholds use episode 4, and final scoring uses episode 5. Clean-only versus mixed refers to selector training, not to which candidate checkpoint is used. Noise RNG seeds are distinct across splits. With three noise trials, the mixed training and validation mixtures are 25% clean and 75% noisy samples. Angle errors use the original unwrapped joint angle.','',
           'The TCN uses two causal kernel-3 convolutions (16 channels, dilations 1 and 2), a seven-sample history, and five predicted log(1 + standardized error) scores. It sees current/past sensor inputs, previous torque and all five predicted state pairs. It never receives truth, condition labels, timestamps or episode IDs. It chooses both outputs from one estimator.','',
           'BestFixed is selected using validation errors. Oracle uses ground truth to select the best state pair per timestamp and is an evaluation-only lower bound, never deployable. Switching thresholds and holding times are selected on validation data with an explicit 0.001 switching-frequency penalty.','',table(sel),'',
           'ResidualRule uses a fixed 5% margin and 10-sample minimum hold, selecting by sensor residuals normalized by the noise-aware EKF measurement variances. It never sees true states. EKF_clean_reference is calibrated on episodes 1–2 without added noise; it is an additional reference, not one of the five candidates, so the five-candidate oracle need not beat it.','',
           '## Interpretation','',
           'See `selector_effect.csv` for the percentage change in joint error versus BestFixed (negative is improvement), and `selector_usage.csv` for the selected-model frequencies. A selector is useful only if it improves over the best fixed candidate on held-out conditions. A model that always picks EKF may be the correct outcome on clean simulator data. The table reports actual results without assuming the learned selector wins.','',
           'Episode 5 has been examined in earlier work, so this remains an exploratory benchmark, not a newly blinded evaluation. Five similar trajectories, exact clean gyro velocity, original geometry and episode-1 provenance limitations remain. No claim is made about real hardware, sensor dropout, bias, new dynamics, closed-loop stability or universal architecture superiority.','',
           'Run `python -m models.selector.experiment` to reproduce the experiment and `python -m models.selector.report` to regenerate this report. Checkpoints and normalization are self-contained. `models.selector.inference.SelectedEstimator` runs the frozen five-model pipeline and selector without ground truth.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    for directory in sorted((root/'individual').iterdir()):
        fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
        for col,condition in enumerate(['clean','noise']):
            data=pd.read_csv(directory/f'test_{condition}_0.csv')
            for row,state in enumerate(['theta','omega']):
                ax=axes[row,col]
                ax.plot(data.timestamp,data['true_'+state],label='Truth',color='black')
                ax.plot(data.timestamp,data[state+'_est'],label='Prediction',alpha=.7)
                ax.set(title=condition if row==0 else '',ylabel='rad' if state=='theta' else 'rad/s')
                if row==1:ax.set_xlabel('Time (s)')
                ax.legend()
        fig.suptitle(directory.name);fig.tight_layout();fig.savefig(directory/'test_predictions.png',dpi=140);plt.close(fig)
    for subset in ['A','B']:
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for row,regime in enumerate(['clean','augmented']):
            for col,condition in enumerate(['clean','noise']):
                group=agg[(agg.subset==subset)&(agg.training==regime)&(agg.condition==condition)]
                axes[row,col].bar(group.model,group.joint_mse)
                axes[row,col].set(title=f'{regime} training / {condition} test',yscale='log',ylabel='Standardized MSE')
        fig.suptitle(f'Four neural estimators — subset {subset}');fig.tight_layout();fig.savefig(root/f'individual_{subset}.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,condition in zip(axes,['clean','noise']):
            group=sel[(sel.subset==subset)&(sel.selector_training=='mixed')&(sel.condition==condition)]
            labels=[{'BestFixed':'Best fixed','EKF':'EKF noise-aware','EKF_clean_reference':'EKF clean','ResidualRule':'Rule'}.get(name,name) for name in group.method]
            ax.bar(labels,group.joint_mse);ax.tick_params(axis='x',rotation=45)
            for label in ax.get_xticklabels():label.set_ha('right')
            ax.set(title=condition,yscale='log',ylabel='Standardized MSE')
        fig.suptitle(f'Mixed-trained selector — subset {subset}');fig.tight_layout();fig.savefig(root/f'selector_{subset}.png',dpi=160);plt.close(fig)
        for regime in ['clean','mixed']:
            directory=root/'selectors'/f'{subset}_{regime}'
            data=pd.read_csv(directory/'test_clean_30000.csv')
            fig,axes=plt.subplots(3,1,figsize=(11,7),sharex=True)
            for ax,state in zip(axes[:2],['theta','omega']):
                ax.plot(data.timestamp,data['true_'+state],label='Truth',color='black')
                ax.plot(data.timestamp,data[state+'_est'],label='Selected',alpha=.7)
                ax.set_ylabel('rad' if state=='theta' else 'rad/s');ax.legend()
            names=['RNN','GRU','LSTM','MLP','EKF']
            axes[2].step(data.timestamp,data.selected.map(dict(zip(names,range(5)))),where='post')
            axes[2].set(yticks=range(5),yticklabels=names,xlabel='Time (s)',ylabel='Selected')
            fig.tight_layout();fig.savefig(directory/'test_predictions.png',dpi=160);plt.close(fig)
    print(sel[sel.method.isin(['TCN','BestFixed','Oracle'])].to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=Path('results/selector_study'))
    report(parser.parse_args().output_dir)
