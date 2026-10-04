"""Build a fixed-run descriptive comparison and reproducible learning curves."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);a=p.parse_args()
    result=json.loads((a.folder/'full_training.json').read_text());assert result['status']=='complete'
    arrays=dict(np.load(a.folder/'full_per_perturbation_scores.npz',allow_pickle=False))
    rows={name:arm['after'] for name,arm in result['arms'].items()}
    contrasts={}
    for other in ('AG_continuation','target_shuffled'):
        contrasts[other]={}
        for split in ('tune','hold'):
            delta=arrays['real_'+split]-arrays[other+'_'+split]
            rng=np.random.default_rng(58024)
            boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
            contrasts[other][split]=dict(mean_delta=float(delta.mean()),wins=int((delta>0).sum()),n=len(delta),
                target_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    metadata=dict(scores=rows,paired=contrasts,seconds=result['seconds'],protocol=result['protocol'],
        original_AG_checkpoint=dict(tune_PD=.6623397739,hold_PD=.6181879518),
        previous_successful_heterograph=dict(tune_PD=.662507760,hold_PD=.618852720),
        scope='Descriptive single-seed comparison; target bootstrap assumes exchangeable perturbations and does not capture seed or study-selection uncertainty. HOLD is development evidence.',
        total_updates={k:v['training_updates'] for k,v in result['arms'].items()},
        training_stream_hashes={k:v['training_stream_sha256'] for k,v in result['arms'].items()},
        clipped_steps={k:sum(x['clipped_steps'] for x in v['history']) for k,v in result['arms'].items()})
    assert len(set(metadata['training_stream_hashes'].values()))==1
    (a.folder/'comparison_summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,axes=plt.subplots(2,2,figsize=(12,8.5))
    fig.subplots_adjust(top=.83,bottom=.075,left=.075,right=.985,hspace=.40,wspace=.20)
    styles={'AG_continuation':('AG continuation','#656b73'),'real':('Real mechanism targets','#007d79'),'target_shuffled':('Shuffled targets','#b65b0b')}
    for name,arm in result['arms'].items():
        h=arm['history'];x=[v['epoch'] for v in h];label,color=styles[name]
        for ax,y in zip(axes.flat,([v['losses']['gene_correlation'] for v in h],[v['scores']['fit_PD'] for v in h],
                                 [v['scores']['tune_PD'] for v in h],[v['scores']['hold_PD'] for v in h])):
            ax.plot(x,y,label=label,color=color,lw=1.8);ax.set_xlabel('Continuation epoch');ax.set_xticks([1,4,8,12,16]);ax.grid(alpha=.18)
    axes[0,0].set_title('Actual gene prediction loss — all FIT training examples');axes[0,0].set_ylabel('Weighted loss (lower is better)')
    axes[0,1].set_title('FIT prediction PD — fixed 128-query monitor');axes[0,1].set_ylabel('Mean Pearson delta')
    for ax,split,title in ((axes[1,0],'tune','TUNE — 82 perturbations'),(axes[1,1],'hold','HOLD — 272 perturbations')):
        ax.set_title(title);ax.set_ylabel('Mean Pearson delta')
        ax.axhline(metadata['original_AG_checkpoint'][split+'_PD'],ls=':',color='#656b73',lw=1.1,label='Starting AG checkpoint')
        ax.axhline(metadata['previous_successful_heterograph'][split+'_PD'],ls='--',color='#54529b',lw=1.1,label='Previous heterogeneous baseline')
    axes[0,0].legend(frameon=False,fontsize=9);axes[1,1].legend(frameon=False,fontsize=8)
    bound=result['protocol'].get('ag_projection_bound',0.)
    condition=f'Original AG map spectral bound {bound:g}\n' if bound else ''
    fig.suptitle('Mechanistic heterograph: fixed 16-epoch matched continuation\n'+condition+'Joint optimization; final epoch fixed in advance',fontsize=12,y=.97)
    fig.savefig(a.folder/'training_curves.png',dpi=180,bbox_inches='tight',pad_inches=.15);fig.savefig(a.folder/'training_curves.svg',bbox_inches='tight',pad_inches=.15);plt.close(fig)
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
