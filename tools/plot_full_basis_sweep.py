"""Publication figure from the immutable per-pass training receipts."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main(root):
    pairs={32:(16,8),64:(32,16),128:(64,32),256:(128,64)}
    baseline=json.loads((root/'B210_S64/training.json').read_text())['history']
    shared=json.loads((root/'shared210_reference/B210_S64/training.json').read_text())['history']
    histories={f'B{k}_S{r}':json.loads((root/f'B{k}_S{r}/training.json').read_text()) for k,rs in pairs.items() for r in rs}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11.5,8),sharex=True,sharey=True)
    colors=('#007f86','#ba5b25')
    allscores=[h['scores']['tune_PD'] for h in baseline+shared]+[v['scores']['tune_PD'] for h in histories.values() for v in h['history']]
    lo=np.floor((min(allscores)-.002)*100)/100;hi=np.ceil((max(allscores)+.002)*100)/100
    for ax,(k,rs) in zip(axes.flat,pairs.items()):
        ax.axvspan(0,4,color='#dce5ef',alpha=.6,zorder=0)
        ax.axvline(4,color='#718096',lw=.8,ls=':',zorder=1)
        ax.plot([v['epoch'] for v in baseline],[v['scores']['tune_PD'] for v in baseline],color='#939ba8',lw=1.4,ls='--',label='Fixed210 / free64')
        ax.plot([v['epoch'] for v in shared],[v['scores']['tune_PD'] for v in shared],color='#414b5a',lw=1.8,label='Fixed210 / shared64 reference')
        for r,color in zip(rs,colors):
            receipt=histories[f'B{k}_S{r}'];h=receipt['history']
            ax.plot([v['epoch'] for v in h],[v['scores']['tune_PD'] for v in h],color=color,lw=2,label=f'Shared activity rank {r}')
            best=max(h,key=lambda v:v['scores']['tune_PD'])
            ax.scatter(best['epoch'],best['scores']['tune_PD'],s=42,color=color,edgecolor='white',lw=.9,zorder=5)
        ax.set_title(f'Full response rank {k}',loc='left',weight='semibold')
        ax.set_xlim(0,32);ax.set_ylim(lo,hi);ax.set_xticks([0,4,8,12,16,20,24,28,32]);ax.grid(axis='y',alpha=.18)
        ax.legend(loc='lower right',frameon=False,fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Complete FIT passes')
    for ax in axes[:,0]:ax.set_ylabel('Mean TUNE Pearson correlation')
    fig.suptitle('Validation before and after basis learning',x=.08,y=.98,ha='left',fontsize=17,weight='semibold')
    fig.text(.08,.925,'Shading: four-pass frozen-basis warmup. Dots: best TUNE checkpoints. Each line stops at its actual stopping pass.',fontsize=9,color='#465364')
    fig.text(.08,.02,'One seed (123460), 82 TUNE interventions. Dependencies refresh between passes; both reference bases remain fixed. No HOLD selection.',fontsize=9,color='#465364')
    fig.subplots_adjust(top=.865,bottom=.11,left=.08,right=.985,hspace=.29,wspace=.13)
    fig.savefig(root/'learning_curves.png',dpi=180)
    fig.savefig(root/'learning_curves.svg')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
