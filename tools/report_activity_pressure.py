"""Aggregate-only plots and complete tables for signed activity probes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from report_mechanism_channel_audit import LABELS


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    r=json.loads((a.directory/'activity_pressure.json').read_text())
    focus=('ag_distal','RNA_process_target_unknown','eclip_RNA_binding_unknown','curated_signed_positive')
    fig,axes=plt.subplots(2,2,figsize=(12,8));colors={'fit':'#667085','tune':'#009E73','hold':'#0072B2'}
    for ax,c in zip(axes.flat,focus):
        for split,color in colors.items():
            for kind,style in [('real','-'),('shuffled','--')]:
                rows=r['curves'][split]['channels'][c][kind]
                ax.plot([x['gain'] for x in rows],[1000*x['delta_off'] for x in rows],style,marker='o',markersize=3,color=color,label=split.upper()+' '+kind)
        ax.axhline(0,color='#333333',lw=.7);ax.axvline(0,color='#333333',lw=.7)
        ax.set_title(LABELS[c]);ax.set_xlabel('Channel gain (negative reverses the activity input)')
        ax.set_ylabel('Mean PD minus all-off × 1,000');ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=8,ncol=2)
    fig.suptitle('Direction versus strength at the saved checkpoint',fontsize=16)
    fig.text(.02,.015,'Fixed gains; one channel at a time. All FIT / TUNE / HOLD queries. No gain selected or model retrained; HOLD is development evidence.',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(a.directory/'signed_gain_curves.png',dpi=160);plt.close(fig)
    lines=['# Complete signed-gain scores','',
        'Each channel is used alone; all other terminal inputs are zero. Original AG backbone and all weights remain fixed. PD is mean per-perturbation Pearson correlation. FIT includes all 1,703 queries.','',
        '| Channel | Targets | Gain | FIT | TUNE | HOLD |','|---|---|---:|---:|---:|---:|']
    for c in r['channels']:
        for kind in ('real','shuffled'):
            for i,g in enumerate(r['gains']):
                lines.append('| '+LABELS[c]+' | '+kind+' | '+f'{g:g}'+' | '+' | '.join(f"{r['curves'][s]['channels'][c][kind][i]['PD']:.9f}" for s in ('fit','tune','hold'))+' |')
    lines+=['','## FIT-only signed loss pressure','',
        'Positive dL/dgain means descending the loss reduces the gain. At all-off, positive means the locally preferred direction is reversed. At full strength, positive alone does not distinguish shrinking from reversal. These are virtual-coordinate derivatives, not measured Adam updates. The target-shuffle derivative interpolates toward the fixed permutation from the full mechanism; interpolation can reduce norm, so its derivative alone does not isolate target assignment. The real-versus-shuffled endpoints in the score table preserve input norms.','',
        '| Channel | FIT condition | dL/dgain at full | dL/dgain at off | dL toward shuffled |','|---|---|---:|---:|---:|']
    for i,c in enumerate(r['channels']):
        for condition,v in r['pressure'].items():
            lines.append(f"| {LABELS[c]} | {condition} | {v['full']['dL_dgain'][i]:+.9g} | {v['off']['dL_dgain'][i]:+.9g} | {v['toward_shuffled_dL'][i]:+.9g} |")
    (a.directory/'ALL_SCORES.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
