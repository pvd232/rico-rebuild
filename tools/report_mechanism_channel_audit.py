"""Render aggregate-only checkpoint channel diagnostics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


LABELS={
    'RNA_process_target_unknown':'RNA process targets',
    'ag_distal':'AG distal',
    'ag_proximal':'AG proximal',
    'curated_signed_negative':'Curated repressive TF targets',
    'curated_signed_positive':'Curated activating TF targets',
    'curated_unsigned':'Curated unsigned TF targets',
    'eclip_RNA_binding_unknown':'eCLIP RNA binding',
    'reactome_RNA_product_unknown':'Reactome RNA products',
    'stress_ag_distal':'Stress → AG distal',
    'stress_ag_proximal':'Stress → AG proximal',
    'stress_curated_signed_negative':'Stress → repressive TF targets',
    'stress_curated_signed_positive':'Stress → activating TF targets',
    'stress_curated_unsigned':'Stress → unsigned TF targets',
}


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    r=json.loads((a.directory/'channel_audit.json').read_text());names=r['channels'];y=np.arange(len(names))
    fig,axes=plt.subplots(1,3,figsize=(14,7.4),sharey=True)
    specs=[('Effect of removing channel','drop'),('Channel alone versus all off','only'),('Correct versus shuffled targets\n(channel alone)','assignment')]
    colors={'fit':'#667085','tune':'#009E73','hold':'#0072B2'}
    for ax,(title,kind) in zip(axes,specs):
        for split,offset in [('fit',-.18),('tune',0),('hold',.18)]:
            rows=r['splits'][split]['channels']
            values=[rows[c]['real_minus_shuffled_alone'] if kind=='assignment' else rows[c]['interventions'][kind]['delta_full' if kind=='drop' else 'delta_off'] for c in names]
            ax.scatter(np.array(values)*1000,y+offset,s=22,label=split.upper(),color=colors[split],zorder=3)
        ax.axvline(0,color='#333333',linewidth=.8);ax.grid(axis='y',alpha=.15)
        ax.set_title(title,fontsize=11,pad=14);ax.set_xlabel('Change in mean PD × 1,000')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(y,[LABELS[c] for c in names],fontsize=10);axes[0].invert_yaxis()
    axes[2].legend(frameon=False,loc='lower right')
    fig.suptitle('Which mechanistic activity channels help at the saved checkpoint?',fontsize=15,y=.98)
    fig.text(.02,.02,'All 1,703 FIT / 82 TUNE / 272 HOLD perturbations. Fixed weights; terminal inputs only. HOLD is exploratory development evidence.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.055,1,.945));fig.savefig(a.directory/'channel_effects.png',dpi=160);plt.close(fig)
    lines=['| Intervention | FIT (all 1,703) | TUNE (82) | HOLD (272) |','|---|---:|---:|---:|']
    for kind in ('full','off'):
        lines.append('| '+kind+' | '+' | '.join(f"{r['splits'][s][kind]['PD']:.9f}" for s in ('fit','tune','hold'))+' |')
    for c in names:
        for kind in ('drop','only','only_shuffled','shuffle'):
            lines.append('| '+LABELS[c]+' — '+kind+' | '+' | '.join(f"{r['splits'][s]['channels'][c]['interventions'][kind]['PD']:.9f}" for s in ('fit','tune','hold'))+' |')
    (a.directory/'ALL_SCORES.md').write_text('# All fixed-checkpoint intervention scores\n\n'+
        'Higher mean per-perturbation Pearson correlation (PD) is better. FIT is the full set, unlike the 128-query monitor in the training report. '
        '`drop` removes one channel from the full set; `only` retains it alone; `only_shuffled` retains only its permuted target pattern; '
        '`shuffle` permutes that channel within the full background. All weights and the AG backbone stay fixed.\n\n'+'\n'.join(lines)+'\n')


if __name__=='__main__':main()
