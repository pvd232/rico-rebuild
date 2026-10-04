"""Recreate the diagnostic figure from committed JSON; no model execution."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root=Path(__file__).resolve().parent
data=json.loads((root/'trace.json').read_text())
depths=[0,1,2,4,8,12]
colors={'fresh':'#2463A0','one_pass':'#E28030','mature':'#298466'}
labels={'fresh':'Zero updates','one_pass':'One FIT pass','mature':'Trained checkpoint'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'svg.fonttype':'none','font.family':'DejaVu Sans','axes.titleweight':'bold'})
fig,axes=plt.subplots(2,2,figsize=(11.5,7.6),layout='constrained')
for name,snapshot in data['snapshots'].items():
    steps=list(range(1,13))
    axes[0,0].semilogy(steps,[snapshot['max_abs_increment_by_step'][str(k)] for k in steps],
        color=colors[name],marker='o',markersize=3,label=labels[name])
    axes[0,1].plot(depths,[100*snapshot['depths'][str(k)]['relative_change_from_seed'] for k in depths],
        color=colors[name],marker='o',markersize=3,label=labels[name])
    axes[1,0].plot(depths,[snapshot['feature_geometry'][str(k)]['pooled_unit']['centered_participation_rank'] for k in depths],
        color=colors[name],marker='o',markersize=3,label=labels[name])
axes[0,0].axhspan(1e-8,2e-7,color='#E9ECEF',zorder=0)
axes[0,0].set(title='A. Updates reach float32-scale changes',xlabel='Update',ylabel='Largest absolute state update')
axes[0,0].legend(frameon=False,fontsize=9)
axes[0,1].set(title='B. Propagation stays close to the seed',xlabel='Depth',ylabel='Change from seed / seed norm (%)')
axes[1,0].set(title='C. Normalized features retain distinctions',xlabel='Depth',ylabel='Centered kernel participation rank')
for name,color,label in [('unpooled','#697483','Named process states'),('pooled_raw','#A16290','Group means'),('pooled_unit','#2463A0','Normalized group means')]:
    axes[1,1].plot(depths,[data['readouts'][f'{name}_depth{k}']['validation_PD'] for k in depths],color=color,marker='o',markersize=3,label=label)
axes[1,1].set(title='D. Equally fitted FIT-validation readouts',xlabel='Depth',ylabel='Mean gene Pearson correlation')
axes[1,1].legend(frameon=False,fontsize=9,loc='center right')
for ax in axes.flat:
    ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.18)
fig.savefig(root/'depth_diagnosis.svg')
fig.savefig(root/'depth_diagnosis_preview.png',dpi=160)
