"""Render the measured FIT diagnostics; no training or selection occurs here."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);args=p.parse_args()
models=json.loads(args.data.read_text())['models']
selected=max((m for m in models if m['matrix_dim']==304),key=lambda m:m['TUNE_PD'])
colors=['#334155','#2563eb','#059669','#d97706','#dc2626']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','svg.fonttype':'none'})
fig,axes=plt.subplots(2,3,figsize=(14,8.8));axes=axes.ravel()
for m,color in zip(models,colors):
    t=m['trace'];x=[r['epoch'] for r in t]
    label='192D baseline' if m['matrix_dim']==192 else f"304D, metric LR {m['matrix_rate']:g}x"
    for ax,key,mult in [(axes[0],'retrieval_loss',1),(axes[1],'relative_W_change',100),
                        (axes[2],'reg_to_response_gradient',100),(axes[3],'condition',1)]:
        ax.plot(x,[r[key]*mult for r in t],color=color,lw=2,label=label)
titles=['A  Retrieval objective on fixed FIT probe','B  Learned change from identity',
        'C  Regularization vs. retrieval gradient','D  Metric condition number',
        'E  Selected304: retrieval gradients','F  Selected304: donor sensitivity']
ylabs=['Coefficient MSE + 0.2 correlation loss','Matrix change / identity norm (%)',
       'Gradient norm ratio (%)','Largest / smallest singular value',
       'W-column gradient RMS','Total variation after block permutation']
trace=selected['trace'];epochs=[r['epoch'] for r in trace]
for name,label,color in [('response','Response128','#2563eb'),('family','Family64','#059669'),
                         ('interaction','Interaction112','#d97706')]:
    axes[4].plot(epochs,[r['W_block_gradient_rms'][name] for r in trace],label=label,color=color,lw=2)
    axes[5].plot(epochs,[r['permutation_TV'][name] for r in trace],label=label,color=color,lw=2)
for ax,title,ylabel in zip(axes,titles,ylabs):
    ax.set(title=title,xlabel='Student epoch',ylabel=ylabel,xlim=(0,16))
    ax.set_xticks([0,4,8,12,16]);ax.grid(alpha=.18)
    ax.axvline(8,color='#94a3b8',ls=':',lw=1)
axes[0].set_yscale('log');axes[4].set_yscale('log')
axes[4].legend(frameon=False,fontsize=9);axes[5].legend(frameon=False,fontsize=9)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=5,loc='upper center',bbox_to_anchor=(.5,.944),frameon=False,fontsize=10)
fig.suptitle('Direct304: stable gradients, changed biological retrieval geometry',fontsize=17,fontweight='bold',y=.986)
fig.text(.5,.019,'Fixed FIT128 probe and donor mask; seed123460. Panels E/F: TUNE-selected304 at metric LR0.3x.\n'
         'Dotted line: student LR decays after epoch8. Permutations probe the scorer only; they do not establish generalization benefit.',
         ha='center',fontsize=9,color='#475569')
fig.tight_layout(rect=(.01,.065,.995,.905),h_pad=2.6,w_pad=2.0)
args.out.mkdir(parents=True,exist_ok=True)
for extension in ('png','svg'):
    fig.savefig(args.out/f'direct304_diagnostics.{extension}',dpi=160,facecolor='white')
svg=args.out/'direct304_diagnostics.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
print(args.out/'direct304_diagnostics.png')
