"""Build readable CSVs and plots from the saved every-epoch experiment logs."""
from pathlib import Path
import csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
READ=lambda p:json.loads(p.read_text())
def flatten(d,prefix=''):
 out={}
 for k,v in d.items():
  name=prefix+k
  if isinstance(v,dict):out.update(flatten(v,name+'.'))
  elif isinstance(v,(str,int,float,bool)) or v is None:out[name]=v
 return out

def csv_write(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
 summaries={}
 for name in ['varpro_episodic_20260928','varpro_confirm_20260928','varpro_combined_20260928']:
  root=ROOT/'reports'/name
  if not (root/'results.json').exists():continue
  rows=[]
  for f in sorted((root/'logs').glob('*.json')):
   r=READ(f)
   for epoch in r['epochs']:rows.append(dict(arm=r['arm'],**r['config'],**flatten(epoch)))
  csv_write(root/'student_loss_trajectories.csv',rows)
  teacher=[]
  for f in sorted((root/'teachers').glob('*/*/training.json')):
   for r in READ(f)['history']:teacher.append(flatten(r))
  csv_write(root/'teacher_loss_trajectories.csv',teacher)
  grouped={}
  for r in rows:
   group=r['variant']
   grouped.setdefault((group,r['epoch']),[]).append(r)
  means=[]
  for (group,epoch),rr in sorted(grouped.items()):
   mean={'group':group,'epoch':epoch,'runs':len(rr)}
   for key in rr[0]:
    if key.startswith(('full_fit.','gradient_probe.','minibatch.')) or key in ['alignment_weight','reconstruction_weight','clipped_minibatch_fraction','mean_preclip_global_gradient_norm']:
     vals=[r.get(key) for r in rr]
     if all(isinstance(v,(int,float)) for v in vals):mean[key]=statistics.mean(vals)
   means.append(mean)
  csv_write(root/'mean_student_loss_trajectories.csv',means)
  summaries[name]={'student':[r for r in means if r['epoch'] in [0,8,16,24,32]],'teacher':[]}
  for dims in sorted({r['anchor_dims'] for r in teacher}):
   for epoch in [1,5,10,15]:
    rr=[r for r in teacher if r['anchor_dims']==dims and r['epoch']==epoch]
    summaries[name]['teacher'].append({k:statistics.mean([r[k] for r in rr]) for k in rr[0] if isinstance(rr[0][k],(int,float)) and k!='seed'})
  fig,axs=plt.subplots(2,3,figsize=(13.8,7.2),layout='constrained')
  palette={'baseline':'#333333','reconstruct':'#0072B2','align_fade':'#D55E00','combined':'#009E73','anchor128':'#333333','anchor32':'#0072B2','varpro':'#0072B2','episodic':'#D55E00'}
  panels=[('full_fit.alignment_raw','Alignment: raw cosine loss'),('full_fit.alignment_weighted','Alignment: weighted loss'),
          ('full_fit.reconstruction_raw','Optimized readout: raw standardized MSE'),('full_fit.reconstruction_weighted','Optimized readout: weighted MSE'),
          ('gradient_probe.weighted_norms.alignment','Alignment: shared gradient norm'),('gradient_probe.weighted_norms.reconstruction','Optimized readout: shared gradient norm')]
  if name.startswith('partial_'):
   panels=[('full_fit.alignment_raw','Student alignment: raw cosine loss'),('full_fit.retrieval_coefficient','Student retrieval: coefficient MSE'),
           ('full_fit.retrieval_correlation_raw','Student retrieval: correlation loss'),('full_fit.total','Student: full-FIT total loss'),
           ('gradient_probe.weighted_norms.alignment','Alignment: shared gradient norm'),('gradient_probe.weighted_norms.response','Response: shared gradient norm')]
  for ax,(key,title) in zip(axs.flat,panels):
   for group in sorted({r['group'] for r in means}):
    rr=[r for r in means if r['group']==group]
    # An untrained head is retained only as a zero-weight control; hide its MSE.
    if 'reconstruction_raw' in key and not any(r['reconstruction_weight'] for r in rr):continue
    ax.plot([r['epoch'] for r in rr],[r.get(key,0.) for r in rr],label=group,lw=1.7,color=palette[group])
   ax.set(title=title,xlabel='Student epoch');ax.grid(alpha=.2)
  axs[0,0].legend(fontsize=8)
  fig.suptitle('Means across matched seed pairs; fixed full fading anchor; gradient probe uses 128 FIT queries',fontsize=11)
  fig.savefig(root/'loss_trajectories.png',dpi=170);fig.savefig(root/'loss_trajectories.svg');plt.close(fig)
  if name.startswith('partial_'):
   fig,axs=plt.subplots(2,3,figsize=(13.8,7.2),layout='constrained')
   panels=[('training.coordinate_anchor','Teacher anchor: raw cosine loss'),('training.coordinate_anchor_weighted','Teacher anchor: weighted loss'),
           ('first32_key_energy_fraction','First 32 coordinates: key energy fraction'),('direct_standardized_coefficient_mse','Teacher direct: standardized MSE'),
           ('fit_loo_coefficient_corr','Teacher retrieval: FIT LOO coefficient correlation'),('training.total','Teacher: total training loss')]
   for ax,(key,title) in zip(axs.flat,panels):
    for dims in sorted({r['anchor_dims'] for r in teacher},reverse=True):
     epochs=sorted({r['epoch'] for r in teacher});values=[[r[key] for r in teacher if r['anchor_dims']==dims and r['epoch']==e] for e in epochs]
     color=palette['anchor'+str(dims)]
     ax.plot(epochs,[statistics.mean(v) for v in values],label='anchor'+str(dims),color=color)
     ax.fill_between(epochs,[min(v) for v in values],[max(v) for v in values],alpha=.12,color=color)
    ax.set(title=title,xlabel='Teacher epoch');ax.grid(alpha=.2)
   axs[0,0].legend(fontsize=8)
   fig.suptitle('Two fresh teacher seeds: mean and range; the partial anchor imposes no energy quota',fontsize=11)
   fig.savefig(root/'teacher_anchor_trajectories.png',dpi=170);fig.savefig(root/'teacher_anchor_trajectories.svg');plt.close(fig)
  for svg in root.glob('*.svg'):svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 (ROOT/'reports/varpro_episodic_loss_summary_20260928.json').write_text(json.dumps(summaries,indent=2)+'\n')
 print('SUMMARIZED',list(summaries))
 for name,s in summaries.items():
  print(name)
  for r in s['student']:
   if r['epoch'] in [0,16,32]:print(json.dumps({k:v for k,v in r.items() if k in ['group','epoch'] or k.startswith('full_fit.') or k.startswith('gradient_probe.weighted_norms.') or k.startswith('gradient_probe.cosine.')}))
  print('TEACHER',json.dumps(s['teacher']))

if __name__=='__main__':main()
