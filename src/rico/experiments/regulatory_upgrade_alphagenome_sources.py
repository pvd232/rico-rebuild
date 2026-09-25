"""Read-only recovery of the user's existing gene-level AlphaGenome sources.

The k562-gwps-raw repository MUST be included; filtering repository names by
'alpha|rico|mantra' previously missed it. Does not generate replacement predictions.
"""
import argparse,json,os,re,time,shutil
from pathlib import Path
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments.regulatory_final_preflight import schema

PATTERN=re.compile(r'alphagenome|alpha_genome|alpha-genome|ag_film|ag_embedding|ag_feature|v1869|ag_context',re.I)


def run(out):
    out.mkdir(parents=True,exist_ok=True);report={'local':[],'HF':[],'errors':[],'training_is_separate':True}
    deadline=time.monotonic()+45
    for root in [Path('/home/machina/rico/inputs'),Path('/home/machina/rico/experiments'),
                 Path('/home/machina/rico-controlstate-stopping-experiment'),Path('/home/machina/MANTRA'),
                 Path('/home/machina/mantra')]:
        if not root.is_dir():continue
        for directory,children,filenames in os.walk(root):
            children[:]=[n for n in children if n not in ('.git','.venv','__pycache__','node_modules')]
            if time.monotonic()>deadline:break
            for filename in filenames:
                p=Path(directory)/filename
                if not PATTERN.search(str(p)) or p.suffix not in ('.npz','.npy','.json','.yaml','.tsv','.csv'):continue
                if not p.is_file():continue
                r={'path':str(p),'bytes':p.stat().st_size}
                if p.suffix in ('.npz','.npy'):
                    try:r['schema']=schema(p)
                    except Exception as e:r['schema_error']=type(e).__name__
                if p.stat().st_size<32*1024*1024:r['sha256']=base.sha(p)
                if p.suffix in ('.json','.yaml') and p.stat().st_size<300000:r['text']=p.read_text(errors='replace')
                report['local'].append(r)
        if time.monotonic()>deadline:break
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi();budget=0
    for repo in ('pvd232/k562-gwps-raw','pvd232/mantra-archives-public'):
        entry={'repo_id':repo,'repo_type':'dataset','matches':[],'metadata':[],'complete':False}
        report['HF'].append(entry)
        try:
            entry['revision']=api.repo_info(repo,repo_type='dataset').sha
            started=time.monotonic();count=0
            for item in api.list_repo_tree(repo,repo_type='dataset',revision=entry['revision'],recursive=True):
                count+=1;name=item.path;size=getattr(item,'size',None)
                matched=bool(PATTERN.search(name))
                if matched:entry['matches'].append({'path':name,'bytes':size,'blob_id':getattr(item,'blob_id',None)})
                is_metadata=name.lower().endswith(('manifest.json','index.json','metadata.json','feature_schema.json'))
                if size and size<2000000 and (matched or is_metadata) and budget+size<24000000:
                    p=Path(hf_hub_download(repo,filename=name,repo_type='dataset',revision=entry['revision']))
                    budget+=size
                    text=p.read_text(errors='replace') if p.suffix in ('.json','.yaml','.md','.txt','.tsv') else ''
                    if matched or PATTERN.search(text):
                        dest=out/'source_metadata'/repo.split('/')[-1]/name;dest.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(p,dest)
                        entry['metadata'].append({'path':name,'local':str(dest),'sha256':base.sha(dest),'bytes':size})
                if time.monotonic()-started>180 or count>=150000:
                    entry['stop_reason']='bounded_source_recovery';break
            else:entry['complete']=True
            entry['entries_visited']=count
        except Exception as e:
            entry['error']=type(e).__name__;report['errors'].append({'repo':repo,'error':type(e).__name__})
        base.save_json(out/'alphagenome_recovery.json',report)
    report['qualification']='An incomplete listing is not evidence that a source is absent. Gene and track axes must be verified before training AG arms.'
    base.save_json(out/'alphagenome_recovery.json',report)
    print('UPGRADE_ALPHAGENOME_RECOVERY',json.dumps({'local':len(report['local']),
      'HF':[{'repo':r['repo_id'],'matches':len(r['matches']),'complete':r['complete']} for r in report['HF']],
      'errors':report['errors']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
