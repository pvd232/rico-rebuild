"""Mandatory before the scientific runs. This module never launches compute."""
from functools import lru_cache
import inspect, json, subprocess
from pathlib import Path
from controls import require,sha
from plan import HERE, P, PROTOCOL, jobs, schedule
from verified_metrics import MEAN,DELTA

def run(*cmd,cwd=HERE):
    return subprocess.run(cmd,cwd=cwd,check=True,text=True,capture_output=True).stdout.strip()

def check_workspace():
    import viper
    source=Path(inspect.getfile(viper)).resolve().parent
    require(run('git','rev-parse','HEAD',cwd=source)==P['certification']['viper_commit'],'different VIPER')
    require(not run('git','status','--porcelain','--untracked-files=no',cwd=source),'modified VIPER')
    require(run('git','rev-parse','--show-toplevel')==str(HERE),'workspace root')
    for f in [*HERE.glob('*.py'),*list((HERE/'lean').glob('*.lean')),HERE/'jobs.json',HERE/'protocol.json',
              HERE/'uv.lock',HERE/'viper.toml',HERE/'lean/lean-toolchain',HERE/'lean/lakefile.toml',HERE/'lean/lake-manifest.json']:
        name=f.relative_to(HERE).as_posix()
        require(run('git','rev-parse','HEAD:'+name)==run('git','hash-object',name),'uncommitted '+name)
    require(json.loads((HERE/'jobs.json').read_text())==dict(protocol_sha256=PROTOCOL,jobs=list(jobs())),'work orders')
    require(sha(HERE/'protocol.json')==PROTOCOL,'changed protocol bytes')
    require(MEAN.fingerprint()==MEAN.sha256 and DELTA.fingerprint()==DELTA.sha256,'changed proofs')
    audit(run('git','rev-parse','HEAD'))

@lru_cache(maxsize=1)
def audit(commit):
    for seed in P['seeds']:
        counts=[0]*1703
        for rows,h in schedule(1703,seed):
            require(len(set(rows))==128 and len(set(h))==341 and set(rows)<=set(h)<=set(range(1703)),'schedule')
            for r in rows:counts[r]+=1
        require(min(counts)==13 and max(counts)==14,'unbalanced schedule')
    run('lake','build','GraphStudy',cwd=HERE/'lean')
    require('checked six theorems' in run('lake','env','lean','Audit.lean',cwd=HERE/'lean'),'axiom audit')
    require('rejected one-unit substitution' in run(__import__('sys').executable,'-B','test_rows.py'),'row fixture')
    run(__import__('sys').executable,'-B','-m','unittest','test_contract','test_receipts','test_alignment','test_fit')

if __name__=='__main__':
    check_workspace()
    print('workspace verified')
