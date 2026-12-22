"""Receipt checks with no dependency on the scoring labels."""
import hashlib,json,math
from pathlib import Path
from plan import PROTOCOL,P,jobs,HERE

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok,reason):
    if not ok:raise ValueError(reason)

def validate(r,j):
    for key in ('key','arm','seed','static','model_sha256','W180_sha256'):
        require(r[key]==j[key],key)
    require(r['protocol']==PROTOCOL,'wrong protocol')
    g=r['preflight']
    require(g['hidden']==341 and 0<=g['own_root']<1703 and all(g[k] is True for k in
        ('packed','proxy','visible','repeat','parity')),'mask or prediction parity')
    names=set(r['trainable']);changes=set(r['changed'])
    require(len(names)==len(r['trainable']) and changes<=names,'parameter leak')
    require(('step_weight' in changes)==('W' in j['train']),'projection update')
    ops=r['active_ops']
    require(len(ops)==len(set(ops))==11+int(j['static']),'relation count')
    allowed={'step_weight'} if 'W' in j['train'] else set()
    if 'G' in j['train']:
        for i in (0,1):
            expected={f'core.layers.{i}.messages.{name}.{part}' for name in ops
                      for part in ('source.weight','target.weight','value.weight','attention')}
            require(bool(changes & expected),'inactive layer')
            allowed.update(expected)
    require(names==allowed,'wrong optimizer')
    require(len(r['steps'])==j['updates'],'wrong steps')
    for i,row in enumerate(r['steps'],1):
        require(row['step']==i and set(row['grad'])==set(j['train']),'step/group')
        for x in [row['loss'],row['preclip'],row['movement'],*row['grad'].values()]:
            require(math.isfinite(x) and x>0,'nonpositive/nonfinite trace')
        parts={k for k in ['query_CE','annotation_CE'] if j[k]}
        require(parts=={k for k in row if k.endswith('_CE')},'wrong loss')
        require(math.isclose(row['loss'],sum(j[k]*row[k] for k in parts),rel_tol=2e-7),'wrong loss weight')
    require(set(r['files'])=={'predictions.npz','delta_state.pt'},'missing artifacts')

def lock(root,which=None):
    out={}
    for j in jobs():
        if which is not None and j['key']!=which:continue
        d=root/j['key']/j['arm']
        r=json.loads((d/'receipt.json').read_text())
        validate(r,j)
        for f,h in r['files'].items():require(sha(d/f)==h,'artifact substitution')
        out[j['id']]=sha(d/'receipt.json')
    require(len(out)==(8 if which else 48),'incomplete batch')
    return out
