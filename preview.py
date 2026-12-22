"""Exploratory scoring of receipt-complete arms, independent of the final seal."""
import json, hashlib, io, time, zipfile, tempfile, sys, subprocess
from fractions import Fraction
from pathlib import Path
import numpy as np
from viper import execution,metrics,ontology,publication,bundles
from viper.authoring import plan,input,stage
from viper.config import DiagnosticConfig
from viper.stages import diagnostic,StageContext
from viper.roles import DataRole
from viper.outputs import output
from plan import jobs,P,PROTOCOL
from controls import validate,require,sha
from panel import as32,align,bin_score,UNIT,replay
from comparisons import panels,PAIRS
from verified_metrics import exact_mean,paired_gain
from loaders import read_json

def digest(raw):return hashlib.sha256(raw).hexdigest()

def compute(read,rows=None,bins=None):
    raw=read('packet')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        keys={n.split('/')[0] for n in z.namelist()}
        require(len(keys)==1 and len(z.namelist())==len(set(z.namelist())),'ambiguous packet')
        key=keys.pop()
        selected=[j for j in jobs() if j['key']==key and key+'/'+j['arm']+'/receipt.json' in z.namelist()]
        require(len(selected)>=2 and len(z.namelist())==len(selected)*3,'incomplete arm')
        by={}
        for j in selected:
            arm=j['arm']
            folder=key+'/'+arm+'/'
            r=json.loads(z.read(folder+'receipt.json'))
            validate(r,j)
            for f,h in r['files'].items():require(digest(z.read(folder+f))==h,'packet changed')
            with np.load(io.BytesIO(z.read(folder+'predictions.npz')),allow_pickle=False) as p:
                by[arm]={k:p[k] for k in ('hold','hold_names','tune','tune_names')}
    for split in ['hold','tune']:
        truth=read(split)
        require(digest(truth)==P['truth_sha256'][split],'wrong labels')
        with np.load(io.BytesIO(truth),allow_pickle=False) as data:
            names=data['perts'].tolist()
            y=as32(data['historical'])
        require(y.shape==(P[split],5000),'wrong shape')
        values={}
        for arm,pred in by.items():
            x=as32(pred[split])[align(pred[split+'_names'].tolist(),names)]
            require(x.shape==y.shape,'shape')
            vec=[]
            for a,b in zip(x,y,strict=True):
                q=bin_score(a,b)
                if rows is not None:
                    rows.write(a.tobytes());rows.write(b.tobytes());bins.write(str(q)+'\n')
                vec.append(q)
            values[arm]=np.array(vec,dtype=np.int64)
        for name,mask in panels(names,split):
            prefix=key+'/'+split+'/'+name+'/'
            sums={k:Fraction(int(v[mask].sum()),UNIT) for k,v in values.items()}
            n=Fraction(int(mask.sum()))
            for a,v in sums.items():yield prefix+a,(v,n)
            for a,b in PAIRS+[('W180','R'),('Q','R'),('J','R'),('D','R')]:
                if a in sums and b in sums:yield prefix+a+'-'+b,(sums[a],sums[b],n)

@diagnostic(config=DiagnosticConfig)
def inspect_pair(context:StageContext[DiagnosticConfig])->None:
    get=lambda k:context.input_file(k).read_bytes()
    require(digest(get('design'))==PROTOCOL,'design')
    record={}
    for i,(key,args) in enumerate(compute(get),1):
        fn=exact_mean if len(args)==2 else paired_gain
        result=context.evaluate(fn,*args,step=i,require_certified=True)
        record[key]=result.ref.digest
    path=context.outputs['report']
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(record,sort_keys=True))

def main(key,arms):
    base=Path('../interim')/key
    out=Path('../previews')/(key+'_'+'_'.join(arms))
    out.mkdir(exist_ok=False,parents=True)
    packet=Path('inputs')/(out.name+'.zip')
    packet.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(packet,'w') as z:
        for a in arms:
            for f in ['receipt.json','predictions.npz','delta_state.pt']:
                z.write(base/a/f,key+'/'+a+'/'+f)
    paths={'packet':str(packet),'design':'protocol.json','hold':'labels/hold.npz','tune':'labels/tune.npz'}
    st=stage(inspect_pair,stage_id='inspect_pair',file_access='declared',
        inputs=tuple(input(k,path=v,data_role=DataRole.BENCHMARK if k in ('hold','tune') else DataRole.TRAIN) for k,v in paths.items()),
        outputs={'report':output(relative_path='report.json',loader=read_json,data_role=DataRole.BENCHMARK)},
        computations=(metrics.measure(exact_mean),metrics.measure(paired_gain)))
    print(time.ctime(),'scoring',key,arms,flush=True)
    run=execution.run(plan(stage=st,seed=1221,output='report'))
    print(time.ctime(),run.path,flush=True)
    refs=json.loads(run.output.read_text())
    rows=out/'rows.bin';bins=out/'bins.txt'
    with rows.open('xb') as w,bins.open('x') as b:
        expect=dict(compute(lambda k:Path(paths[k]).read_bytes(),w,b))
    require(set(expect)==set(refs) and len(set(refs.values()))==len(refs),'reference set')
    results={}
    for name,args in expect.items():
        value=metrics.load(ontology.ArtifactRef(digest=refs[name]))
        fn=exact_mean if len(args)==2 else paired_gain
        expected=(args[0]-args[1])/args[2] if len(args)==3 else args[0]/args[1]
        require(value.exact('value')==expected,'metric mismatch')
        publication.verify_result(computation=fn,result=value)
        results[name]={'exact':str(expected),'value':float(expected),'digest':refs[name]}
    print(time.ctime(),'verified metric references',len(results),flush=True)
    replay(rows,bins,len(arms)*(P['hold']+P['tune']))
    rows.unlink()
    bundle=execution.export(run.path,out/'bundle')
    bundles.verify(bundle.bundle_path,expected_manifest_sha256=bundle.manifest_sha256)
    (out/'verified.json').write_text(json.dumps(dict(run=str(run.output.run_id),manifest=bundle.manifest_sha256,packet=sha(packet),protocol=PROTOCOL,results=results),indent=2))
    for name,v in results.items():print(name,v['value'])
if __name__=='__main__': main(sys.argv[1],sys.argv[2:])
