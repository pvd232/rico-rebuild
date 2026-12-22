"""Run in the pinned RICO environment. Training and scoring use separate plans."""
import hashlib, shutil, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
from fractions import Fraction
from viper import execution, metrics, publication, ontology, bundles
from viper.authoring import stage, input, plan
from viper.stages import StageContext,build,diagnostic
from viper.config import BuildConfig,DiagnosticConfig
from viper.roles import DataRole
from viper.outputs import output
from viper.runtime import CUDAComputeSpec
from controls import lock,require,sha
from plan import PROTOCOL,HERE,P
from panel import matrix,replay
from comparisons import endpoints
from verify_panel import recompute
from verified_metrics import exact_mean,paired_gain
from precheck import check_workspace

import torch._dynamo
import worker
from loaders import read_json,read_bytes

from contextlib import contextmanager

@contextmanager
def scratch():
    # dir_fd-relative cleanup reports ambiguous filenames to the stage observer.
    # Walk the private stage tree with absolute paths and never follow links.
    root=Path(tempfile.mkdtemp()).resolve()
    try:
        yield root
    finally:
        for path in sorted(root.rglob('*'),reverse=True):
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                path.rmdir()
        root.rmdir()

def stage_file(value, path):
    with value.open() as src, path.open('xb') as dst:
        shutil.copyfileobj(src,dst,1024*1024)
    return path

def unpack(path,dest):
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist())==len(set(z.namelist())),'duplicate ZIP member')
        for name in z.namelist():
            require('..' not in Path(name).parts and not Path(name).is_absolute()
                    and '\\' not in name,'unsafe path')
            require(not (dest/name).is_file(),'duplicate staged file')
        z.extractall(dest)

def save_tree(folder,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dst,'x',allowZip64=True) as z:
        for path in sorted(folder.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(folder))

def declaration():
    return input('design',path='protocol.json',data_role=DataRole.TRAIN)

def check_design(context):
    require(hashlib.sha256(context.input_file('design').read_bytes()).hexdigest()==PROTOCOL,'protocol mismatch')

@build(config=BuildConfig)
def train_batch(context:StageContext[BuildConfig])->None:
    """A separate process per generated trainer. The FIT bank stays on its GPU."""
    check_design(context)
    pin=read_json(context.input_file('contract'))
    key=pin['key']
    require(key in P['checkpoints'] and pin['protocol']==PROTOCOL,'wrong batch')
    with scratch() as folder:
        root=Path(folder)/'fit'
        packet=stage_file(context.input_file('fit_package'),Path(folder)/'fit.zip')
        require(sha(packet)==pin['fit_sha256'],'unreviewed input package')
        unpack(packet,root)
        packet.unlink()
        require(not (root/'output').exists(),'precomputed outputs')
        from unittest.mock import patch
        require(__debug__,'assertions disabled')
        env=dict(P=str(root/'common'),R=str(root/'common'),D=str(root/'common'),
                 J=str(root),WEIGHT_ARM=key.split('_')[0],MIL_ARM='mask256',
                 MPLCONFIGDIR=str(root/'common/mpl'),BAMI_FACTOR='a' if key.startswith('both_') else 'b')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8',':16:8'),'cuBLAS config')
        require(not any(n in sys.modules for n in ['rico','arm']),'trainer already loaded')
        paths=list(map(str,[root/key/'lib',root,root/'common',root/'common/src']))
        with patch.dict(os.environ,env),patch.object(sys,'path',[*paths,*sys.path]):
            # The archived RICO library is specific to this key. Each stage has a new interpreter.
            run=worker.run
            import rico,arm
            for lib in (rico,arm):
                require(all(Path(x).resolve().is_relative_to(root) for x in lib.__path__),'foreign trainer')
            run(key,list(P['arms']),root)
        lock(root/'output',key)
        save_tree(root/'output',context.outputs['batch'])

@build(config=BuildConfig)
def seal(context:StageContext[BuildConfig])->None:
    check_design(context)
    with scratch() as d:
        root=Path(d)/'results'
        for key in P['checkpoints']:
            path=stage_file(context.input_file(key),Path(d)/'batch.zip')
            unpack(path,root)
            path.unlink()
            lock(root,key)
        (root/'locked.json').write_text(json.dumps(lock(root),sort_keys=True))
        save_tree(root,context.outputs['sealed'])

@diagnostic(config=DiagnosticConfig)
def score(context:StageContext[DiagnosticConfig])->None:
    check_design(context)
    with scratch() as d:
        tmp=Path(d);root=tmp/'locked'
        archive=stage_file(context.input_file('sealed'),tmp/'sealed.zip')
        unpack(archive,root)
        archive.unlink()
        binding=lock(root)
        require(binding==read_json(root/'locked.json'),'broken seal')
        target=stage_file(context.input_file('truth'),tmp/'labels.npz')
        split=next((s for s,h in P['truth_sha256'].items() if sha(target)==h),None)
        require(split is not None,'unknown labels')
        names,s=matrix(root,target,split,tmp)
        ref={}
        for i,(key,args) in enumerate(endpoints(names,split,s),1):
            fn=exact_mean if len(args)==2 else paired_gain
            result=context.evaluate(fn,*map(Fraction,args),step=i,require_certified=True)
            require(key not in ref,'duplicate endpoint')
            ref[key]=[fn.__name__,result.ref.digest]
        require(len(ref)==163*(3 if split=='hold' else 1),'missing endpoint')
        record=dict(split=split,protocol=PROTOCOL,jobs=binding,
                    truth=sha(target),ids=names,bins=sha(tmp/'bins.txt'),metrics=ref)
        path=context.outputs['report']
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(record,indent=2,sort_keys=True))
        context.outputs['bins'].parent.mkdir(parents=True,exist_ok=True)
        context.outputs['bins'].write_bytes((tmp/'bins.txt').read_bytes())

def verified(run,dest):
    manifest=execution.export(run.path,Path(dest))
    bundles.verify(manifest.bundle_path,expected_manifest_sha256=manifest.manifest_sha256)
    return manifest.manifest_sha256

def train_one(packet,contract,dest):
    """Launch only from the audited, isolated FIT host."""
    check_workspace()
    require(not Path(contract).is_absolute() and '..' not in Path(contract).parts,'contract path')
    contract_hash=subprocess.check_output(['git','rev-parse','HEAD:'+str(contract)],text=True,cwd=HERE).strip()
    require(contract_hash==subprocess.check_output(['git','hash-object',str(contract)],text=True,cwd=HERE).strip(),'uncommitted FIT contract')
    pin=read_json(Path(contract))
    require(pin['key'] in P['checkpoints'],'unknown batch key')
    st=stage(train_batch,stage_id='train_batch',file_access='declared',
             inputs=(declaration(),input('fit_package',path=packet,data_role=DataRole.TRAIN),
                     input('contract',path=contract,data_role=DataRole.TRAIN)),
             outputs={'batch':output(relative_path='batch.zip',loader=read_bytes,data_role=DataRole.TRAIN)})
    run=execution.run(plan(stage=st,seed=int(pin['key'].split('_')[1]),framework='torch',
                      compute=CUDAComputeSpec(model='NVIDIA L4',count=1)))
    return run.outputs['batch'],verified(run,dest)

def freeze(batches,dest):
    check_workspace()
    require(set(batches)==set(P['checkpoints']),'six unique batch producers required')
    st=stage(seal,stage_id='seal',file_access='declared',inputs=(declaration(),*(input(k,source=batches[k]) for k in P['checkpoints'])),
             outputs={'sealed':output(relative_path='sealed.zip',loader=read_bytes,data_role=DataRole.TRAIN)})
    run=execution.run(plan(stage=st,seed=1221))
    return run.outputs['sealed'],verified(run,dest)

def evaluate(sealed,truth,dest):
    check_workspace()
    st=stage(score,stage_id='score',file_access='declared',
        inputs=(declaration(),input('sealed',source=sealed),input('truth',path=truth,data_role=DataRole.BENCHMARK)),
        outputs={'report':output(relative_path='report.json',loader=read_json,data_role=DataRole.BENCHMARK),
                 'bins':output(relative_path='bins.txt',loader=read_bytes,data_role=DataRole.BENCHMARK)},
        computations=(metrics.measure(exact_mean),metrics.measure(paired_gain)))
    run=execution.run(plan(stage=st,seed=1221,output='report'))
    record=json.loads(run.output.read_text())
    # The declared-file stage cannot spawn Lean. The independent verifier reopens
    # the original artifacts after the stage and blocks release on any mismatch.
    with scratch() as d:
        tmp=Path(d); root=tmp/'locked'
        archive=stage_file(sealed,tmp/'sealed.zip')
        unpack(archive,root)
        require(lock(root)==record['jobs']==read_json(root/'locked.json'),'changed input')
        require(record['protocol']==PROTOCOL,'source mismatch')
        split=record['split']
        require(sha(truth)==record['truth']==P['truth_sha256'][split],'target mismatch')
        names,s=matrix(root,truth,split,tmp)
        bins=tmp/'bins.txt'
        require(record['ids']==names and record['bins']==sha(bins),'row binding')
        require(run.outputs['bins'].read_bytes()==bins.read_bytes(),'different replay bins')
        replay(tmp/'rows.bin',bins,48*len(names))
        expected=dict(recompute(names,split,bins.read_bytes()))
        require(set(expected)==set(record['metrics']),'wrong endpoint set')
    fns={fn.__name__:fn for fn in [exact_mean,paired_gain]}
    seen=set()
    for key,(symbol,digest) in record['metrics'].items():
        require(digest not in seen,'duplicate metric occurrence')
        seen.add(digest)
        value=metrics.load(ontology.ArtifactRef(digest=digest))
        fn=fns[symbol]
        require(value.exact('value')==expected[key],'result substitution')
        publication.verify_result(computation=fn,result=value)
    return run.outputs['report'],verified(run,dest)
