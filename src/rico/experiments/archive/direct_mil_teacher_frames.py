"""Test whether arbitrary response/identity coordinate frames explain teacher drift."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_teacher_closure as c
PARENT=c.gap.ROOT/'36303982311-1'
SPECS={'unaligned':(0,0),'identity_frame':(1,0),'response_frame':(0,1),'both_frames':(1,1)}
ORIGINAL_BUNDLE=c.teacher_bundle

def prepare(args):
    args.out.mkdir(parents=True,exist_ok=False);m=c.panel.read_json(PARENT/'input_manifest.json');expected={**m['protocol']['inputs'],**m['files_sha256']}
    for n in ('family.npz','response_targets.npz','response64_bags.npz','old_response64_bags.npz','teacher_inputs.npz'):
        assert c.base.sha(PARENT/n)==expected[n];os.link(PARENT/n,args.out/n)
    shutil.copytree(PARENT/'labels',args.out/'labels',copy_function=os.link)
    shutil.copytree(c.ARCHIVE/'teachers/25',args.out/'teachers/unaligned',copy_function=os.link)
    x=c.load(args.out/'teacher_inputs.npz');report={};transforms={}
    for name,new,old in [('identity',x['identity_new'],x['identity_old']),('response',x['new_bags'][x['masks']],x['old_bags'][x['masks']])]:
        u,_,vh=np.linalg.svd(new.astype(np.float64).T@old.astype(np.float64),full_matrices=False);rotation=(u@vh).astype(np.float32);transforms[name]=rotation
        aligned=new@rotation
        report[name]={'rows':len(new),'orthogonality_max_error':float(abs(rotation.T@rotation-np.eye(64)).max()),
            'RMS_unaligned':float(np.sqrt(np.mean((new-old)**2))),'RMS_aligned':float(np.sqrt(np.mean((aligned-old)**2))),
            'relative_RMS_aligned':float(np.sqrt(np.mean((aligned-old)**2)/np.mean(old**2)))}
    c.save(args.out/'frame_transforms.npz',**transforms);c.write(args.out/'frame_geometry.json',report)
    c.write(args.out/'protocol.json',{'variants':SPECS,'definition':'FIT-only orthogonal Procrustes aligns new input axes to original axes; retains every new input and preserves within-new-input dot products/norms',
        'response_alignment_rows':'same archived old FIT cells projected in both bases; application uses restored FIT cells',
        'fixed':'restored FIT teacher cells, rebuilt teacher targets/decoder/gene targets, teacher25 seed123460; rebuilt student inputs/donors/targets, student16 seeds123460/1/2; controls closed',
        'selection':'mean TUNE; predictions frozen before HOLD','FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_freeze':False,
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})

def bundle(args,spec):
    b=ORIGINAL_BUNDLE(args,(1,1,1));restored=c.load(args.out/'response64_bags.npz');rot=c.load(args.out/'frame_transforms.npz')
    b.bags_fit=restored['bags'];b.masks_fit=restored['masks']
    if spec[0]:b.identity={'fit':(b.identity['fit']@rot['identity']).astype(np.float32)}
    if spec[1]:b.bags_fit=(b.bags_fit@rot['response']).astype(np.float32)
    return b

def teachers(args):
    c.teacher_bundle=bundle
    for name,spec in SPECS.items():
        if name!='unaligned':c.train_one(args,name,spec)

def students(args):c.SPECS=SPECS;c.students(args)
def evaluate(args):c.SPECS=SPECS;c.evaluate(args)
def verify(args):c.SPECS=SPECS;c.teacher_bundle=bundle;c.verify(args)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','teachers','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();c.a.readout.guard();globals()[args.phase](args)
if __name__=='__main__':main()
