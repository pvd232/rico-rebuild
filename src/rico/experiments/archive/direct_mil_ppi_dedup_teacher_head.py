"""Keep one common identity; isolate the teacher's biological conditioning head."""
from __future__ import annotations
import argparse,gc,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from rico.experiments.archive import direct_mil_ppi_dedup_heads as h
from rico.experiments.archive import direct_mil_ppi_dedup_sequence as coordinate
d,c,s=h.d,h.c,h.s
MODES=('residual1_learned_similarity','residual4_core_similarity','residual1_basis_learned')
BASE_TEACHER=c.base.PrivilegedTeacher
ORIGINAL_BUILD=h.build_identities
REFERENCE_RUN='36367284609'
REFERENCE_REV='f2d321fc9f5a8fedcf51cdcd090817b267f18fcd1defb9c1c935b765cc7ce264'


class CoreTeacher(BASE_TEACHER):
    def __init__(self,identity_dim,latent_dim):
        super().__init__(64,latent_dim);self.common_input_width=identity_dim
    def forward(self,identity,*args,**kwargs):
        return super().forward(identity[:,:64].contiguous(),*args,**kwargs)


def build_identities(out,write=True):
    result=ORIGINAL_BUILD(out,write)
    if write:
        registry=c.panel.read_json(out/'source_registry.json')
        for mode in MODES:
            p=out/'identities'/mode/'metadata.json';m=c.panel.read_json(p)
            m['teacher_initialization']='Original64 query and complete original cell tower, unchanged random initialization.'
            m['teacher_head']='Fixed [I64,0] projection from the common176, then learned teacher query. Student sees full176; similarity is its explicitly defined fixed/learned head. No separate prior source or different Family version.'
            if 'basis' in mode:m['student_initialization']='Verified affine reparameterization preserving the seeded random initial function on [cleanFamily64,physicalPPI112]; no old trained parameters.'
            c.write(p,m);registry['variants'][mode]=m
        c.write(out/'source_registry.json',registry)
    return result


def prepare(args):
    h.prepare(args)
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    provider=GcsProvider(args.out,s.a.BUCKET);snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=REFERENCE_REV)
    manifest={v.path:v for v in provider.list_files(snap)};records=[]
    for name in ('teacher.pt','keys.npz'):
        item=manifest[f'experiments/direct_mil_press_graph/{REFERENCE_RUN}/teachers/physical_family64/{name}'];dst=args.out/'physical_teacher_reference'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        provider.fetch_to_path(provider.file_ref(snap,item.path),item,dst);assert c.base.sha(dst)==item.sha256
        records.append({'path':str(dst.relative_to(args.out)),'sha256':item.sha256,'bytes':item.bytes,'source':item.path})
    c.write(args.out/'teacher_reference_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':records})
    p=c.panel.read_json(args.out/'protocol.json');p.update(previous_probe_run='36368494964',previous_probe_viper='0596def31212544e8a44c554bc948c4168a4b7e345af15fa729d4b2c1c94cf52',
        sole_change_vs_same_named_previous_arms='Teacher biological conditioning projects common176 to predictive64. Same-named first two arms match run36368494964; basis arm matches run36369314698. Identical student initialization/training and similarity recipe within each comparison.',
        teacher_common_input='Identical common176 producer as student and similarity; explicit fixed [I64,0] conditioning head. Not a separate Family version.',
        teacher_rebuild_check='Fresh FIT training must exactly reproduce the independently saved physical_family64 teacher parameters and keys from first screen.',
        initialization='Unchanged seeded student and original64 teacher query/cell tower. No new learned teacher columns or trained legacy initialization.')
    c.write(args.out/'protocol.json',p)


def train_teacher(out,mode):
    folder=out/'teachers'/mode;folder.mkdir(parents=True);ident=c.load(out/'identities'/mode/'identity.npz')
    response=c.load(out/'parent/fixed/response_targets.npz');inp=c.load(out/'parent/archive/36304741914/teacher_inputs.npz');f=response['current_fit']
    bundle=SimpleNamespace(identity={'fit':ident['identity_fit']},bags_fit=inp['old_bags'],masks_fit=inp['masks'],coeff={'fit':f},coefficient_mean=f.mean(0,keepdims=True),coefficient_std=np.maximum(f.std(0,keepdims=True),1e-6),decoder=response['decoder_current'],matched_fit=response['matched_current_fit'])
    captured={};old_epochs=c.base.TEACHER_EPOCHS
    class Observed(CoreTeacher):
        def __init__(self,identity_dim,latent_dim):super().__init__(identity_dim,latent_dim);self.observed_epoch=0;self.capture_pending=False
        def train(self,mode=True):
            result=super().train(mode)
            if mode:self.observed_epoch+=1;self.capture_pending=True
            elif getattr(self,'capture_pending',False):
                self.capture_pending=False
                if self.observed_epoch==25:captured['state']={k:v.detach().cpu().clone() for k,v in self.state_dict().items()}
            return result
    c.base.PrivilegedTeacher=Observed;c.base.TEACHER_EPOCHS=25
    try:_,_,metadata=c.base.teacher_bank(bundle,torch.device('cuda'))
    finally:c.base.PrivilegedTeacher=CoreTeacher;c.base.TEACHER_EPOCHS=old_epochs
    reference=torch.load(out/'physical_teacher_reference/teacher.pt',map_location='cpu',weights_only=False)['state_dict']
    for k,v in reference.items():torch.testing.assert_close(captured['state'][k],v,rtol=0,atol=0)
    torch.save({'state_dict':captured['state'],'epoch':25,'identity_width':176,'teacher_conditioning_width':64,'teacher_class':'CoreTeacher, fixed common176[:,:64] then original PrivilegedTeacher64'},folder/'teacher.pt')
    model=CoreTeacher(176,128).cuda();model.load_state_dict(captured['state']);model.eval()
    keys,_=c.tp.teacher_forward(model,{'family_fit':ident['identity_fit']},{'bags':inp['old_bags'],'masks':inp['masks']})
    np.testing.assert_array_equal(keys,c.load(out/'physical_teacher_reference/keys.npz')['keys'])
    c.save(folder/'keys.npz',keys=keys);c.save(folder/'query.npz',common_identity=ident['identity_fit'],conditioning_identity=ident['identity_fit'][:,:64])
    c.write(folder/'metadata.json',{'identity_width':176,'teacher_conditioning_width':64,'epoch':25,'teacher_training_metadata':metadata,'common_identity_sha256':s.array_sha(ident['identity_fit']),'checkpoint_sha256':c.base.sha(folder/'teacher.pt'),'keys_sha256':c.base.sha(folder/'keys.npz'),'fresh_FIT_training_exactly_matches_first_screen_teacher':True,'maximum_parameter_error':0.,'maximum_key_error':0.})
    print('CORE_TEACHER_EXACT',mode,flush=True);del model;gc.collect();torch.cuda.empty_cache()


def verify(args):
    h.verify(args);p=c.panel.read_json(args.out/'runner_verification.json');p['scope']='Common176 -> explicit teacher conditioning projection64 -> freshly trained teacher, and all9 student/similarity-head predictions, exact replay. Teacher also matches first-screen physical_family64 exactly.';c.write(args.out/'runner_verification.json',p)


def install():
    h.MODES=MODES;h.install();d.build_identities=build_identities;d.train_teacher=train_teacher;c.base.PrivilegedTeacher=CoreTeacher
    d.data=coordinate.data;h.data=coordinate.data;d.initialize=coordinate.initialize;h.initialize=coordinate.initialize


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    c.base.seed_all(d.SEED);install();{'prepare':prepare,'train':h.train,'evaluate':d.evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
