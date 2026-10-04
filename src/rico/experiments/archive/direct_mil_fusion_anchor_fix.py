"""One corrective arm: anchor drift to the actual initialized PPI-only metric."""
from __future__ import annotations
import argparse,os,shutil
from pathlib import Path
import torch
from rico.experiments.archive import direct_mil_fusion_boundary as b
z,c,d=b.z,b.c,b.d
PARENT=d.EXP/'direct_mil_fusion_closeout/36358010046-1'
LABEL='aligned_diagonal_ppi_only_correct_anchor'


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json')
    assert cloud['all_cloud_files_verified']
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    for name in ('inputs','teacher'):shutil.copytree(PARENT/name,args.out/name)
    c.write(args.out/'protocol.json',{
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':cloud['snapshot'],'correction':'Cosine drift anchor uses initial masked PPI-only metric, not the unmasked fusion+PPI base.',
        'exact_changed_component':'FIT metric anchor target only; all prior results retained as executed',
        'training':'Same canonical seed123460,16epochs,student and diagonal similarity head; frozen fusion and common-identity teacher',
        'selection':'Single corrective arm, no sweep or further tuning',
        'source_identifier_corrections_pending':True,'FIT_used_for_fitting':True,
        'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,
        'HOLD_response_truth_access_before_prediction_freeze':False})


def train(args):
    d.b.guard();truth={sp:c.load(z.R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')}
    original=z.SimilarityHead
    def factory(scale):
        head=original(1.).cuda()
        with torch.no_grad():head.metric.weight[:256].zero_()
        head.anchor_metric=head.metric.weight.detach().clone()
        mask=torch.eye(288,device='cuda')
        head.metric.weight.register_hook(lambda grad:grad*mask)
        data=z.make_data(args.out,head)
        with torch.no_grad():
            _,anchor=z.metric_terms(head,data['legacy'],z.neighbor_targets(truth))
        assert abs(float(anchor))<1e-6
        torch.save(head.anchor_metric.cpu(),args.out/'initial_anchor_metric.pt')
        c.write(args.out/'anchor_checks.json',{'initial_FIT_anchor':float(anchor),
            'anchor_sha256':c.base.sha(args.out/'initial_anchor_metric.pt'),
            'fixed_initial_target':True,'zero_fusion_rows':256,'PPI_identity_rows':32})
        return head
    try:
        z.SimilarityHead=factory
        model,head,data,history=z.train_student(args.out,'shared_metric',1.,truth)
    finally:z.SimilarityHead=original
    row=b.record(args,model,head,data,LABEL,truth,history,False)
    row['changed_components']=['FIT_similarity_drift_anchor_target_from_unmasked_to_initial_masked_metric']
    row['anchor_sha256']=c.base.sha(args.out/'initial_anchor_metric.pt')
    c.write(args.out/'tune_records.json',[row])
    c.write(args.out/'tune_freeze.json',{'selected':LABEL,'TUNE':{LABEL:row['tune_PD']},
        'HOLD_truth_opened_for_new_arms':False,'prediction_hashes':{row['arm']:row['hold_prediction_sha256']}})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'))
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':z.it.norm.evaluate(args)
    elif args.phase=='verify':b.verify(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
