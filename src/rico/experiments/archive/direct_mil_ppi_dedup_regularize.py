"""Final matched similarity-head regularization, with a frozen-root ensemble control."""
from __future__ import annotations
import argparse,gc,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_ppi_dedup_confirm as p
h,d,c,s,coordinate=p.h,p.d,p.c,p.s,p.coordinate
REGS={'fixed_basis_learned':None,'strong_basis_learned':1.}
INITIALIZE=coordinate.initialize


def initialize(width,seed):
    model=INITIALIZE(width,seed);strength=REGS[h.ACTIVE_MODE];model.anchor_strength=0. if strength is None else strength
    if strength is None:model.metric.weight.requires_grad_(False)
    return model


def anchor_loss(self):return self.anchor_strength*(self.metric.weight-self.metric_origin).square().sum()/64


def root_average(out,save=False):
    decoder=c.load(out/'parent/fixed/decoder.npz')['decoder'];shifts=c.load(out/'parent/fixed/shifts.npz');pred={}
    for split in d.SPLITS:
        zz=[c.load(out/'root_ensemble'/f's{seed}'/(split+'.npz')) for seed in p.SEEDS]
        for z in zz:np.testing.assert_array_equal(z['perts'],zz[0]['perts'])
        z={'perts':zz[0]['perts'],'coefficients':np.stack([x['coefficients'] for x in zz]).mean(0),'coefficients_q_only':np.stack([x['coefficients_q_only'] for x in zz]).mean(0)}
        if split!='fit':z.update(gene_delta=np.asarray(z['coefficients']@decoder.T+shifts[split],np.float32),gene_delta_q_only=np.asarray(z['coefficients_q_only']@decoder.T+shifts[split],np.float32))
        pred[split]=z
        if save:
            dest=out/'root_ensemble/mean';dest.mkdir(exist_ok=True);c.save(dest/(split+'.npz'),**z)
    return pred


def restore_root_predictions(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    snap=GcsStageResultSnapshotRef(kind='gcs',bucket=s.a.BUCKET,prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=d.ROOT_REV)
    provider=GcsProvider(out,s.a.BUCKET);manifest={v.path:v for v in provider.list_files(snap)};prefix=f'experiments/direct_mil_press_graph/{d.ROOT_RUN}/'
    for n in ('fixed/decoder.npz','fixed/shifts.npz','fixed/response_targets.npz','labels/tune.npz','labels/hold.npz'):assert c.base.sha(out/'parent'/n)==manifest[prefix+'parent/'+n].sha256
    def one(pair):
        seed,split=pair;item=manifest[prefix+f'arms/e20_t20_f4_s{seed}/{split}.npz'];dst=out/'root_ensemble'/f's{seed}'/(split+'.npz');dst.parent.mkdir(parents=True,exist_ok=True)
        provider.fetch_to_path(provider.file_ref(snap,item.path),item,dst);assert c.base.sha(dst)==item.sha256
        return {'path':str(dst.relative_to(out)),'source':item.path,'sha256':item.sha256,'bytes':item.bytes}
    with ThreadPoolExecutor(max_workers=6) as pool:receipts=list(pool.map(one,[(seed,split) for seed in p.SEEDS for split in d.SPLITS]))
    c.write(out/'root_ensemble_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':receipts,'same_decoder_shifts_targets_and_truth_hashes_as_dedup_run':True})
    root_average(out,True)


def prepare(args):
    p.prepare(args);restore_root_predictions(args.out)
    protocol=c.panel.read_json(args.out/'protocol.json');protocol.update(regularization_arms=REGS,prior_anchor=.1,
        intervention='Same common176, full176 teacher, corrected initial student function, original optimizer and scorer. Freeze similarity [I64,0] or increase its anchor from0.1 to1.0.',
        same_canonical_recipe_exact_retraining_gate=False,training_gate_scope='Frozen parent predictions replay exactly. New training intentionally changes similarity regularization, so parameter equality to prior trained models is not expected.',
        checkpoint_refinement='Same14/16/18 curve for both interventions; scorer remains alignedT0.2/family4.',
        root_ensemble_control='Equal-weight average of all3 frozen root coefficient predictions, with identical decoder/shift and truth hashes. No root retraining.')
    c.write(args.out/'protocol.json',protocol)


def train(args):
    s.a.b.guard();rows=[]
    for label in REGS:
        for seed in p.SEEDS:
            ctx=p.data(args.out,label);model=initialize(176,seed);opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=c.base.LR,weight_decay=c.base.WD,fused=True);gen=torch.Generator(device='cuda').manual_seed(seed+29);history=[]
            for epoch in range(1,max(p.EPOCHS)+1):
                model.train();order=torch.randperm(d.NF,generator=gen,device='cuda')
                for start in range(0,d.NF,c.base.BATCH):
                    loss=c.a.learning.terms(model,ctx,'fit',{},order[start:start+c.base.BATCH])[0]+model.anchor_loss();assert torch.isfinite(loss)
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);opt.step()
                model.eval()
                with torch.no_grad():history.append({'epoch':epoch,'similarity_anchor_loss':float(model.anchor_loss()),**{v:c.pop.numeric_terms(c.a.learning.terms(model,ctx,v,{})) for v in ('fit','tune')}})
                if epoch in p.EPOCHS:
                    dest=p.checkpoint(args.out,label,seed,epoch);dest.parent.mkdir(parents=True)
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'seed':seed,'epoch':epoch,'mode':label,'input_width':176,'similarity_anchor_strength':REGS[label]},dest)
                    row=p.record(args,model,ctx,label,seed,epoch,.2,4.,history);row.update(similarity_head='fixed [I64,0]' if REGS[label] is None else 'learned anchored176->64',similarity_anchor_strength=REGS[label],changed_components=['similarity_head_regularization_vs_full_basis_learned'])
                    c.write(args.out/'arms'/row['arm']/'metrics_before_HOLD.json',row);rows.append(row)
            c.write(args.out/'metrics_before_HOLD.json',rows);del model,opt,ctx;gc.collect();torch.cuda.empty_cache()
    rows+=p.record_ensembles(args,rows);c.write(args.out/'metrics_before_HOLD.json',rows)
    c.write(args.out/'prediction_freeze.json',{'all_predictions_frozen':True,'HOLD_truth_opened_for_new_predictions':False,'HOLD_development_selection_authorized':True,'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows},'root_ensemble_HOLD_hash':c.base.sha(args.out/'root_ensemble/mean/hold.npz')})


def root_metrics(out):
    ctx=s.data(out);pred=root_average(out);truth={v:c.load(out/'parent/labels'/(v+'.npz')) for v in ('tune','hold')};pin=c.panel.read_json(out/'root_candidate.json');individual=[]
    for seed in p.SEEDS:
        row={'seed':seed}
        for split in ('tune','hold'):
            a=c.load(out/'root_ensemble'/f's{seed}'/(split+'.npz'));score=float(c.panel.pearson_delta(a['gene_delta'],truth[split]['gene_delta']));assert abs(score-pin['per_seed'][str(seed)][split.upper()+'_PD'])<1e-12;row[split.upper()]=score
        individual.append(row)
    diagnostics={};alignments={};collapse={}
    for split in d.SPLITS:
        weights=[];contributions={}
        for seed in p.SEEDS:
            a=c.load(out/'root_ensemble'/f's{seed}'/(split+'.npz'));f=c.load(out/'root_ensemble'/f's{seed}'/'fit.npz');q=torch.as_tensor(a['student_query'],device='cuda');x=torch.as_tensor(a['identity_z'],device='cuda');xf=torch.as_tensor(f['identity_z'],device='cuda')
            response=F.normalize(q,dim=1)@ctx['keys'].T/.2;family=4.*(F.normalize(x,dim=1)@F.normalize(xf,dim=1).T);logits=response+family
            if split=='fit':
                logits.fill_diagonal_(-torch.inf);alignments[str(seed)]=float(F.cosine_similarity(q,ctx['keys'],dim=1).mean());collapse[str(seed)]={}
                for name,value in (('student_query',q),('identity_z',x)):
                    unit=F.normalize(value,dim=1);energy=torch.linalg.svdvals(value-value.mean(0)).square();n=len(unit)
                    collapse[str(seed)][name]={'dimension':value.shape[1],'centered_stable_rank':float(energy.sum()/energy.max().clamp_min(1e-12)),'pairwise_cosine_mean':float((unit.sum(0).square().sum()-n)/(n*(n-1)))}
            w=logits.softmax(1);weights.append(w);contributions[str(seed)]={k:v for k,v in c.a.frozen.retrieval_stats(w,family,response,split).items() if 'logit' in k}
        w=torch.stack(weights).mean(0);entropy=-(w*w.clamp_min(1e-30).log()).sum(1)
        diagnostics[split]={'mean_entropy':float(entropy.mean()),'mean_effective_donors_entropy':float(entropy.exp().mean()),'mean_effective_donors_simpson':float((1/w.square().sum(1)).mean()),'mean_top1_mass':float(w.max(1).values.mean()),'mean_top10_mass':float(w.topk(10,dim=1).values.sum(1).mean()),'member_logit_contributions':contributions}
    pd=float(c.panel.pearson_delta(pred['hold']['gene_delta'],truth['hold']['gene_delta']))
    return {'arm':'frozen_root_equal3seed_ensemble','PPI_deduplicated':False,'retrained':False,'tune_PD':float(c.panel.pearson_delta(pred['tune']['gene_delta'],truth['tune']['gene_delta'])),'step02_hold_PD':pd,'step03_hold_PD':pd,'query_only_hold_PD':float(c.panel.pearson_delta(pred['hold']['gene_delta_q_only'],truth['hold']['gene_delta'])),'individual_root_scores_exact':individual,
        'coefficient_row_correlation':{v:float(c.panel.pearson_rows(pred[v]['coefficients'],ctx['targets'][v].cpu().numpy()).mean()) for v in ('fit','tune')},'teacher_alignment_fit':alignments,'teacher_alignment_tune':None,'collapse':{'members':collapse},'retrieval':diagnostics,
        'hold_prediction_sha256':c.base.sha(out/'root_ensemble/mean/hold.npz'),'source_receipts':c.panel.read_json(out/'root_ensemble_receipts.json'),'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'legality':{'FIT_used_for_original_parameter_fitting':True,'no_new_parameter_fitting':True,'FIT_plus_TUNE_refit':False,'HOLD_used_for_parameter_fitting':False,'HOLD_is_independent_test':False}}


def evaluate(args):
    p.evaluate(args);root=root_metrics(args.out);c.write(args.out/'root_ensemble_result.json',root)
    summary=c.panel.read_json(args.out/'summary.json');summary['frozen_root_ensemble_HOLD']=root['step03_hold_PD'];summary['frozen_root_ensemble_TUNE']=root['tune_PD'];c.write(args.out/'summary.json',summary)
    print('ROOT_ENSEMBLE',root['tune_PD'],root['step03_hold_PD'],flush=True)


def verify(args):
    p.verify(args);pred=root_average(args.out)
    for split in d.SPLITS:
        for k,x in c.load(args.out/'root_ensemble/mean'/(split+'.npz')).items():np.testing.assert_array_equal(pred[split][k],x)
    z=c.panel.read_json(args.out/'runner_verification.json');z['scope']='Exact common identity and frozen teachers; all18 regularization-arm predictions,6 equal-weight ensembles and frozen-root equal-weight ensemble replay exactly. Original root individual scores also reproduce exactly.';c.write(args.out/'runner_verification.json',z)


def install():
    template=dict(p.SPECS['full_basis_learned']);p.SPECS={label:dict(template) for label in REGS};p.GRID=((.2,4.),);coordinate.initialize=initialize;h.Student.anchor_loss=anchor_loss;p.install()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','train','evaluate','verify'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    c.base.seed_all(d.SEED);install();{'prepare':prepare,'train':train,'evaluate':evaluate,'verify':verify}[args.phase](args)
if __name__=='__main__':main()
