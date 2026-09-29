"""Report fixed-endpoint neighbor routing and semantic counterfactuals."""
from pathlib import Path
import argparse,json,statistics
import summarize_genept_replacement as common

ROOT=Path(__file__).resolve().parents[1]
mean=statistics.mean
read=lambda p:json.loads(p.read_text())
LABELS=dict(reference='Original graph GenePT',no_text='No GenePT',neighbor='GenePT-conditioned neighbor weights')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',default='genept_neighbor_20260928');a=parser.parse_args()
    d=ROOT/'reports'/a.folder
    result,protocol,receipt,logs=common.archive(a.folder)
    receipt.update(status='Verified GenePT neighbor experiment; frozen recipe unchanged',
        factory='rico.experiments.direct_mil_genept_neighbor.make_model',training_entrypoint='rico.experiments.direct_mil_genept_neighbor',
        inference_inputs='Original saved inputs plus neighbor_structures.pt; restore using attach_structure(data,out,load=True)',
        graph_topology='Original spectral-PPI top4/two hops unchanged',new_text_path='Root GenePT64 conditions relative edge weights using existing PPI112 candidate descriptors')
    common.write(d/'receipt.json',receipt)
    summary,pairs=common.compare(result['rows'],protocol['variants'])
    secondary,_=common.compare(result['rows'],protocol['variants'],16)
    s=summary['neighbor'];screen=protocol['teacher_seeds']==[123460,123461]
    qualifies=bool(screen and s['n']==4 and s['mean_HOLD_change']>=.0002 and s['HOLD_wins']>=3 and s['worst_HOLD_change']>=-.0001)
    counter=[];routing=[]
    for p in sorted((d/'logs').glob('neighbor_*.json')):
        x=read(p)
        for epoch in (0,16,32):
            z=x['epochs'][epoch]
            for split,c in z['routing_counterfactual'].items():
                counter.append(dict(**x['config'],student_epoch=epoch,split=split,**common.flatten(c)))
            routing.append(dict(**x['config'],student_epoch=epoch,**common.flatten(z['text_and_metric'])))
    cf={}
    for split in ('tune','hold'):
        rr=[r for r in counter if r['student_epoch']==32 and r['split']==split]
        cf[split]={key:mean(r[key] for r in rr) for key in ('PD.correct','PD.zero','PD.shuffled','correct_minus_shuffled','correct_minus_zero','shuffled_prediction_rmse')}
        cf[split]['correct_vs_shuffled_wins']=sum(r['correct_minus_shuffled']>0 for r in rr)
    decision=dict(primary_endpoint=32,secondary_endpoint=16,summary=summary,secondary=secondary,
        qualifies_for_third_teacher=qualifies,counterfactual_primary=cf,automatic_promotion=False,frozen_recipe_changed=False)
    common.write(d/'decision.json',decision)
    common.csv_write(d/'paired_primary_endpoints.csv',pairs)
    common.csv_write(d/'text_counterfactuals.csv',counter)
    common.csv_write(d/'routing_endpoints.csv',routing)
    lines=['# GenePT-conditioned neighbor weighting','',
        'Three matched arms, freshly trained from measured FIT responses. Teacher15 is frozen during student training; student32 is primary and16 diagnostic. The neighbor arm removes the old graph text projection and uses root GenePT64 to score candidate PPI112 descriptors. Spectral-PPI topology, four-neighbor support, two hops, response values, observed clamps, losses, and training schedules remain fixed.','',
        '| Model | Mean HOLD | Change vs original | Change vs no text | Mean TUNE | Wins vs original | Worst HOLD |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for v,z in summary.items():
        lines.append(f'| {LABELS[v]} | {z["mean_HOLD"]:.9f} | {z["mean_HOLD_change"]:+.9f} | {z["mean_HOLD_change_vs_no_text"]:+.9f} | {z["mean_TUNE"]:.9f} | {z["HOLD_wins"]}/{z["n"]} | {z["worst_HOLD"]:.9f} |')
    lines+=['','| Model | Teacher | Student | HOLD | Change vs original | Change vs no text | TUNE |','|---|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        lines.append(f'| {r["variant"]} | {r["teacher_seed"]} | {r["student_seed"]} | {r["HOLD"]:.9f} | {r["HOLD_change"]:+.9f} | {r["HOLD_change_vs_no_text"]:+.9f} | {r["TUNE"]:.9f} |')
    lines+=['','## Did the scorer use gene-specific text?','',
        'Evaluation-only interventions hold model weights, donor memory, graph structure, candidate features, and response states fixed. Zero or cyclically shift only root GenePT text within each split. These are separately scored predictions, not an ensemble. They are not used to select checkpoints.','',
        '| Split | Correct text | Zero text | Shuffled text | Correct minus shuffled | Correct beats shuffled |',
        '|---|---:|---:|---:|---:|---:|']
    for split,z in cf.items():
        lines.append(f'| {split} | {z["PD.correct"]:.9f} | {z["PD.zero"]:.9f} | {z["PD.shuffled"]:.9f} | {z["correct_minus_shuffled"]:+.9f} | {z["correct_vs_shuffled_wins"]}/{s["n"]} |')
    lines+=['','A conditioned architecture can also learn preferences independent of text. These interventions measure its reliance on text after training; they do not replace a separately retrained structural-only scorer or establish causal biological interpretation.','',
        '| Epoch | Root KL from PPI | Root effective neighbors | Root weight MAE after text shuffle | Child KL from PPI | Query-text response gradient | Query-text alignment gradient | Query-text reconstruction gradient |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=['routing.root.kl_from_prior','routing.root.effective_neighbors','routing.root.shuffled_text_weight_mae','routing.child.kl_from_prior',
        'query_text_branch_gradient_norms.response','query_text_branch_gradient_norms.alignment','query_text_branch_gradient_norms.reconstruction']
    for epoch in (0,16,32):
        rr=[r for r in routing if r['student_epoch']==epoch]
        lines.append(f'| {epoch} | '+' | '.join(f'{mean(r[k] for r in rr):.7g}' for k in keys)+' |')
    lines+=['','## Learning losses','',
        'Full-FIT alignment and reconstruction magnitudes, averaged over matched pairs. Alignment weight remains1; reconstruction weight remains0.1. Every-epoch raw and weighted losses and scorer gradients are archived.','',
        '| Model | Epoch | Alignment | Weighted reconstruction | Weighted retrieval correlation | Retrieval coefficient MSE |',
        '|---|---:|---:|---:|---:|---:|']
    for v in protocol['variants']:
        for epoch in (0,16,32):
            rr=[r for r in logs if r['variant']==v and r['epoch']==epoch]
            keys=['full_fit.alignment_raw','full_fit.reconstruction_weighted','full_fit.retrieval_correlation_weighted','full_fit.retrieval_coefficient']
            lines.append(f'| {v} | {epoch} | '+' | '.join(f'{mean(r[k] for r in rr):.7g}' for k in keys)+' |')
    lines+=['','Epoch16 diagnostic HOLD means: '+', '.join(f'{v}={z["mean_HOLD"]:.9f}' for v,z in secondary.items())+'. No retrospective endpoint change.','',
        'Predeclared confirmation gate: mean HOLD gain at least0.0002, at least3/4 matched wins, and worst HOLD no more than0.0001 below reference. Passed: '+str(qualifies)+'.',
        '', ('Proceed to teacher123462/two-student confirmation with the same three arms and fixed endpoint.' if qualifies else 'The screen does not justify replacing the frozen graph GenePT path. No additional confirmation run is required by the predeclared protocol.'),
        '',f'Executed source `{receipt["source_commit"]}`. [GitHub run]({receipt["github_run"]}). Cloud revision `{receipt["snapshot"]["revision"]}`. All {receipt["checkpoints_replayed"]} saved checkpoints replayed in a fresh process with maximum error {receipt["max_replay_error"]}; all {receipt["cloud_files_verified"]} cloud files hash verified.','',
        f'- [Exact receipts]({a.folder}/receipt.json), [paired endpoints]({a.folder}/paired_primary_endpoints.csv), [decision]({a.folder}/decision.json).',
        f'- [All loss and gradient trajectories]({a.folder}/student_loss_and_gradient_trajectories.csv), [teacher losses]({a.folder}/teacher_loss_trajectories.csv).',
        f'- [Routing diagnostics]({a.folder}/routing_endpoints.csv), [text counterfactuals]({a.folder}/text_counterfactuals.csv), [preflight]({a.folder}/preflight.json).',
        '- [Protocol](direct_mil_genept_neighbor_protocol_2026-09-28.md), [self-review](direct_mil_genept_neighbor_review_2026-09-28.md).','',
        'HOLD is adaptive development data. This is an AdaPert-inspired adaptation, not author code or a faithful AdaPert reproduction. No frozen pointer changed.']
    name='GENEPT_NEIGHBOR_2026-09-28.md' if screen else 'GENEPT_NEIGHBOR_CONFIRMATION_2026-09-28.md'
    (ROOT/'reports'/name).write_text('\n'.join(lines)+'\n')
    print(json.dumps(decision))

if __name__=='__main__':main()
