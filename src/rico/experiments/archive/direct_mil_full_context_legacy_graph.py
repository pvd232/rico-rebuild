"""Close the topology confound: literal old spectral-top4 on full context.

This preserves the old four-message neighborhood, explicitly. Its candidate
universe is the pinned full17281 context graph, not the old2057 target graph.
The companion uncapped physical run answers the separate no-pruning question.
"""
from __future__ import annotations
import argparse,os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_full_support_knn as g

p,c,t,d=g.p,g.c,g.t,g.d


def prepare(args):
    g.prepare(args)
    cloud=c.panel.read_json(p.a.GLOBAL/'cloud_snapshot.ref.json')
    assert cloud['all_cloud_files_verified'] and cloud['snapshot']['revision']==p.a.GLOBAL_REV
    manifest={v['relative_path']:v for v in cloud['files']};receipts=[]
    for name in ('ppi_spectral.npz','context_catalog.json','implementation_manifest.json','feature_receipt.json'):
        source=p.a.GLOBAL/name;record=manifest[name];assert c.base.sha(source)==record['sha256']
        p.link(source,args.out/'graph/source'/name);receipts.append({'name':name,**record,'snapshot':cloud['snapshot']})
    c.write(args.out/'graph/spectral_source_receipts.json',receipts)
    protocol=c.panel.read_json(args.out/'protocol.json')
    protocol.update(arms=['learned_message'],topology_adaptation='Exact old cosine-top4 of corrected spectralPPI128, positive similarity power0.35 and row normalization; candidate universe expanded to pinned17281 genes.',
        capped_message_neighborhood=True,neighbor_count=4,graph_scope='All pinned context nodes retained; explicitly not the uncapped physical graph arm.',
        response_geometry='Same current FIT coefficients and exact original uncentered auxiliary SVD64 construction as uncapped probe.',
        biological_identity='Same clean common176 and same nongraph64 KNN identity construction as uncapped probe.',
        deduplication='Deferred: pinned expanded spectralPPI includes its recorded source union; no claim that this is deduplicated or unique-source.',
        comparison='Only topology differs from preceding response-seeded graph test. Teacher/base identity, graph seed/proxy rules, scorer, student init, objective and epochs unchanged.',
        preceding_uncapped_run='36362795476',spectral_source_viper=cloud['snapshot'])
    c.write(args.out/'protocol.json',protocol)


def support(out):
    global_catalog=c.panel.read_json(out/'sources/global/full_catalog.json')['genes'];global_index={v['hgnc_id']:i for i,v in enumerate(global_catalog)}
    source=c.load(out/'graph/source/ppi_spectral.npz');ids=source['hgnc_ids'].astype(str)
    context=c.panel.read_json(out/'graph/source/context_catalog.json')['genes']
    np.testing.assert_array_equal(ids,[v['hgnc_id'] for v in context]);assert len(ids)==17281
    active=np.array([global_index[h] for h in ids]);family,root=g.context_family(out,global_catalog,active)
    spectral=F.normalize(t.tensor(source['E'].astype(np.float32)),dim=1);neighbors=[];weights=[]
    for start in range(0,len(ids),512):
        similarity=spectral[start:start+512]@spectral.T
        similarity[torch.arange(len(similarity),device='cuda'),torch.arange(start,start+len(similarity),device='cuda')]=-torch.inf
        value,index=similarity.topk(4,dim=1);weight=value.clamp_min(0).pow(.35);weight/=weight.sum(1,keepdim=True).clamp_min(1e-8)
        neighbors.append(index.cpu().numpy());weights.append(weight.cpu().numpy())
    nbr=np.concatenate(neighbors);weight=np.concatenate(weights)
    matrix=sp.coo_matrix((weight.ravel(),(np.repeat(np.arange(len(ids)),4),nbr.ravel())),shape=(len(ids),len(ids))).tocsr();matrix.eliminate_zeros()
    sp.save_npz(out/'graph/spectral_top4.npz',matrix);sp.save_npz(out/'graph/transition.npz',matrix)
    c.save(out/'graph/spectral_neighbors.npz',indices=nbr,weights=weight,hgnc_ids=ids)
    c.write(out/'graph/support.json',{'nodes':len(ids),'target_nodes':len(root),'context_nodes':len(ids)-len(root),
        'directed_spectral_message_edges':int(matrix.nnz),'top_k_pruning':True,'neighbor_cap':4,
        'target_candidate_universe_restricted':False,'all_pinned_spectral_context_nodes_retained':True,
        'query_rows_without_positive_weight':int(np.sum(weight[root].sum(1)==0)),
        'old_spectral_rule_preserved':True,'companion_uncapped_physical_run':'36362795476',
        'spectral_source_sha256':c.base.sha(out/'graph/source/ppi_spectral.npz')})
    return family,root,matrix


def data_for(out):
    data=g.b.data_for(out,g.MODE);z=c.load(out/'graph/sufficient_statistics.npz')
    data['student_features']={k:torch.cat((v,t.tensor(z['stats_'+k])),1) for k,v in data['legacy'].items()}
    for name in ('sufficient_statistics.npz','context_family.npz','spectral_top4.npz','knn.npz','response_projection.npz','source/ppi_spectral.npz'):
        data['hashes']['graph/'+name]=c.base.sha(out/'graph'/name)
    return data


def verify(args):
    g.verify(args)
    receipt=c.panel.read_json(args.out/'runner_verification.json')
    receipt['graph_construction_checks']='Raw target feature and Family64 parity; all17281 pinned spectral context nodes retained with original top4 cap; explicit FIT self exclusion; literal two-hop/factored operator comparison.'
    c.write(args.out/'runner_verification.json',receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','build','train','evaluate','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();c.base.seed_all(123460)
    g.graph_support=support;g.data_for=data_for;g.ARMS=('learned_message',)
    (prepare if args.phase=='prepare' else verify if args.phase=='verify' else getattr(g,args.phase))(args)
if __name__=='__main__':main()
