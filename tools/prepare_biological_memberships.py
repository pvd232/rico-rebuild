"""Compile outcome-free membership incidence and observed control targets.

This offline boundary uses frozen HGNC/UniProt records and the declared CORUM
incidence already preserved in the process graph. It never reads pretrained
Family64 coordinates, old control predictions, or TUNE/HOLD response outcomes.
"""
from pathlib import Path
import argparse,csv,hashlib,json,re
import numpy as np
import torch


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def incidence(memberships):
    terms=sorted(set().union(*memberships));axis={term:i for i,term in enumerate(terms)}
    values=torch.zeros(len(memberships),len(terms))
    for i,terms_for_gene in enumerate(memberships):
        if terms_for_gene:values[i,[axis[t] for t in sorted(terms_for_gene)]]=1
    return dict(values=values,terms=terms)


def build(response_path,raw,controls,out):
    payload=torch.load(response_path,map_location='cpu',weights_only=True)['data']
    graph=payload['mechanism_graph'];ep=payload['episodes'];genes=list(ep['regulatory']['hgnc_ids'])
    axis={h:i for i,h in enumerate(genes)}
    assert len(axis)==len(genes)==ep['gene_count']
    source_paths=[]
    def authenticated(name):
        paths=list(raw.rglob(name));assert len(paths)==1,(name,paths)
        p=paths[0];assert digest(p)==p.parent.name,str(p);source_paths.append(p);return p
    hgnc=json.loads(authenticated('hgnc_complete_set.json').read_text())['response']['docs']
    families=[set() for _ in genes]
    for doc in hgnc:
        if doc['hgnc_id'] in axis:families[axis[doc['hgnc_id']]].update('HGNC_GROUP:'+str(t) for t in doc.get('gene_group',[]))
    requests=json.loads(authenticated('uniprot_feature_requests.json').read_text())
    by_accession={}
    for p in sorted(raw.rglob('chunk_*.tsv')):
        assert digest(p)==p.parent.name,str(p);source_paths.append(p)
        for row in csv.DictReader(p.open(),delimiter='\t'):
            terms=set(re.findall(r'GO:\d+', ' '.join(row[k] for k in row if k.startswith('Gene Ontology'))))
            if row['Entry'] in by_accession:assert by_accession[row['Entry']]==terms
            by_accession[row['Entry']]=terms
    go=[set() for _ in genes]
    for row in requests['gene_accessions']:
        if row['hgnc_id'] in axis:
            for accession in row['accessions']:go[axis[row['hgnc_id']]].update(by_accession.get(accession,()))
    corum=[set() for _ in genes]
    states=graph['state_ids'];query_genes=graph['hgnc_ids']
    for query,node in zip(graph['seed_query'].tolist(),graph['seed_node'].tolist()):
        term=str(states[node])
        if term.startswith('CORUM:'):corum[axis[query_genes[query]]].add(term)
    memberships={name:incidence(rows) for name,rows in [('gene_family',families),('go',go),('corum',corum)]}
    # Translate graph order to the feature catalog using explicit split axes.
    catalog_to_gene=torch.full((len(genes),),-1,dtype=torch.long)
    for split,rows in payload['split_rows'].items():catalog_to_gene[rows]=ep['roots'][split]
    assert (catalog_to_gene>=0).all() and len(torch.unique(catalog_to_gene))==len(genes)
    with np.load(controls/'ctrl19.npz',allow_pickle=False) as c, np.load(controls/'control_state.npz',allow_pickle=False) as s:
        control_targets={}
        for split in ('fit','tune'):
            names=s['perturbation_labels'][s['split_labels'].astype(str)==split].astype(str)
            targets=c['cell_cluster_target_'+split]
            assert len(names)==len(targets)
            ordered=list(map(str,payload['perturbations'][split]));lookup={name:i for i,name in enumerate(ordered)}
            assert set(names)==set(ordered),(split,'control perturbation coverage differs')
            rows=np.array([lookup[n] for n in names]);counts=np.bincount(rows,minlength=len(ordered))
            pooled=np.zeros((len(ordered),targets.shape[1]),np.float64);np.add.at(pooled,rows,targets)
            control_targets[split]=torch.from_numpy((pooled/counts[:,None]).astype(np.float32))
        np.testing.assert_array_equal(c['perts_fit'].astype(str),payload['perturbations']['fit'])
        observed_control=torch.from_numpy(c['ctrl19_fit'].copy())
        cluster_decoder=torch.from_numpy(c['cluster_decoder'].copy())
    result=dict(schema_version=1,gene_hgnc_ids=genes,memberships=memberships,catalog_to_gene=catalog_to_gene,
        control_targets=control_targets,observed_control_fit=observed_control,cluster_decoder=cluster_decoder)
    out.mkdir(parents=True,exist_ok=True);torch.save(result,out/'biological_inputs.pt')
    receipt=dict(schema_version=1,response_data_sha256=digest(response_path),biological_inputs_sha256=digest(out/'biological_inputs.pt'),
        sources={str(p):digest(p) for p in source_paths+[controls/'ctrl19.npz',controls/'control_state.npz']},
        corum_source='Binary CORUM gene-process incidence in the pinned response_data mechanism_graph; original complex IDs preserved.',
        membership_scope='HGNC gene groups; direct UniProt GO terms without ontology expansion; compiled CORUM memberships.',
        outcome_projection_used=False,disambiguation_hashes_used=False,old_control_predictions_used=False,
        control_fit_targets='Observed FIT control-cell cluster frequencies; frozen FIT-derived centroids/decoder.',
        control_tune_targets='Observed TUNE control-cell cluster frequencies for checkpoint selection only.',
        coverage={name:dict(terms=len(v['terms']),covered_genes=int((v['values'].sum(1)>0).sum()),incidences=int(v['values'].sum())) for name,v in memberships.items()})
    (out/'biological_inputs.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt['coverage'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--response',type=Path,required=True);p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--controls',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    build(a.response,a.raw,a.controls,a.out)
