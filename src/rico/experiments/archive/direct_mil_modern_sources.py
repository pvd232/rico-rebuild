"""Modern raw-source inputs for the historical five-block family recipe."""
from __future__ import annotations
import argparse,csv,hashlib,importlib.metadata,io,json,os,re,shutil,tarfile,time
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
import requests
import torch
from rico.experiments.archive import direct_mil_teacher_closure as c

ROOT=c.gap.ROOT/'modern_descriptor_sources'
BUCKET='mantra-mlfg-prod-uscentral1-8e7a'
AG_SHA='e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
AG_KEY=f'rico/source-recovery/alphagenome/{AG_SHA}/ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz'
GO_KEY='rico/source-recovery/direct-mil-modern-descriptor/raw-go-hgnc-20260927.tar.gz'
GO_SHA='dedfc0e86243fa4838f140b8acdc58925291e355dde540f9370cb8bfdf03a854'
MODEL=Path('/home/machina/.cache/huggingface/hub/models--EvolutionaryScale--esmc-300m-2024-12/snapshots/a19d363f07313a10a64d08a2d6b41376a73df5c8/data/weights/esmc_300m_2024_12_v0.pth')
MODEL_SHA='323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea'
PATTERNS=('rna','mrna','rrna','trna','snrna','snorna','mirna','lncrna','ribonucle','ribosom','splice','splicing','nonsense-mediated','translation','translational','exosome','helicase','rnp')


def acquire(args):
    c.a.readout.guard();args.out.mkdir(parents=True,exist_ok=True)
    from google.cloud import storage
    bucket=storage.Client().bucket(BUCKET);records=[]
    for name,key,expected in [('alphagenome_raw.npz',AG_KEY,AG_SHA),('modern_go_hgnc.tar.gz',GO_KEY,GO_SHA)]:
        p=args.out/name
        if not p.exists():bucket.blob(key).download_to_filename(str(p))
        assert c.base.sha(p)==expected
        records.append({'file':name,'sha256':expected,'source':f'gs://{BUCKET}/{key}','kind':'raw external source already registered in modern RICO input stack'})
    rawdir=args.out/'modern_raw'
    if not rawdir.exists():
        rawdir.mkdir()
        with tarfile.open(args.out/'modern_go_hgnc.tar.gz') as t:t.extractall(rawdir,filter='data')
    assert c.base.sha(MODEL)==MODEL_SHA
    if not (args.out/'esmc_300m.pt').exists():os.link(MODEL.resolve(),args.out/'esmc_300m.pt')
    records.append({'file':'esmc_300m.pt','sha256':MODEL_SHA,'source':'EvolutionaryScale/esmc-300m-2024-12','revision':'a19d363f07313a10a64d08a2d6b41376a73df5c8','kind':'pretrained external model, no RICO response supervision'})
    query=urlencode({'query':'(organism_id:9606) AND (reviewed:true)','format':'tsv','fields':'accession,gene_primary,gene_synonym,sequence'})
    urls={'uniprot_reviewed_human_sequences.tsv':'https://rest.uniprot.org/uniprotkb/stream?'+query,
          'NCBI2Reactome_All_Levels.txt':'https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt'}
    for name,url in urls.items():
        path=args.out/name;receipt=path.with_suffix(path.suffix+'.receipt.json')
        if not path.exists():
            with requests.get(url,stream=True,timeout=(20,120)) as r:
                r.raise_for_status()
                with path.with_suffix('.partial').open('wb') as f:
                    for block in r.iter_content(1024*1024):f.write(block)
                path.with_suffix('.partial').replace(path)
                c.write(receipt,{'url':url,'sha256':c.base.sha(path),'bytes':path.stat().st_size,'headers':{k:v for k,v in r.headers.items() if k.lower() in ['last-modified','etag','x-uniprot-release','x-uniprot-release-date']},'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
        rec=c.panel.read_json(receipt);assert c.base.sha(path)==rec['sha256'];records.append({'file':name,**rec})
    c.write(args.out/'source_receipts.json',{'sources':records,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
       'AlphaGenome_qualification':'modern registered raw prediction cache recovered from an archive; not newly recomputed API predictions and not a historical response-supervised embedding',
       'new_downloads':'UniProt protein sequences and Reactome pathway mappings; current RICO UniProt GO/HGNC raw bytes reused with hashes',
       'HOLD_response_truth_accessed':False})
    print('MODERN_SOURCES_ACQUIRED',[(r['file'],r['sha256']) for r in records],flush=True)


def align_sources(args):
    c.a.readout.guard();data=c.gap.context(args);names=np.concatenate([data['perts'][s] for s in c.a.SPLITS]);ids=np.concatenate([data['hgnc_ids'][s] for s in c.a.SPLITS]).astype(str)
    n=len(names);assert n==2057
    rawdir=args.out/'modern_raw';docs=json.load(open(next(rawdir.rglob('hgnc_complete_set.json'))))['response']['docs']
    byid={d['hgnc_id']:d for d in docs};symbol_to_row={str(p):i for i,p in enumerate(names)}
    uniprot_to_row={};entrez_to_row={};aliases={}
    for i,(gene,hgnc) in enumerate(zip(names,ids)):
        d=byid[hgnc]
        for u in d.get('uniprot_ids',[]):uniprot_to_row.setdefault(u,set()).add(i)
        if 'entrez_id' in d:entrez_to_row[str(d['entrez_id'])]=i
        for alias in [str(gene),d['symbol'],*d.get('alias_symbol',[]),*d.get('prev_symbol',[])]:aliases.setdefault(alias,set()).add(i)
    terms={};termnames={};rawfiles={}
    for path in sorted(rawdir.rglob('chunk_*.tsv')):
        assert c.base.sha(path)==path.parent.name;rawfiles[str(path.relative_to(rawdir))]=c.base.sha(path)
        for r in csv.DictReader(path.open(),delimiter='\t'):
            rows=uniprot_to_row.get(r['Entry'],set())
            for field in ('Gene Ontology (molecular function)','Gene Ontology (biological process)','Gene Ontology (cellular component)'):
                for term in r[field].split('; '):
                    found=re.search(r'\[(GO:\d+)\]',term)
                    if found and rows:
                        key=found.group(1);terms.setdefault(key,set()).update(rows);termnames[key]=term
    cols=sorted(terms);go=np.zeros((n,len(cols)),np.float32)
    for j,key in enumerate(cols):go[list(terms[key]),j]=1.
    rcols=[i for i,k in enumerate(cols) if any(p in termnames[k].lower() for p in PATTERNS)]
    reactome={};reactome_names={}
    with (args.out/'NCBI2Reactome_All_Levels.txt').open() as f:
        for line in f:
            z=line.rstrip('\n').split('\t')
            if len(z)<6 or z[-1]!='Homo sapiens' or z[0] not in entrez_to_row:continue
            if any(p in z[3].lower() for p in PATTERNS):reactome.setdefault(z[1],set()).add(entrez_to_row[z[0]]);reactome_names[z[1]]=z[3]
    rc=sorted(reactome);rr=np.zeros((n,len(rc)),np.float32)
    for j,key in enumerate(rc):rr[list(reactome[key]),j]=1.
    # Current HGNC gene-family annotations include functional family semantics.
    materialized=c.gap.ROOT/'materialized';manifest=c.panel.read_json('configs/direct_mil_gap_materialized_inputs.json');hashes={r['name']:r['sha256'] for r in manifest['files']};assets={}
    for key,path in {'ppi_spectral':'corrected/ppi_spectral.npz','interaction_raw':'corrected/ppi_union.npz','grn_src':'grn/ppi_joung_src.npz','grn_ripple':'grn/ppi_joung_ripple.npz','gene_family':'priors/gene_family.npz'}.items():
        p=materialized/path;assert c.base.sha(p)==hashes[path];z=c.load(p);lookup={str(g):i for i,g in enumerate(z['hgnc_ids'])};ix=[lookup[g] for g in ids];x=z['E'][ix].astype(np.float32);mask=z['mask'][ix].astype(bool);x[~mask]=0
        assets[key]=x;assets[key+'_mask']=mask;rawfiles[path]=hashes[path]
    seqs=[None]*n;choices=[[] for _ in range(n)]
    for row in csv.DictReader((args.out/'uniprot_reviewed_human_sequences.tsv').open(),delimiter='\t'):
        direct=uniprot_to_row.get(row['Entry'],set());fallback=set()
        for symbol in (row.get('Gene Names (primary)','')+' '+row.get('Gene Names (synonym)','')).split():fallback.update(aliases.get(symbol,set()))
        for i in direct|fallback:choices[i].append((0 if i in direct else 1,row['Entry'],row['Sequence']))
    for i,z in enumerate(choices):
        if z:seqs[i]=sorted(z,key=lambda v:(v[0],v[1]))[0][2]
    c.write(args.out/'sequence_inputs.json',{'names':names.tolist(),'sequences':seqs,'policy':'HGNC UniProt accession first; alias rescue second; reviewed canonical records, lexicographically smallest accession for ties'})
    family_terms=sorted({g for h in ids for g in byid[h].get('gene_group',[]) if any(p in g.lower() for p in PATTERNS)})
    functional=np.array([[float(g in byid[h].get('gene_group',[])) for g in family_terms] for h in ids],np.float32).reshape(n,len(family_terms))
    rna=np.concatenate([functional,go[:,rcols],rr],1)
    c.save(args.out/'source_arrays.npz',names=names,hgnc_ids=ids,fit_count=np.asarray(1427),go_raw=go,go_terms=np.asarray(cols),go_labels=np.asarray([termnames[k] for k in cols]),rna_raw=rna,rna_terms=np.asarray(['HGNC:'+g for g in family_terms]+[termnames[cols[i]] for i in rcols]+[reactome_names[k] for k in rc]),**assets)
    c.write(args.out/'alignment.json',{'rows':n,'split_counts':{s:len(data['perts'][s]) for s in c.a.SPLITS},'go_columns':len(cols),'go_covered':int((go.sum(1)>0).sum()),'rna_columns':rna.shape[1],'rna_covered':int((rna.sum(1)>0).sum()),'rna_HGNC_family_columns':len(family_terms),'rna_GO_columns':len(rcols),'rna_Reactome_columns':len(rc),'sequence_covered':sum(bool(s) for s in seqs),'raw_sha256':rawfiles,
       'sources_sha256':c.base.sha(args.out/'source_arrays.npz'),'HOLD_response_truth_accessed':False})
    print('MODERN_SOURCE_ALIGNMENT',c.panel.read_json(args.out/'alignment.json'),flush=True)


def esmc(args):
    c.a.readout.guard()
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers
    from esm.sdk.api import ESMProtein,LogitsConfig
    c.base.seed_all(0);z=c.panel.read_json(args.out/'sequence_inputs.json');path=args.out/'esmc_embeddings.npz'
    if path.exists():
        old=c.load(path);emb=old['E'];done=old['completed'];mask=old['mask']
    else:emb=np.zeros((len(z['names']),960),np.float32);done=np.zeros(len(emb),bool);mask=np.array([bool(s) for s in z['sequences']])
    with torch.device('cuda'):model=ESMC(d_model=960,n_heads=15,n_layers=30,tokenizer=get_esmc_model_tokenizers(),use_flash_attn=False).eval()
    model.load_state_dict(torch.load(args.out/'esmc_300m.pt',map_location='cuda',weights_only=True))
    start=time.time()
    for i,sequence in enumerate(z['sequences']):
        if done[i]:continue
        if sequence:
            sequence=''.join(sequence.split()).upper()[:512]
            with torch.no_grad():
                tokens=model.encode(ESMProtein(sequence=sequence));output=model.logits(tokens,LogitsConfig(return_embeddings=True));arr=output.embeddings.detach().float().cpu().numpy()
            if arr.ndim==3:arr=arr[0]
            emb[i]=(arr[1:-1] if len(arr)>2 else arr).mean(0)
        done[i]=True
        if (i+1)%100==0 or i+1==len(emb):
            c.save(path,E=emb,mask=mask,completed=done,names=np.asarray(z['names']));print('MODERN_ESMC',i+1,len(emb),time.time()-start,flush=True)
    assert done.all() and np.isfinite(emb).all()
    versions={}
    for name in ('esm','torch','transformers','tokenizers','biotite','numpy'):
        versions[name]=importlib.metadata.version(name)
    c.write(args.out/'esmc_receipt.json',{'checkpoint_sha256':MODEL_SHA,'embedding_sha256':c.base.sha(path),'covered':int(mask.sum()),'width':960,'maximum_sequence_length':512,'pooling':'mean non-special tokens','inference':'single-sequence, flash attention disabled; same model weights as historical, refreshed UniProt sequences','versions':versions,'FIT_response_supervision':False,'HOLD_response_truth_accessed':False})


def verify(args):
    z=c.load(args.out/'source_arrays.npz');e=c.load(args.out/'esmc_embeddings.npz');np.testing.assert_array_equal(z['names'],e['names']);assert e['completed'].all() and np.isfinite(e['E']).all()
    receipts=c.panel.read_json(args.out/'source_receipts.json')
    for r in receipts['sources']:assert c.base.sha(args.out/r['file'])==r['sha256']
    assert c.base.sha(args.out/'source_arrays.npz')==c.panel.read_json(args.out/'alignment.json')['sources_sha256']
    assert c.base.sha(args.out/'esmc_embeddings.npz')==c.panel.read_json(args.out/'esmc_receipt.json')['embedding_sha256']
    c.write(args.out/'runner_verification.json',{'verified':True,'kind':'source byte hashes, aligned IDs, finite embeddings and completed inference','response_model_predictions':False,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('acquire','align_sources','esmc','verify'));p.add_argument('--out',type=Path,default=ROOT);args=p.parse_args();globals()[args.phase](args)
if __name__=='__main__':main()
