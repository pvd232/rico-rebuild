from pathlib import Path
import sys,json,hashlib,collections
import numpy as np,torch
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent;sys.path.insert(0,str(root/'deps'))
import pandas as pd
meta=root/'mantra_metadata/alphagenome/gears5k_k562_1mb_raw_5k'
a=json.loads((meta/'AG_1MB_K562_GEARS5K_5K_COMBINED_RAW_METADATA.json').read_text())
w=json.loads((meta/'GEARS5K_AG_5K_WINDOW_RESOLUTION.json').read_text())
h=json.loads((root/'hgnc_complete_set.txt').read_text())['response']['docs'];h=[r for r in h if r.get('status')=='Approved']
byid={r['hgnc_id']:r for r in h};sym={r['symbol']:r['hgnc_id'] for r in h};alias=collections.defaultdict(set)
for r in h:
 for x in r.get('alias_symbol',[])+r.get('prev_symbol',[]):alias[x].add(r['hgnc_id'])
def resolve(g):return sym.get(g) or (next(iter(alias[g])) if len(alias[g])==1 else None)
p=torch.load('/home/machina/rico-controlstate-stopping-experiment/architecture_controls_audit/36159375774/data/prepared.pt',map_location='cpu',weights_only=False)
ids=p['ids'].astype(str);context=set(ids);old=set(ids[torch.cat([p['rows'][s] for s in ('fit','tune','hold')]).numpy()])
anchors={resolve(g) for g in a['genes']}&context
path=root/'gencode.v46.annotation.gtf.gz.feather';gtf=pd.read_feather(path)
gtf=gtf[(gtf['Feature']=='gene') & gtf['Chromosome'].astype(str).isin(['chr'+str(i) for i in range(1,23)]+['chrX','chrY'])].copy()
gtf['gid']=gtf['gene_id'].astype(str).str.split('.').str[0]
coords=collections.defaultdict(set)
for r in gtf.itertuples():coords[r.gid].add((str(r.Chromosome),int(r.Start) if r.Strand=='+' else int(r.End)-1,str(r.Strand)))
coord={k:next(iter(v)) for k,v in coords.items() if len(v)==1};regions=collections.defaultdict(list)
checks=[]
for row in w['windows']:
 if row.get('callable'):
  regions[row['window_chromosome']].append((int(row['window_start']),int(row['window_end']),int(row['gene_index'])))
  existing=coord.get(row.get('resolved_gene_id','').split('.')[0])
  if existing:checks.append(existing[:2]==(row['tss_chromosome'],row['tss_start']))
selected=[];missing=[];radius=8192
for hid in ids:
 row=byid.get(hid,{});e=row.get('ensembl_gene_id');c=coord.get(e)
 if c is None:missing.append({'hgnc_id':hid,'symbol':row.get('symbol'),'reason':'no_unique_primary_GENCODE_gene_coordinate'});continue
 chrom,tss,strand=c;options=[(abs((start+end)//2-tss),idx,start,end) for start,end,idx in regions[chrom] if start<=tss-radius and end>=tss+radius]
 if not options:missing.append({'hgnc_id':hid,'symbol':row.get('symbol'),'reason':'no_stored_window_contains_16kb_TSS_region'});continue
 _,idx,start,end=min(options)
 selected.append({'hgnc_id':hid,'symbol':row.get('symbol'),'ensembl_gene_id':e,'strand':strand,'chromosome':chrom,'tss':tss,'source_row':idx,'source_start':start,'source_end':end,'extract_start':tss-radius-start,'extract_end':tss+radius-start})
report={'context_nodes':len(ids),'existing_perturbation_anchors':len(old),'archived_named_genes':5000,'mapped_named_context_genes':len(anchors),'additional_named_context_genes':len(anchors-old),'named_union_coverage':len(anchors|old),'named_union_fraction':len(anchors|old)/len(ids),'padded_rows':sum(r['padded_from_smaller_window'] for r in a['rows']),
'window_extractable_context_genes':len(selected),'window_extractable_fraction':len(selected)/len(ids),'unique_source_windows':len(set(x['source_row'] for x in selected)),'missing_context_genes':len(missing),'missing_reasons':dict(collections.Counter(x['reason'] for x in missing)),
'covered_perturbations':{s:len(set(ids[p['rows'][s].numpy()])&{x['hgnc_id'] for x in selected}) for s in ('fit','tune','hold')},
'cached_anchor_GENCODE_TSS_comparison':{'compared':len(checks),'exact':sum(checks)},'metadata_geometry_only':True,'all_selected_raw_chunks_verified':False,
'gencode_source':'https://storage.googleapis.com/alphagenome/reference/gencode/hg38/gencode.v46.annotation.gtf.gz.feather','gencode_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
'annotation_rule':'GENCODE v46 unique primary gene-span TSS; nearest stored window center enclosing +/-8192bp','prior_2057_cache_mixed':False}
for name,obj in [('coverage_report.json',report),('window_extraction_plan.json',selected),('missing_context.json',missing)]: (root/name).write_text(json.dumps(obj,indent=2))
print(json.dumps(report,indent=2),flush=True)
