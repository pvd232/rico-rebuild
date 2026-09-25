"""External evidence profiles; no benchmark response labels enter this module.

Old prior arrays are not changed. New identifiers are resolved globally before
selecting query rows. Joung X is used on its recorded scale, without thresholding.
"""
from __future__ import annotations

import gc
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import torch
import yaml

from rico.data.fast_h5ad import FastH5ADLoader
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as prior
from rico.experiments import prior_root_cause_audit as audit
from rico.priors.family64 import _normalize_tf_label

ROOT = base.EXP
LOCK = ROOT / 'grn_recovery_source_readiness/36107762635/source_lock.yaml'
CACHE = ROOT / 'regulatory_source_additions_source_cache'
JOUNG_SHA = 'fba1a07c2d0e13f062737e1dfcec389c85b4cbb73cbbf1aa2b782078da1516ac'


class Sources:
    def __init__(self, out: Path):
        from google.cloud import storage
        self.out = out
        self.records = json.loads((audit.REC / 'artifact_manifest.json').read_text())
        self.records += yaml.safe_load(LOCK.read_text())['curated']
        self.client = storage.Client()
        self.used = {}

    def get(self, stage: str, name: str) -> Path:
        matches = [r for r in self.records if r['stage_id'] == stage and r['name'] == name]
        if not matches or len({r['identity']['sha256'] for r in matches}) != 1:
            raise ValueError('missing or ambiguous pinned source: ' + stage + '/' + name)
        r = matches[0]; identity = r['identity']; filename = Path(identity['path']).name
        candidates = ([Path(r['local'])] if r.get('local') else []) + [
            audit.V1/'sources'/identity['sha256']/filename,
            audit.V2/'sources'/identity['sha256']/filename,
            CACHE/identity['sha256']/filename]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            path = candidates[-1]; path.parent.mkdir(parents=True, exist_ok=True)
            loc = r['location']
            key = '/'.join(str(loc[k]).strip('/') for k in ('prefix','owner','workspace','revision','path'))
            temp = path.with_suffix(path.suffix + '.part')
            base.log('SOURCE_MATERIALIZE', {'stage': stage, 'name': name, 'bytes': identity['bytes']})
            self.client.bucket(loc['bucket']).blob(key).download_to_filename(str(temp), timeout=900)
            if temp.stat().st_size != identity['bytes'] or base.sha(temp) != identity['sha256']:
                raise ValueError('downloaded source checksum mismatch')
            temp.replace(path)
        if path.stat().st_size != identity['bytes'] or base.sha(path) != identity['sha256']:
            raise ValueError('source bytes changed: ' + str(path))
        self.used[stage+'/'+name] = {**r, 'actual_local': str(path)}
        base.save_json(self.out/'source_refs.json', self.used)
        return path


class Registry:
    def __init__(self, path: Path):
        payload = json.loads(path.read_text())
        docs = payload['response']['docs']
        canonical = {}; aliases = defaultdict(set); ids = {}; self.symbols = {}
        for gene in docs:
            if gene.get('status', 'Approved') != 'Approved':
                continue
            hid = str(gene['hgnc_id']); symbol = str(gene['symbol'])
            if symbol.casefold() in canonical and canonical[symbol.casefold()] != hid:
                raise ValueError('duplicate approved symbol')
            canonical[symbol.casefold()] = hid; self.symbols[hid] = symbol
            ids[hid.casefold()] = hid
            ens = gene.get('ensembl_gene_id')
            if isinstance(ens, str) and ens:
                ids[ens.casefold()] = hid
            for field in ('alias_symbol','prev_symbol'):
                for label in gene.get(field, []):
                    aliases[str(label).casefold()].add(hid)
        self.canonical = canonical; self.ids = ids; self.aliases = dict(aliases)

    def resolve(self, label: str) -> tuple[str | None, str]:
        key = str(label).strip().casefold()
        if key in self.ids:
            return self.ids[key], 'stable_id'
        if key in self.canonical:
            return self.canonical[key], 'approved_symbol'
        values = self.aliases.get(key, set())
        if len(values) == 1:
            return next(iter(values)), 'unique_alias_or_previous_symbol'
        return None, 'ambiguous' if values else 'unresolved'

    def tf(self, label: str) -> tuple[str | None, str]:
        raw = str(label).strip()
        normalized = _normalize_tf_label(raw)
        if raw.upper() in ('GFP','MCHERRY') or normalized in ('GFP','MCHERRY'):
            return '__CONTROL__', 'declared_control'
        hid, mode = self.resolve(raw)
        if hid is not None:
            return hid, mode
        return self.resolve(normalized)


def curated_profiles(store: Sources, registry: Registry, ids: np.ndarray, out: Path):
    paths = {name: store.get('build_fusion_donor_faithful_mixed_grn', name)
             for name in ('unsigned_edges','signed_edges')}
    row = {str(h): i for i,h in enumerate(ids)}
    evidence = defaultdict(set); mapping = []; skipped = Counter(); source_counts = {}
    for name, path in paths.items():
        obj = json.loads(path.read_text()); edges = obj['edges']
        source_counts[name] = len(edges)
        for index, edge in enumerate(edges):
            a, am = registry.resolve(edge['source_gene']); b, bm = registry.resolve(edge['target_gene'])
            mapping.append({'collection':name,'record':index,'raw_source':edge['source_gene'],
                            'raw_target':edge['target_gene'],'source':a,'target':b,'source_resolution':am,'target_resolution':bm})
            if a is None or b is None:
                skipped[am if a is None else bm] += 1; continue
            if a == b:
                skipped['self_relation'] += 1; continue
            categories = evidence[(a,b)]
            categories.add('unsigned_evidence')
            for level in edge.get('dorothea_levels', []):
                categories.add('dorothea_level_' + str(level))
            if 'collectri' in edge.get('providers', []):
                categories.add('collectri_provider')
            if name == 'signed_edges':
                sign = edge['sign']
                if sign not in (-1, 1):
                    raise ValueError('invalid curated sign')
                categories.add('activation' if sign == 1 else 'repression')
    profiles = {}; coverage = {}; columns = {}
    for direction in ('incoming','outgoing'):
        records = []
        for (source,target), categories in sorted(evidence.items()):
            query, counterpart = (target,source) if direction == 'incoming' else (source,target)
            if query in row:
                records.extend((row[query], counterpart + '|' + category) for category in sorted(categories))
        axis = sorted({column for _,column in records}); lookup = {c:i for i,c in enumerate(axis)}
        rr = np.array([r for r,_ in records], dtype=np.int64)
        cc = np.array([lookup[c] for _,c in records], dtype=np.int64)
        matrix = sp.csr_matrix((np.ones(len(rr),np.float64),(rr,cc)),shape=(len(ids),len(axis)))
        matrix.sum_duplicates(); matrix.data[:] = 1.; matrix.sort_indices()
        key = 'curated_' + direction
        profiles[key] = matrix; coverage[key] = np.asarray(matrix.getnnz(axis=1)>0)
        columns[key] = np.asarray(axis,dtype=str)
        sp.save_npz(out/(key+'.npz'), matrix)
        np.savez_compressed(out/(key+'_axis.npz'), columns=columns[key], hgnc_ids=ids, coverage=coverage[key])
    base.save_json(out/'curated_identifier_mapping.json', mapping)
    diagnostics = {'input_record_counts':source_counts,'globally_mapped_unique_pairs':len(evidence),
        'skipped':dict(skipped),'opposite_polarity_pairs':sum('activation' in v and 'repression' in v for v in evidence.values()),
        'profiles':{k:{'shape':list(x.shape),'nonzeros':int(x.nnz),'covered_rows':int(coverage[k].sum())} for k,x in profiles.items()},
        'confidence':'confidence levels and provider membership retained as categories, not inferred independent evidence counts',
        'meaning':'general human direct regulatory evidence profiles; no graph diffusion or K562 assay claim'}
    base.save_json(out/'curated_diagnostics.json', diagnostics); base.log('CURATED_PROFILES',diagnostics)
    return profiles, coverage


def h5_chunk(loader, start, stop):
    node = loader.file['X']
    if loader.matrix_storage == 'csr':
        ptr = np.asarray(node['indptr'][start:stop+1], dtype=np.int64)
        lo, hi = int(ptr[0]), int(ptr[-1])
        return sp.csr_matrix((np.asarray(node['data'][lo:hi],dtype=np.float64),
                              np.asarray(node['indices'][lo:hi],dtype=np.int64),ptr-lo),shape=(stop-start,loader.n_vars))
    return np.asarray(node[start:stop],dtype=np.float64)


def joung_profiles(store: Sources, registry: Registry, ids: np.ndarray, out: Path):
    path = store.get('decompress_joung_tfatlas','decompressed_source')
    record = store.used['decompress_joung_tfatlas/decompressed_source']
    if record['identity']['sha256'] != JOUNG_SHA:
        raise ValueError('wrong full Joung source')
    with FastH5ADLoader(path) as loader:
        labels = loader.read_obs_column('TF').astype(str)
        variable_labels = loader.var_names.astype(str)
        resolved_labels = {label:registry.tf(label) for label in sorted(set(labels.tolist()))}
        cell_ids = np.asarray([resolved_labels[label][0] or '' for label in labels],dtype=str)
        counts_by_id = Counter(cell_ids.tolist())
        tf_ids = sorted(h for h,n in counts_by_id.items() if h not in ('','__CONTROL__') and n>=20)
        groups = {h:i+1 for i,h in enumerate(tf_ids)}; groups['__CONTROL__'] = 0
        codes = np.asarray([groups.get(h,-1) for h in cell_ids],dtype=np.int64)
        counts = np.bincount(codes[codes>=0], minlength=len(groups))
        if counts[0] == 0 or not tf_ids:
            raise ValueError('no declared control or eligible mapped TF groups')
        n_group, n_gene = len(groups), loader.n_vars
        sums = np.zeros((n_group,n_gene),dtype=np.float64)
        reference_columns = np.unique(np.linspace(0,n_gene-1,min(9,n_gene),dtype=int))
        reference = np.zeros((n_group,len(reference_columns)),dtype=np.float64)
        data_range = [float('inf'),float('-inf')]; sample = None
        for start in range(0,loader.n_obs,4096):
            stop = min(start+4096,loader.n_obs); x = h5_chunk(loader,start,stop)
            values = x.data if sp.issparse(x) else x
            if not np.isfinite(values).all():
                raise ValueError('nonfinite source expression')
            if values.size:
                data_range[0] = min(data_range[0],float(values.min()))
                data_range[1] = max(data_range[1],float(values.max()))
            if sample is None:
                sample = np.asarray(values).reshape(-1)[:10000].copy()
            c = codes[start:stop]; good = np.flatnonzero(c>=0)
            membership = sp.csr_matrix((np.ones(len(good)),(c[good],good)),shape=(n_group,stop-start))
            partial = membership @ x
            if sp.issparse(partial):
                coo = partial.tocoo(); sums[coo.row,coo.col] += coo.data
            else:
                sums += partial
            selected = x[:,reference_columns].toarray() if sp.issparse(x) else x[:,reference_columns]
            for j in range(len(reference_columns)):
                reference[:,j] += np.bincount(c[good],weights=selected[good,j],minlength=n_group)
            if start % (4096*25) == 0:
                base.log('JOUNG_AGGREGATION',{'cells_done':stop,'cells_total':loader.n_obs,'TF_groups':len(tf_ids),'variables':n_gene})
        np.testing.assert_allclose(sums[:,reference_columns], reference,rtol=1e-11,atol=1e-9)
        delta = sums[1:]/counts[1:,None] - sums[0:1]/counts[0]
        tf_index = {h:i for i,h in enumerate(tf_ids)}
        mapped_variables = [registry.resolve(v) for v in variable_labels]
        by_id = defaultdict(list)
        for col,(hid,mode) in enumerate(mapped_variables):
            if hid is not None:
                by_id[hid].append(col)
        # A multiply resolved measured axis is ambiguous; never pick an arbitrary first column.
        unique_variables = {h:cc[0] for h,cc in by_id.items() if len(cc)==1}
        raw_delta = delta.astype(np.float32)
        model_delta = raw_delta.copy()
        excluded_self = []
        for h,tf_row in tf_index.items():
            for col in by_id.get(h,[]):
                model_delta[tf_row,col] = np.nan; excluded_self.append((tf_row,col))
        incoming = np.full((len(ids),len(tf_ids)),np.nan,np.float32)
        outgoing = np.full((len(ids),n_gene),np.nan,np.float32)
        incoming_mask = np.zeros(len(ids),bool); outgoing_mask = np.zeros(len(ids),bool)
        for i,h in enumerate(ids):
            if h in unique_variables:
                incoming[i] = model_delta[:,unique_variables[h]]; incoming_mask[i] = True
            if h in tf_index:
                outgoing[i] = model_delta[tf_index[h]]; outgoing_mask[i] = True
        source_meta = {'shape':[loader.n_obs,loader.n_vars],'storage':loader.matrix_storage,
                       'obs_fields':list(loader.obs_keys),'var_fields':list(loader.var_keys),
                       'uns_fields':list(loader.file['uns'].keys()) if 'uns' in loader.file else [],
                       'layers':list(loader.file['layers'].keys()) if 'layers' in loader.file else [],
                       'X_value_range':data_range,'sample_integer_fraction':float(np.mean(sample==np.floor(sample))),
                       'measurement_scale':'source X as stored; no count, log-fold-change or significance interpretation inferred',
                       'batch_adjustment':'none; same declared pooled control definition as legacy, no invented batch pairing'}
    np.savez_compressed(out/'joung_continuous_response.npz',delta=raw_delta,control_mean=(sums[0]/counts[0]).astype(np.float32),
                        cell_counts=counts[1:],control_count=counts[0],tf_hgnc_ids=np.asarray(tf_ids),
                        measured_variables=variable_labels,excluded_self_coordinates=np.asarray(excluded_self,dtype=np.int64))
    profiles = {'joung_incoming':incoming,'joung_outgoing':outgoing}
    coverage = {'joung_incoming':incoming_mask,'joung_outgoing':outgoing_mask}
    for name,x in profiles.items():
        np.savez_compressed(out/(name+'.npz'),E=x,coverage=coverage[name],hgnc_ids=ids,
                            columns=np.asarray(tf_ids) if name.endswith('incoming') else variable_labels)
    base.save_json(out/'joung_identifier_mapping.json',{'TF_labels':resolved_labels,
        'variables':[{'label':label,'hgnc_id':hid,'resolution':mode} for label,(hid,mode) in zip(variable_labels,mapped_variables)],
        'ambiguous_measured_gene_ids':{h:cc for h,cc in by_id.items() if len(cc)>1}})
    diagnostics = {'source':source_meta,'eligible_TFs':len(tf_ids),'control_cells':int(counts[0]),
        'retained_TF_cells':int(counts[1:].sum()),'excluded_or_low_count_cells':int(np.sum(codes<0)),
        'TF_count_range':[int(counts[1:].min()),int(counts[1:].max())],
        'profiles':{k:{'shape':list(x.shape),'covered_rows':int(coverage[k].sum()),'missing_entries':int(np.isnan(x).sum())} for k,x in profiles.items()},
        'response_absmax':float(np.abs(raw_delta).max()),'self_entries_excluded':len(excluded_self),
        'independent_aggregation_max_abs_difference':float(np.abs(sums[:,reference_columns]-reference).max()),
        'source_hash':JOUNG_SHA,'thresholding':False,'signed_continuous_values':True}
    base.save_json(out/'joung_diagnostics.json',diagnostics); base.log('JOUNG_PROFILES',diagnostics)
    del sums,delta,model_delta; gc.collect()
    return profiles,coverage


def profile_kernel(x, coverage: np.ndarray, fit: np.ndarray, out: Path, name: str):
    """FIT-only scaling, explicit missingness and fixed per-view total energy."""
    if sp.issparse(x):
        x = sp.hstack((x,sp.csr_matrix(coverage.astype(np.float64)[:,None])),format='csr')
        f = x[fit]; mean = np.asarray(f.mean(0)).ravel()
        variance = np.maximum(np.asarray(f.power(2).mean(0)).ravel()-mean*mean,0.)
        std = np.sqrt(variance)
        floor = max(1e-6,.01*float(np.sqrt(np.mean(variance))))
        inv = np.where(std>1e-6,1/np.maximum(std,floor),0.)
        scaled = x.multiply(inv).tocsr(); mu = mean*inv
        off = np.asarray(scaled@mu).ravel()
        kernel = (scaled@scaled[fit].T).toarray()
        kernel -= off[:,None]; kernel -= off[fit][None,:]; kernel += mu@mu
        observed = np.full(x.shape[1],len(fit),dtype=int)
    else:
        x = np.column_stack((x,coverage.astype(np.float32)))
        f = x[fit].astype(np.float64); valid = np.isfinite(f)
        observed = valid.sum(0); safe = np.where(valid,f,0.)
        mean = safe.sum(0)/np.maximum(observed,1)
        variance = np.maximum((safe*safe).sum(0)/np.maximum(observed,1)-mean*mean,0.)
        std = np.sqrt(variance); floor = max(1e-6,.01*float(np.sqrt(np.mean(variance))))
        inv = np.where((std>1e-6)&(observed>1),1/np.maximum(std,floor),0.)
        z = np.where(np.isfinite(x),(x-mean)*inv,0.).astype(np.float32)
        prior.precise(); zt = prior.tensor(z); zt = zt-zt[fit].mean(0,keepdim=True)
        kernel = (zt@zt[fit].T).cpu().numpy().astype(np.float64)
        del zt,z,f,safe,valid; torch.cuda.empty_cache()
    energy = float(np.trace(kernel[fit])/len(fit))
    factor = 128./energy if energy>1e-12 else 0.
    kernel = (kernel*factor).astype(np.float32)
    if not np.isfinite(kernel).all():
        raise ValueError('nonfinite normalized evidence kernel')
    np.savez_compressed(out/(name+'_normalizer.npz'),mean=mean,std=std,inverse_scale=inv,observed_fit_counts=observed,
                        feature_scale_floor=floor,kernel_energy_before=energy,kernel_multiplier=factor)
    return kernel, {'shape':list(x.shape),'active_features':int(np.count_nonzero(inv)),
        'covered_FIT_rows':int(coverage[fit].sum()),'mean_squared_FIT_norm_before':energy,
        'energy_after':float(np.trace(kernel[fit])/len(fit)),'scale_floor':floor}


def build(out: Path, ids: np.ndarray, rows: dict):
    out.mkdir(parents=True,exist_ok=True)
    store = Sources(out); registry = Registry(store.get('download_hgnc_complete_set','source'))
    for hid in ids:
        if str(hid) not in registry.symbols:
            raise ValueError('benchmark ID absent from pinned global approved registry: '+str(hid))
    kernels = {}; diagnostics = {}
    for source,fn in [('curated',curated_profiles),('joung',joung_profiles)]:
        profiles,masks = fn(store,registry,ids,out)
        parts = []; reports = {}
        for view in ('incoming','outgoing'):
            name = source+'_'+view
            k,diag = profile_kernel(profiles[name],masks[name],rows['fit'],out,name)
            diag['coverage_by_split'] = {s:int(masks[name][ii].sum()) for s,ii in rows.items()}
            reports[name] = diag; parts.append(k)
        kernels[source] = parts[0]+parts[1]
        np.savez_compressed(out/(source+'_kernel.npz'),K=kernels[source],hgnc_ids=ids,fit_rows=rows['fit'])
        diagnostics[source] = reports
        del profiles,parts; gc.collect()
    base.save_json(out/'feature_diagnostics.json',diagnostics)
    base.log('SOURCE_KERNELS', diagnostics)
    return kernels,diagnostics
