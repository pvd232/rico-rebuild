"""Broad measured-gene Joung profiles from raw/X of the SAME pinned H5AD.

raw/X is a source matrix name, not a claim of unnormalized counts. Preserve its
units without a new log transform. Shared curated profiles and normalizers stay
unchanged. The earlier X experiment remains immutable and separately identified.
"""
from __future__ import annotations
import gc
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

from rico.data.fast_h5ad import FastH5ADLoader
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import regulatory_source_features as shared


def decode(x):
    return x.decode() if isinstance(x,bytes) else str(x)


def raw_chunk(node,start,stop,n_vars):
    if isinstance(node,h5py.Dataset):
        return np.asarray(node[start:stop],dtype=np.float64)
    ptr=np.asarray(node['indptr'][start:stop+1],dtype=np.int64);lo,hi=int(ptr[0]),int(ptr[-1])
    return sp.csr_matrix((np.asarray(node['data'][lo:hi],dtype=np.float64),
                          np.asarray(node['indices'][lo:hi],dtype=np.int64),ptr-lo),shape=(stop-start,n_vars))


def joung_profiles(store,registry,ids,out):
    path=store.get('decompress_joung_tfatlas','decompressed_source')
    if store.used['decompress_joung_tfatlas/decompressed_source']['identity']['sha256']!=shared.JOUNG_SHA:
        raise ValueError('wrong Joung source')
    with FastH5ADLoader(path) as loader:
        if 'raw/X' not in loader.file or 'raw/var' not in loader.file:
            raise ValueError('required broader measured source is absent')
        node=loader.file['raw/X'];var=loader.file['raw/var'];key=decode(var.attrs.get('_index','_index'))
        variables=np.asarray([decode(x) for x in var[key][:]],dtype=str)
        n_gene=len(variables)
        shape=node.shape if isinstance(node,h5py.Dataset) else tuple(node.attrs['shape'])
        if tuple(shape)!=(loader.n_obs,n_gene) or len(set(variables.tolist()))!=n_gene:
            raise ValueError('raw source axes inconsistent or native variable labels duplicated')
        labels=loader.read_obs_column('TF').astype(str)
        resolved_labels={label:registry.tf(label) for label in sorted(set(labels.tolist()))}
        cell_ids=np.asarray([resolved_labels[label][0] or '' for label in labels],dtype=str)
        counts_by_id=Counter(cell_ids.tolist())
        tf_ids=sorted(h for h,n in counts_by_id.items() if h not in ('','__CONTROL__') and n>=20)
        groups={h:i+1 for i,h in enumerate(tf_ids)};groups['__CONTROL__']=0
        codes=np.asarray([groups.get(h,-1) for h in cell_ids],dtype=np.int64)
        counts=np.bincount(codes[codes>=0],minlength=len(groups))
        if counts[0]==0 or not tf_ids:raise ValueError('no control or eligible TFs')
        sums=np.zeros((len(groups),n_gene),np.float64)
        check_columns=np.unique(np.linspace(0,n_gene-1,min(9,n_gene),dtype=int))
        reference=np.zeros((len(groups),len(check_columns)),np.float64)
        value_range=[float('inf'),float('-inf')];sample=None
        for start in range(0,loader.n_obs,1024):
            stop=min(start+1024,loader.n_obs);x=raw_chunk(node,start,stop,n_gene)
            values=x.data if sp.issparse(x) else x
            if not np.isfinite(values).all():raise ValueError('nonfinite raw source values')
            if values.size:
                value_range[0]=min(value_range[0],float(values.min()));value_range[1]=max(value_range[1],float(values.max()))
            if sample is None:sample=np.asarray(values).ravel()[:10000].copy()
            c=codes[start:stop];good=np.flatnonzero(c>=0)
            membership=sp.csr_matrix((np.ones(len(good)),(c[good],good)),shape=(len(groups),stop-start))
            partial=membership@x
            if sp.issparse(partial):
                coo=partial.tocoo();sums[coo.row,coo.col]+=coo.data
            else:sums+=partial
            selected=x[:,check_columns].toarray() if sp.issparse(x) else x[:,check_columns]
            for j in range(len(check_columns)):
                reference[:,j]+=np.bincount(c[good],weights=selected[good,j],minlength=len(groups))
            if start%(1024*8)==0:base.log('JOUNG_RAW_AGGREGATION',{'cells_done':stop,'cells_total':loader.n_obs,'variables':n_gene,'TFs':len(tf_ids)})
        np.testing.assert_allclose(sums[:,check_columns],reference,rtol=1e-11,atol=1e-9)
        # Establish what the two source matrices represent without assuming raw means counts.
        overlap_reconstruction={'available':False}
        native_lookup={v:i for i,v in enumerate(variables)}
        old_variables=loader.var_names.astype(str)
        if all(v in native_lookup for v in old_variables[:128]) and 'mean' in loader.var_keys and 'std' in loader.var_keys:
            ix=np.asarray([native_lookup[v] for v in old_variables[:128]],dtype=int)
            raw_sample=raw_chunk(node,0,min(32,loader.n_obs),n_gene)
            raw_sample=raw_sample[:,ix].toarray() if sp.issparse(raw_sample) else raw_sample[:,ix]
            mean=loader.read_var_column('mean')[:128].astype(float)
            std=loader.read_var_column('std')[:128].astype(float)
            reconstructed=np.minimum((raw_sample-mean)/np.maximum(std,1e-30),10.)
            actual=np.asarray(loader.file['X'][:len(raw_sample),:128],dtype=float)
            overlap_reconstruction={'available':True,'tested_shape':list(actual.shape),
                 'rule':'(raw/X - stored X var mean) / stored X var std, clipped above at 10',
                 'max_abs_error':float(np.max(np.abs(reconstructed-actual))),
                 'rmse':float(np.sqrt(np.mean((reconstructed-actual)**2)))}
        delta=(sums[1:]/counts[1:,None]-sums[0:1]/counts[0]).astype(np.float32)
        model_delta=delta.copy();tf_index={h:i for i,h in enumerate(tf_ids)}
        mapped=[registry.resolve(v) for v in variables];by_id=defaultdict(list)
        for col,(hid,mode) in enumerate(mapped):
            if hid is not None:by_id[hid].append(col)
        unique={h:cc[0] for h,cc in by_id.items() if len(cc)==1}
        excluded=[]
        for h,i in tf_index.items():
            for col in by_id.get(h,[]):model_delta[i,col]=np.nan;excluded.append((i,col))
        incoming=np.full((len(ids),len(tf_ids)),np.nan,np.float32)
        outgoing=np.full((len(ids),n_gene),np.nan,np.float32)
        mi=np.zeros(len(ids),bool);mo=np.zeros(len(ids),bool)
        for i,h in enumerate(ids):
            if h in unique:incoming[i]=model_delta[:,unique[h]];mi[i]=True
            if h in tf_index:outgoing[i]=model_delta[tf_index[h]];mo[i]=True
        source_meta={'shape':[loader.n_obs,n_gene],'matrix_key':'raw/X','variable_axis':'raw/var',
                     'storage':'dense' if isinstance(node,h5py.Dataset) else 'csr','obs_fields':list(loader.obs_keys),
                     'var_fields':list(var.keys()),'value_range':value_range,
                     'sample_integer_fraction':float(np.mean(sample==np.floor(sample))),
                     'measurement_scale':'broader source raw/X as stored, no additional normalization or log transform; not asserted raw counts',
                     'processed_X_shape':[loader.n_obs,loader.n_vars],'processed_X_reconstruction':overlap_reconstruction,
                     'batch_adjustment':'none; same declared pooled controls and cells as the processed-X comparison'}
    np.savez_compressed(out/'joung_continuous_response.npz',delta=delta,control_mean=(sums[0]/counts[0]).astype(np.float32),
                        cell_counts=counts[1:],control_count=counts[0],tf_hgnc_ids=np.asarray(tf_ids),
                        measured_variables=variables,excluded_self_coordinates=np.asarray(excluded,dtype=np.int64))
    profiles={'joung_incoming':incoming,'joung_outgoing':outgoing};coverage={'joung_incoming':mi,'joung_outgoing':mo}
    for name,x in profiles.items():
        np.savez_compressed(out/(name+'.npz'),E=x,coverage=coverage[name],hgnc_ids=ids,
                            columns=np.asarray(tf_ids) if name.endswith('incoming') else variables)
    base.save_json(out/'joung_identifier_mapping.json',{'TF_labels':resolved_labels,
        'variables':[{'label':label,'hgnc_id':hid,'resolution':mode} for label,(hid,mode) in zip(variables,mapped)],
        'ambiguous_measured_gene_ids':{h:cc for h,cc in by_id.items() if len(cc)>1}})
    diagnostics={'source':source_meta,'eligible_TFs':len(tf_ids),'control_cells':int(counts[0]),
        'retained_TF_cells':int(counts[1:].sum()),'excluded_or_low_count_cells':int(np.sum(codes<0)),
        'TF_count_range':[int(counts[1:].min()),int(counts[1:].max())],
        'profiles':{k:{'shape':list(x.shape),'covered_rows':int(coverage[k].sum()),'missing_entries':int(np.isnan(x).sum())} for k,x in profiles.items()},
        'response_absmax':float(np.abs(delta).max()),'self_entries_excluded':len(excluded),
        'independent_aggregation_max_abs_difference':float(np.abs(sums[:,check_columns]-reference).max()),
        'source_hash':shared.JOUNG_SHA,'thresholding':False,'signed_continuous_values':True}
    base.save_json(out/'joung_diagnostics.json',diagnostics);base.log('JOUNG_RAW_PROFILES',diagnostics)
    del sums,model_delta;gc.collect()
    return profiles,coverage


def build(out:Path,ids:np.ndarray,rows:dict):
    out.mkdir(parents=True,exist_ok=True)
    store=shared.Sources(out);registry=shared.Registry(store.get('download_hgnc_complete_set','source'))
    for hid in ids:
        if str(hid) not in registry.symbols:raise ValueError('benchmark ID absent from global registry')
    kernels={};diagnostics={}
    for source,fn in [('curated',shared.curated_profiles),('joung',joung_profiles)]:
        profiles,masks=fn(store,registry,ids,out);parts=[];reports={}
        for view in ('incoming','outgoing'):
            name=source+'_'+view;k,diag=shared.profile_kernel(profiles[name],masks[name],rows['fit'],out,name)
            diag['coverage_by_split']={s:int(masks[name][ii].sum()) for s,ii in rows.items()}
            reports[name]=diag;parts.append(k)
        kernels[source]=parts[0]+parts[1]
        np.savez_compressed(out/(source+'_kernel.npz'),K=kernels[source],hgnc_ids=ids,fit_rows=rows['fit'])
        diagnostics[source]=reports;del profiles,parts;gc.collect()
    base.save_json(out/'feature_diagnostics.json',diagnostics);base.log('SOURCE_RAW_KERNELS',diagnostics)
    return kernels,diagnostics
