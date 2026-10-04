"""Replay every fitted modern family stage from pinned biological derivatives."""
from __future__ import annotations
import numpy as np
import torch
from rico.experiments.archive import direct_mil_modern_family as m
c=m.c

def replay(builder):
    from types import SimpleNamespace
    args=SimpleNamespace(out=builder);x=c.load(builder/'sources/source_arrays.npz');e=c.load(builder/'sources/esmc_embeddings.npz');expected=c.load(builder/'primitive_features.npz');tr=builder/'transforms';errors={};p={}
    for name,value,mask in [('go',x['go_raw'],expected['go_mask']),('ppi',x['interaction_raw'],expected['ppi_mask']),('esm',e['E'],expected['esm_mask']),('interaction256',m.l2(x['interaction_raw']),None),('interaction32',m.l2(x['interaction_raw']),None)]:
        fn={'go':'go256','ppi':'ppi256','esm':'esm256'}.get(name,name);out=m.apply_pca(value,tr/(fn+'.npz'))
        if mask is not None:out[~mask]=0
        np.testing.assert_array_equal(out,expected[name]);p[name]=out;errors[name]=float(abs(out-expected[name]).max())
    p['sequence_composite']=np.concatenate([m.l2(p['go']),m.l2(p['ppi']),m.l2(p['esm']),expected['esm_mask'][:,None].astype(np.float32)],1);np.testing.assert_array_equal(p['sequence_composite'],expected['sequence_composite'])
    state=torch.load(builder/'shared_encoder.pt',map_location='cpu',weights_only=False);model=m.SharedEncoder(state['structured_dims'],state['alpha_dims']).to('cuda');model.load_state_dict(state['state_dict']);model.eval();st,al=m.shared_inputs(args)
    with torch.no_grad():shared=model(st,al).cpu().numpy()
    old=c.load(builder/'shared_embedding.npz')['E'];np.testing.assert_array_equal(shared,old);errors['shared_encoder']=float(abs(shared-old).max());del model,st,al
    ag=np.concatenate([m.apply_pca(shared,tr/'shared96.npz'),np.ones((len(shared),1),np.float32)],1)
    rnamask=np.linalg.norm(x['rna_raw'],axis=1)>0;rna=m.apply_pca(x['rna_raw'],tr/'rna128.npz');rna[~rnamask]=0
    r=c.load(tr/'rna_completion.npz');prediction=((shared-r['mean'])/r['std'])@r['beta'];rna[~rnamask]=prediction[~rnamask]
    graph=x['grn_src'].copy()
    if not x['grn_src_mask'].all():
        r=c.load(tr/'graph_completion.npz');graph[~x['grn_src_mask']]=(((shared-r['mean'])/r['std'])@r['beta'])[~x['grn_src_mask']]
    blocks=[ag,p['sequence_composite'],m.l2(rna),m.l2(graph),p['interaction256']];names=c.panel.read_json(builder/'family_build.json')['names'];old=c.load(builder/'family_source_blocks.npz')
    for name,value in zip(names,blocks):np.testing.assert_array_equal(value,old[name]);errors[name]=float(abs(value-old[name]).max())
    raw=np.concatenate(blocks,1);r=c.load(tr/'grouped_ridge.npz');z=(raw-r['mean'])/r['std'];coeff=np.concatenate([z,np.ones((len(z),1),np.float32)],1)@r['beta'];fam=(m.apply_pca(coeff,tr/'family144.npz')-r['family_mean'])/r['family_std'];inter=(p['interaction32']-r['interaction_mean'])/r['interaction_std'];saved=c.load(builder/'descriptor.npz')
    for split,sl in {'fit':slice(0,1427),'tune':slice(1427,1784),'hold':slice(1784,None)}.items():
        for name,value in [('family',fam),('interaction',inter),('predicted_coefficients',coeff)]:np.testing.assert_array_equal(value[sl],saved[name+'_'+split]);errors[name+'_'+split]=float(abs(value[sl]-saved[name+'_'+split]).max())
    return {'verified':True,'max_absolute_error':max(errors.values()),'errors':errors,'builder':str(builder),'descriptor_sha256':c.base.sha(builder/'descriptor.npz'),'scope':'primitive PCA transforms from source arrays and saved ESM external-model embeddings; shared encoder from raw AlphaGenome; learned RNA completion; all five source blocks; grouped ridge; final144+32 descriptor'}
