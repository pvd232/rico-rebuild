"""Tests use synthetic arrays only; real-source SHA and metadata gates run on L4."""
import importlib.util,json,os,tempfile,unittest
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('ag_exact',ROOT/'src/rico/experiments/regulatory_upgrade_alphagenome_exact.py')
ag=importlib.util.module_from_spec(spec);spec.loader.exec_module(ag)

class Contracts(unittest.TestCase):
    def test_fit_pca_ignores_out_of_sample_features(self):
        x=np.random.default_rng(13).normal(size=(16,20)).astype(np.float32)
        coverage=np.ones(16,bool);coverage[3]=False;x[3]=0;x[6,5]=np.nan;fit=np.arange(10)
        with tempfile.TemporaryDirectory() as d:
            a=ag.pca(x,coverage,fit,Path(d)/'a.npz',9,'cpu',6)
            changed=x.copy();changed[10:]*=1000
            b=ag.pca(changed,coverage,fit,Path(d)/'b.npz',9,'cpu',6)
            np.testing.assert_array_equal(a[:10],b[:10]);self.assertTrue(np.isfinite(a).all());self.assertFalse(a[3].any())
            with np.load(Path(d)/'a.npz') as aa,np.load(Path(d)/'b.npz') as bb:
                for name in ('mean','scale','projection','projection_scale','fit_rows'):
                    np.testing.assert_array_equal(aa[name],bb[name])

    def test_equal_width_and_masked_ablations(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bundle=root/'bundle';bundle.mkdir();data=root/'data';data.mkdir();ids=np.array(['HGNC:1','HGNC:2','HGNC:3'])
            raw={k:np.ones((3,66),np.float32)*(i+1) for i,k in enumerate(ag.MODALITIES)}
            np.savez_compressed(bundle/'blocks.npz',ids=ids,**raw)
            ag.save(bundle/'bundle.json',{'source_sha256':ag.SOURCE_SHA,'files':{'blocks.npz':ag.sha(bundle/'blocks.npz')},'base_prepared_sha256':'fixture'})
            ag.save(data/'prepared_receipt.json',{'prepared_sha256':'fixture'})
            old=os.environ.get('RICO_ALPHAGENOME_BUNDLE');os.environ['RICO_ALPHAGENOME_BUNDLE']=str(bundle)
            try:
                all_packs=[]
                for level in ag.LEVELS:
                    pack=ag.attach({'ids':ids,'blocks':[torch.ones(3,6)]},level,data)
                    all_packs.append(pack)
                self.assertEqual([[x.shape[1] for x in p['blocks']] for p in all_packs],[[6,66,66,66,66,66]]*3)
                self.assertTrue(all(not b.any() for b in all_packs[0]['blocks'][1:]))
                self.assertTrue(all_packs[1]['blocks'][1].any());self.assertTrue(all(not b.any() for b in all_packs[1]['blocks'][2:]))
                self.assertTrue(all(b.any() for b in all_packs[2]['blocks'][1:]))
                with (bundle/'blocks.npz').open('ab') as f:f.write(b'corruption')
                with self.assertRaises(ValueError):ag.attach({'ids':ids,'blocks':[torch.ones(3,6)]},'tf',data)
            finally:
                if old is None:os.environ.pop('RICO_ALPHAGENOME_BUNDLE',None)
                else:os.environ['RICO_ALPHAGENOME_BUNDLE']=old

if __name__=='__main__':unittest.main()
