import numpy as np
import torch
from rico.research.matched_identity.encoder import ARMS,IdentityEncoder,segment_softmax
from rico.research.matched_identity.inputs import graphs

def test_segment_probability():
    target=torch.tensor([0,0,1,1]);x=torch.tensor([1.,2.,3.,4.],requires_grad=True)
    p=segment_softmax(x,target,2)
    torch.testing.assert_close(torch.zeros(2).index_add(0,target,p),torch.ones(2))
    (p*torch.arange(4)).sum().backward();assert torch.isfinite(x.grad).all()

def test_all_identity_paths_and_provenance():
    torch.set_num_threads(1);torch.manual_seed(21);n=9
    a=torch.eye(n).roll(1,0).to_sparse();b=torch.eye(n).roll(2,0).to_sparse()
    p=graphs({'ids':np.arange(n),'operators':[a,b],
        'blocks':[torch.randn(n,7),torch.randn(n,5)],
        'clean_identity':torch.randn(n,64),'rows':{'fit':torch.arange(5)}})
    dst,src,f=p['union'];assert len(set((dst*n+src).tolist()))==len(dst)
    assert set(torch.unique(f).tolist()) <= {0.,1.}
    for arm in ARMS:
        model=IdentityEncoder(arm,[7,5],n,2,4);z=model(p)
        assert z.shape==(n,64) and torch.isfinite(z).all()
        if arm.name=='baseline':torch.testing.assert_close(z,p['clean_identity'])
        else:
            z[:5].square().mean().backward()
            assert any(x.grad is not None and x.grad.abs().sum()>0 for x in model.parameters())

def test_genomic_pooling_and_strand():
    from rico.research.matched_identity.ag_extract import pool_window
    array=np.arange(8192,dtype=np.float32)[:,None]
    f=pool_window(array,0,16384,'+')
    np.testing.assert_allclose(f,np.arange(16)*8+3.5)
    np.testing.assert_allclose(pool_window(array,0,16384,'-'),f[::-1])
    shifted=pool_window(array,64,16448,'+')
    np.testing.assert_allclose(shifted,f+.5)
