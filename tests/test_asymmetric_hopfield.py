"""Contract tests for the frozen asymmetric model."""
import numpy as np
import torch
from rico.domain.asymmetric_hopfield import views, weights


def test_query_has_no_privileged_blocks():
    f=torch.randn(4,64);q=views(f)
    assert q.shape==(4,192)
    assert torch.count_nonzero(q[:,:128])==0
    torch.testing.assert_close(q[:,128:],f)


def test_only_fit_key_has_observed_response():
    f=torch.randn(4,64);r=torch.randn(4,64);k=views(f,r)
    assert torch.count_nonzero(k[:,:64])==0
    torch.testing.assert_close(k[:,64:128],r)
    torch.testing.assert_close(k[:,128:],f)


def test_distribution_support_and_normalization():
    s=torch.tensor([[.1,.4,.2],[.2,.3,.7]])
    w=weights(s,{'topk':2,'regime':'fixed_040'})
    torch.testing.assert_close(w.sum(1),torch.ones(2))
    assert torch.equal((w>0).sum(1),torch.tensor([2,2]))
    ref=np.exp(np.array([.4,.2])/.04);ref/=ref.sum()
    np.testing.assert_allclose(w[0,[1,2]].numpy(),ref,rtol=1e-6)
