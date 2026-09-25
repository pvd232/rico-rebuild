import torch
from rico.domain.asymmetric_hopfield import weights, REGIMES
from rico.domain.asymmetric_calibrated import calibrated_weights, adapted


def test_zero_bonus_reproduces_original():
    torch.manual_seed(2);sim=torch.randn(7,11)
    for regime in REGIMES:
        p={'topk':4,'regime':regime[0]}
        assert torch.equal(weights(sim,p),calibrated_weights(sim,p))


def test_adaptation_never_creates_privileged_query_blocks():
    q=torch.zeros(5,192);q[:,128:]=torch.randn(5,64)
    out=adapted(q,{'family_scale':2.,'response_scale':4.})
    assert torch.count_nonzero(out[:,:128])==0
    assert torch.equal(q[:,128:]*2,out[:,128:])
    assert torch.count_nonzero(q[:,:128])==0


def test_zero_adapter_change_is_exact():
    x=torch.randn(7,192)
    assert torch.equal(x,adapted(x,{'family_scale':1.,'response_scale':1.}))


def test_score_bias_not_a_donor_exclusion():
    sim=torch.tensor([[.1,.3,.2]]);bonus=torch.tensor([[.4,0.,0.]])
    p={'topk':3,'regime':'adaptive_moderate'}
    a=calibrated_weights(sim,p);b=calibrated_weights(sim,p,bonus)
    assert b[0,0]>a[0,0]
    assert (b>0).all()
    torch.testing.assert_close(b.sum(1),torch.ones(1))
