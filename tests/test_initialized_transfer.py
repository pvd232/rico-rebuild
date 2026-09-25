"""Exact identity initialization, gradients, and single-model contracts."""
import numpy as np
import torch
from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.asymmetric_hopfield import views
from rico.domain.asymmetric_calibrated import calibrated_weights
from rico.research.matched_identity.inputs import graphs
from rico.research.initialized_transfer.model import CONFIGS,Config,Model

def fixture():
    torch.set_num_threads(1);torch.manual_seed(83);n=9
    p=graphs({'ids':np.arange(n),'operators':[torch.eye(n).roll(1,0).to_sparse()],
       'blocks':[torch.randn(n,7),torch.randn(n,5)],'clean_identity':torch.randn(n,64),
       'rows':{'fit':torch.arange(5),'tune':torch.arange(5,7),'hold':torch.arange(7,9)},
       'fit_response':torch.randn(5,64),'fit_values':torch.randn(5,11),
       'tune_shift':torch.randn(2,11),'hold_shift':torch.randn(2,11)})
    h=HopfieldEncoder(192,384,128)
    return p,{'state_dict':h.state_dict(),'policy':{'epoch':50,'topk':5,'regime':'adaptive_moderate'}}

def test_all_models_initially_equal_single_incumbent():
    p,saved=fixture();reference=HopfieldEncoder(192,384,128);reference.load_state_dict(saved['state_dict']);reference.eval()
    with torch.no_grad():
        k=reference(views(p['clean_identity'][:5],p['fit_response']))
        q=reference(views(p['clean_identity'][5:7]))
        expected=calibrated_weights(q@k.T,saved['policy'])@p['fit_values']+p['tune_shift']
    for cfg in CONFIGS:
        m=Model(cfg,p,saved);m.eval()
        z,delta=m.identity(p);torch.testing.assert_close(z,p['clean_identity'],rtol=0,atol=0)
        assert torch.count_nonzero(delta)==0
        torch.testing.assert_close(m.predict(p,'tune',saved['policy']),expected,rtol=0,atol=0)
        assert len([x for x in m.modules() if isinstance(x,HopfieldEncoder)])==1

def test_gradients_reach_graph_after_zero_start():
    p,saved=fixture();m=Model(Config('test',depth=2,shortcuts=True),p,saved)
    opt=torch.optim.AdamW([x for x in m.parameters() if x.requires_grad],lr=.001)
    for _ in range(2):
        opt.zero_grad();z,_=m.identity(p);loss=(z[:5]-torch.randn(5,64)).square().mean();loss.backward();opt.step()
    assert any(x.grad is not None and x.grad.abs().sum()>0 for x in m.layers.parameters())
    assert all(x.grad is None for x in m.hop.parameters())
    assert len({c.name for c in CONFIGS})==len(CONFIGS)
