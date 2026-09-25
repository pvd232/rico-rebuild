"""Small deterministic structural tests; real-data L4 smoke is a separate gate."""
import pytest
import torch
from dataclasses import replace
from rico.research.architecture_sweep.model import Config, UpgradeModel, ContextSelector, TypedLayer, response_loss
from rico.research.architecture_sweep.configs import suite, specification


def fixture():
    n,g,r=12,9,3
    adj=torch.eye(n).roll(1,0);adj.fill_diagonal_(0)
    candidates=torch.stack([torch.tensor([i]+[j for j in range(n) if j!=i]) for i in range(8)])
    induced=adj[candidates[:,:,None],candidates[:,None,:]]
    return dict(blocks=[torch.randn(n,7),torch.randn(n,5)],block_names=['a','b'],
        operators=[adj.to_sparse() for _ in range(3)],relation_names=['ppi','reg_activation_forward','reg_activation_reverse'],
        candidate_nodes=candidates,candidate_valid=torch.ones_like(candidates,dtype=torch.bool),
        query_lookup=torch.arange(n),induced=[induced for _ in range(3)],
        root_regulator=torch.tensor([0,1,2]+[-1]*9),regulator_graph=torch.zeros(r,r),
        mean=torch.zeros(g),output_scale=torch.ones(g),edge_tf=torch.tensor([0,0,1,2]),
        edge_gene=torch.tensor([0,3,4,6]),edge_sign=torch.tensor([1.,-1.,1.,-1.]),
        clean_identity=torch.randn(n,64))


def make(cfg,p):
    return UpgradeModel(cfg,[7,5],p['relation_names'],3,p['edge_tf'],p['edge_gene'],p['edge_sign'],9)


@pytest.mark.parametrize('representation',['linear','mlp','regulatory','heterogeneous','frozen_identity'])
@pytest.mark.parametrize('head',['retrieval','empirical','signed'])
def test_all_representation_response_contracts(representation,head):
    torch.set_num_threads(1);torch.manual_seed(4);p=fixture()
    cfg=Config(representation=representation,head=head,hidden=16,block_hidden=8)
    model=make(cfg,p);rows=torch.tensor([0,1]);kw={}
    if head=='retrieval':kw=dict(bank_rows=torch.arange(5),bank_values=torch.randn(5,9),bank_response=torch.randn(5,64))
    pred,aux=model(p,rows,torch.randn(2,20),**kw)
    assert pred.shape==(2,9) and torch.isfinite(pred).all()
    response_loss(pred,torch.randn(2,9),torch.ones(9)).mean().backward()
    assert any(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum()>0 for x in model.parameters())
    if 'weights' in aux:assert aux['weights'][0,0]==0 and aux['weights'][1,1]==0
    if model.reg:
        matrix=model.reg.matrix()
        assert (matrix[p['edge_tf'],p['edge_gene']]*p['edge_sign']>=0).all()
        assert int((matrix!=0).sum())==4
        assert (aux['activities'][:,[0,1]].diag()<0).all()


@pytest.mark.parametrize('mode',['gumbel','rl','greedy','random'])
def test_sparse_budget_root_and_missing_neighbors(mode):
    torch.manual_seed(91);selector=ContextSelector(16,3)
    h=torch.randn(5,12,16,requires_grad=True);valid=torch.ones(5,12,dtype=torch.bool)
    valid[1,2:]=False;valid[2,1:]=False
    mask,lp,entropy=selector(h,valid,mode)
    torch.testing.assert_close(mask.sum(1),torch.tensor([4.,2.,1.,4.,4.]))
    assert (mask[:,0]==1).all() and torch.isfinite(lp).all()
    if mode=='rl':
        (lp*torch.arange(5.)).sum().backward()
        assert selector.query.weight.grad.abs().sum()>0


@pytest.mark.parametrize('attention',[False,True])
def test_unselected_nodes_cannot_message(attention):
    torch.manual_seed(13)
    layer=TypedLayer(16,1,0.,attention);layer.eval()
    x=torch.randn(2,4,16);adj=torch.ones(2,4,4)
    gate=torch.tensor([[1.,1.,0.,0.],[1.,0.,1.,0.]])
    changed=x.clone();changed[gate==0]+=10000
    torch.testing.assert_close(layer(x,[adj],gate),layer(changed,[adj],gate),atol=1e-6,rtol=1e-6)


def test_free_and_soft_have_matched_signed_initialization():
    p=fixture();models=[make(Config(head='signed',sign_mode=mode),p) for mode in ('signed','free','soft')]
    torch.testing.assert_close(models[0].reg.matrix(),models[1].reg.matrix())
    torch.testing.assert_close(models[0].reg.matrix(),models[2].reg.matrix())


def test_root_intervention_does_not_invent_other_drives():
    p=fixture();cfg=Config(head='signed',activity_mode='intervention',recurrent=True)
    model=make(cfg,p)
    _,act=model.reg(torch.randn(2,64),torch.tensor([0,1]),torch.zeros(3,3))
    assert act[0,0]<0 and act[1,1]<0
    assert act[0,1:].abs().sum()==0 and act[1,[0,2]].abs().sum()==0


def test_finite_complete_no_ensemble_grid():
    values=suite();spec=specification()
    assert len(values)==146 and len({c.name for c in values})==146
    assert spec['fits']==438 and spec['core_fits']==216 and spec['extension_fits']==216
    assert all(c.head in ('retrieval','signed','empirical') for c in values)
    assert any(c.selector=='rl' for c in values)
    assert any(c.recurrent and c.activity_mode=='intervention' for c in values)


def test_alphagenome_ablation_has_same_capacity():
    p=fixture();counts=[]
    for level in ('off','tf','multimodal'):
        model=make(Config(representation='heterogeneous',head='signed',alphagenome=level),p)
        counts.append(sum(x.numel() for x in model.parameters()))
    assert len(set(counts))==1


def test_coupled_decoder_is_one_factorization_with_local_signs():
    from rico.research.architecture_sweep.configs import coupled_suite
    assert len(coupled_suite())*3==72
    p=fixture();cfg=Config(head='signed',free_programs=4)
    model=make(cfg,p);z=torch.randn(2,64)
    pred,a=model.reg(z,torch.tensor([0,1]))
    matrix=model.reg.matrix()
    assert matrix.shape==(7,9) and a.shape==(2,7)
    torch.testing.assert_close(pred,a@matrix)
    assert (matrix[p['edge_tf'],p['edge_gene']]*p['edge_sign']>=0).all()
    pred.square().mean().backward()
    assert model.reg.free_readout.grad.abs().sum()>0
    assert model.reg.edge_magnitude.grad.abs().sum()>0
    assert model.empirical is None and model.clip is None
