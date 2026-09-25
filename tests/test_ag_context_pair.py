import copy
import numpy as np
import pytest
import torch
from rico.research.ag_context_pair.attention import OrderedAttention, ordered_graph
from rico.research.ag_context_pair.inputs import level, MODALITIES
from rico.research.ag_context_pair.model import Model, Config
from rico.domain.hopfield.model import HopfieldEncoder


def fixture():
    torch.manual_seed(871)
    n=10
    dst=torch.arange(n).repeat_interleave(n)
    src=torch.arange(n).repeat(n)
    graph=ordered_graph((dst,src,torch.randn(n*n,3)),n)
    p={'blocks':[torch.randn(n,8),torch.randn(n,6)],'clean_identity':torch.randn(n,64),
       'union':graph,'union_shortcuts':graph,'rewired':graph,
       'rows':{'fit':torch.arange(4),'tune':torch.arange(4,6),'hold':torch.arange(6,8)},
       'perturbation_mask':torch.arange(n)<8,
       'ag_blocks':{m:torch.randn(n,66) for m in MODALITIES},
       'fit_response':torch.randn(4,64),'fit_values':torch.randn(4,7),
       'tune_shift':torch.randn(2,7),'hold_shift':torch.randn(2,7)}
    saved={'state_dict':HopfieldEncoder(192,384,128).state_dict(),
           'policy':{'epoch':50,'topk':4,'regime':'adaptive_moderate'}}
    return p,saved


def test_ordered_attention_dense_reference_and_gradients():
    p,_=fixture(); graph=p['union']; dst,src,features,lengths=graph
    layer=OrderedAttention(edge_features=3).double()
    h=torch.randn(10,64,dtype=torch.float64,requires_grad=True)
    graph=(dst,src,features.double(),lengths)
    q,k,v=[f(h).view(10,4,16) for f in (layer.q,layer.k,layer.v)]
    ek=layer.edge_k(features.double()).view(-1,4,16)
    score=(q[dst]*k[src]*ek).sum(-1)/4+layer.edge_b(features.double())
    messages=[]
    for node in range(10):
        mask=dst==node
        messages.append((score[mask].softmax(0)[...,None]*v[src[mask]]).sum(0).flatten())
    expected=layer.n1(h+layer.out(torch.stack(messages)))
    expected=layer.n2(expected+layer.ff(expected))
    actual=layer(h,graph)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    probe=torch.randn_like(actual)
    g1=torch.autograd.grad((actual*probe).sum(),h,retain_graph=True)[0]
    g2=torch.autograd.grad((expected*probe).sum(),h)[0]
    torch.testing.assert_close(g1,g2,atol=1e-11,rtol=1e-11)


@pytest.mark.parametrize('depth',[0,4])
def test_step_zero_and_context_scope(depth):
    p,saved=fixture()
    a=Config('targets',depth=depth,alphagenome='multimodal',context_scope='targets')
    b=Config('full',depth=depth,alphagenome='multimodal',context_scope='full')
    x,y=level(p,a),level(p,b)
    for left,right in zip(x['blocks'],y['blocks']):
        torch.testing.assert_close(left[p['perturbation_mask']],right[p['perturbation_mask']],rtol=0,atol=0)
    torch.manual_seed(6); model=Model(a,x,saved)
    initial,_=model.identity(x)
    assert torch.equal(initial,p['clean_identity'])
    with torch.no_grad():model.readout.weight.normal_(0,.03)
    out1,_=model.identity(x);out2,_=model.identity(y)
    if depth==0:
        torch.testing.assert_close(out1[:8],out2[:8],atol=0,rtol=0)
    else:
        assert not torch.equal(out1[:8],out2[:8])
    assert torch.get_float32_matmul_precision()=='highest'


def test_context_sort_and_duplicate_rejection():
    p,_=fixture();dst,src,features,lengths=p['union']
    order=torch.randperm(len(dst))
    result=ordered_graph((dst[order],src[order],features[order]),10)
    for old,new in zip(p['union'],result):assert torch.equal(old,new)
    with pytest.raises(ValueError,match='Duplicate'):
        ordered_graph((torch.cat([dst,dst[:1]]),torch.cat([src,src[:1]]),torch.cat([features,features[:1]])),10)
