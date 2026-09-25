"""Executable synthetic contracts; not evidence of biological accuracy."""
import torch
from rico.domain.regulatory_upgrade_model import Config,UpgradeModel,ContextSelector,TypedLayer,response_loss


def fixture():
    n,g,r=12,9,3;adj=torch.eye(n).roll(1,0);adj.fill_diagonal_(0)
    candidates=torch.stack([torch.tensor([i]+[j for j in range(n) if j!=i]) for i in range(8)])
    induced=adj[candidates[:,:,None],candidates[:,None,:]]
    return dict(blocks=[torch.randn(n,7),torch.randn(n,5)],block_names=['a','b'],
      operators=[adj.to_sparse() for _ in range(3)],relation_names=['ppi','reg_activation_forward','reg_activation_reverse'],
      candidate_nodes=candidates,candidate_valid=torch.ones_like(candidates,dtype=torch.bool),
      query_lookup=torch.arange(n),induced=[induced for _ in range(3)],
      root_regulator=torch.tensor([0,1,2]+[-1]*9),regulator_graph=torch.zeros(r,r),
      mean=torch.zeros(g),output_scale=torch.ones(g),edge_tf=torch.tensor([0,0,1,2]),
      edge_gene=torch.tensor([0,3,4,6]),edge_sign=torch.tensor([1.,-1.,1.,-1.]))


def main():
    torch.set_num_threads(1);torch.manual_seed(4);data=fixture();checks=0
    for rep in ('linear','mlp','regulatory','heterogeneous'):
        for head in ('retrieval','empirical','signed','mixture'):
            for selector in (('none','gumbel','rl') if rep=='heterogeneous' else ('none',)):
                cfg=Config(representation=rep,head=head,selector=selector,budget=3,hidden=16,block_hidden=8)
                model=UpgradeModel(cfg,[7,5],data['relation_names'],3,data['edge_tf'],data['edge_gene'],data['edge_sign'],9)
                rows=torch.tensor([0,1]);kwargs={}
                if head in ('retrieval','mixture'):
                    kwargs=dict(bank_rows=torch.arange(5),bank_values=torch.randn(5,9),bank_response=torch.randn(5,64))
                y,aux=model(data,rows,torch.randn(2,20),**kwargs)
                assert y.shape==(2,9) and torch.isfinite(y).all()
                response_loss(y,torch.randn(2,9),torch.ones(9)).mean().backward()
                assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.parameters())
                if 'weights' in aux:
                    assert float(aux['weights'][0,0])==0 and float(aux['weights'][1,1])==0
                if model.reg:
                    matrix=model.reg.matrix()
                    assert (matrix[data['edge_tf'],data['edge_gene']]*data['edge_sign']>=0).all()
                    assert int((matrix!=0).sum())==4
                    assert (aux['activities'][:,[0,1]].diag()<0).all()
                checks+=1
    selector=ContextSelector(16,3);h=torch.randn(5,12,16,requires_grad=True);valid=torch.ones(5,12,dtype=torch.bool)
    for mode in ('gumbel','rl','greedy'):
        mask,logp,entropy=selector(h,valid,mode)
        torch.testing.assert_close(mask.sum(1),torch.full((5,),4.))
        assert (mask[:,0]==1).all() and torch.isfinite(logp).all()
    layer=TypedLayer(16,1,0.);layer.eval();nodes=torch.randn(2,4,16);adj=torch.ones(2,4,4)
    gate=torch.tensor([[1.,1.,0.,0.],[1.,0.,1.,0.]])
    changed=nodes.clone();changed[gate==0]+=10000
    torch.testing.assert_close(layer(nodes,[adj],gate),layer(changed,[adj],gate),rtol=0,atol=0)
    print('UPGRADE_CONTRACTS_PASSED',checks,'model combinations; signed-mask, intervention, no-self-donor and induced-context checks',flush=True)

if __name__=='__main__':main()
