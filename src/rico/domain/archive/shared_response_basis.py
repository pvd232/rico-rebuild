"""A shared response basis for dynamic donor values and activity gene loadings."""
import torch
from torch import nn
from rico.domain.archive.shared_process_programs import ProgramSharedDecoder
from rico.domain.archive.final_ablation_programs import FinalPrograms, spectral


def fixed_target_varpro(query,target,differentiable=False):
    """Original ridge VarPro with regularization normalized by target dimension."""
    q,t=query.double(),target.double()
    qm,tm=q.mean(0),t.mean(0);x,y=q-qm,t-tm
    normal=x.T@x/len(x)+.01*torch.eye(q.shape[1],device=q.device,dtype=q.dtype)
    if differentiable:
        w=torch.linalg.solve(normal,x.T@y/len(x));b=tm-qm@w
    else:
        with torch.no_grad():
            w=torch.linalg.solve(normal,x.T@y/len(x));b=tm-qm@w
    return torch.nn.functional.mse_loss(q@w+b,t)+.01*w.square().sum()/t.shape[1]


class AdaptiveProgramDecoder(ProgramSharedDecoder):
    def __init__(self,basis,channels,width=64,learned=False):
        super().__init__(basis,channels,width)
        self.learned_basis=learned
        self.register_buffer('basis_initial',basis.detach().clone())
        if learned:
            value=self.basis.clone()
            del self.basis
            self.basis=nn.Parameter(value)

    @classmethod
    def from_decoder(cls,decoder,learned):
        head=cls(decoder.basis,len(decoder.activity_gain),decoder.width,learned)
        state=dict(decoder.state_dict(),basis_initial=decoder.basis.detach().clone())
        head.load_state_dict(state,strict=True)
        head.execution='contracted'
        return head

    def donor_values(self,responses):
        return responses@self.basis

    @torch.no_grad()
    def retract_basis(self):
        if self.learned_basis:
            q,r=torch.linalg.qr(self.basis,mode='reduced')
            sign=torch.where(torch.diagonal(r)<0,-1.,1.)
            self.basis.copy_(q*sign[None])

    @torch.no_grad()
    def constrain(self):
        super().constrain()
        # Calibration has no gradient and must preserve exact paired initialization.
        if self.learned_basis and self.basis.grad is not None:
            self.retract_basis()

    @torch.no_grad()
    def geometry(self):
        result=super().geometry()
        d=self.basis
        result.update(basis_learned=self.learned_basis,basis_rank=d.shape[1],
            basis_orthogonality_max=float((d.T@d-torch.eye(d.shape[1],device=d.device)).abs().max()),
            basis_change_frobenius=float((d-self.basis_initial).norm()),
            basis_outside_initial_span_frobenius=float((d-self.basis_initial@(self.basis_initial.T@d)).norm()),
            basis_gradient_norm=float(d.grad.norm()) if self.learned_basis and d.grad is not None else 0.)
        assert result['basis_orthogonality_max']<2e-5
        return result


class SharedBasisPrograms(FinalPrograms):
    """The parameter named V is the Kx64 mixing map; the realized map is D V."""
    def __init__(self,base,graph,spec,assets,core,head):
        super().__init__(base,graph,spec,assets,core)
        del self.V
        self.V=nn.Parameter(self.U.new_zeros(head.basis.shape[1],spec['rank']))
        object.__setattr__(self,'_shared_head',head)

    def gene_basis(self):
        return self._shared_head.basis@self.V

    @torch.no_grad()
    def constrain(self):
        # D has orthonormal columns, so ||D V||_2 = ||V||_2.
        for w in (self.U,self.V):
            w.div_((spectral(w)/1.5).clamp_min(1))
