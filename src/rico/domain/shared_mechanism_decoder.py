"""Joint expression decoder of response factors and directed activity channels.

No finished baseline prediction is passed to forward. Every coefficient/gene
basis product and every typed activity channel enters a common dense layer.
The absolute operator bounds permit the decoder to move away from its initial
function; they do not constrain a change around a pretrained output function.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SharedMechanismDecoder(nn.Module):
    def __init__(self, decoder, channels, width=64):
        super().__init__()
        self.register_buffer('basis', decoder.detach().clone())
        self.register_buffer('factor_scale', decoder.new_ones(()))
        self.register_buffer('activity_scale', decoder.new_ones(()))
        self.register_buffer('output_scale', decoder.new_ones(()))
        d=decoder.shape[1]+channels
        self.width=min(width,d)
        self.input=nn.Linear(d,self.width,bias=False,device=decoder.device)
        self.output=nn.Linear(2*self.width,1,bias=False,device=decoder.device)

    def features(self, coefficients, activity):
        factors=2*coefficients[:,None,:]*self.basis[None]
        return torch.cat((factors*self.factor_scale,activity*self.activity_scale),-1)

    def forward(self, coefficients, activity):
        hidden=self.input(self.features(coefficients,activity))
        paired=torch.cat((F.silu(hidden),F.silu(-hidden)),-1)
        return self.output_scale*self.output(paired).squeeze(-1)

    @torch.no_grad()
    def calibrate(self, coefficients, activity, mechanism_rms_fraction=.5):
        """FIT inputs only: equal feature-block energy, substantial sensitivity.

        The initial linear function is the inherited factor sum plus an activity
        pattern with 50% of its FIT RMS. Both pass through the SAME dense mixed
        hidden units. No target expression, TUNE, or HOLD outcome is consulted.
        This is an initialization, not a claim that this scale is biologically
        correct. The matched control uses the identical initialized decoder.
        """
        factors=2*coefficients[:,None,:]*self.basis[None]
        self.factor_scale.copy_(factors.square().sum(-1).mean().clamp_min(1e-20).rsqrt())
        self.activity_scale.copy_(activity.square().sum(-1).mean().clamp_min(1e-20).rsqrt())
        generator=torch.Generator(device=coefficients.device).manual_seed(818171)
        direction=torch.randn(activity.shape[-1],device=coefficients.device,generator=generator)
        direction=direction/direction.norm()
        pattern=activity@direction
        base=factors.sum(-1)
        target_scale=mechanism_rms_fraction*base.square().mean().sqrt()/pattern.square().mean().clamp_min(1e-20).sqrt()
        # First construct a basis containing the desired initial function; then
        # rotate all hidden units so both blocks share nonlinear units.
        vector=torch.cat((torch.ones(self.basis.shape[1],device=coefficients.device)/self.factor_scale,
                          direction*target_scale/self.activity_scale))
        norm=vector.norm()
        seed=torch.randn((len(vector),self.width),device=coefficients.device,generator=generator)
        seed[:,0]=vector/norm
        q,_=torch.linalg.qr(seed,mode='reduced')
        rotation,_=torch.linalg.qr(torch.randn((self.width,self.width),device=coefficients.device,generator=generator))
        projection=rotation@q.T
        linear=projection@vector/norm
        self.input.weight.copy_(projection)
        self.output.weight.copy_(torch.cat((linear,-linear))[None]/math.sqrt(2))
        self.output_scale.copy_(norm*math.sqrt(2))
        torch.testing.assert_close(self(coefficients,activity),base+target_scale*pattern,rtol=2e-4,atol=2e-6)
        return dict(factor_block_RMS=float((factors*self.factor_scale).square().sum(-1).mean().sqrt()),
                    activity_block_RMS=float((activity*self.activity_scale).square().sum(-1).mean().sqrt()),
                    initial_mechanism_relative_RMS=float(target_scale*pattern.square().mean().sqrt()/base.square().mean().sqrt()),
                    calibration_queries=len(coefficients),response_target_used=False)

    @torch.no_grad()
    def constrain(self):
        # Absolute spectral bounds on BOTH maps, no radius around initialization.
        for weight in (self.input.weight,self.output.weight):
            u,s,vh=torch.linalg.svd(weight.double(),full_matrices=False)
            weight.sub_(((u*(s-1.5).clamp_min(0).unsqueeze(0))@vh).to(weight.dtype))

    @torch.no_grad()
    def geometry(self):
        return dict(input_spectral=float(torch.linalg.svdvals(self.input.weight.double())[0]),
                    output_spectral=float(torch.linalg.svdvals(self.output.weight.double())[0]),
                    fixed_output_scale=float(self.output_scale))


class CalibratedSharedMechanismDecoder(SharedMechanismDecoder):
    """Preserve the inherited linear response map within the shared decoder.

    The paired-SiLU odd part is exactly linear. An affine projection fixes its
    210 response-factor gains at their inherited value of one. Activity columns,
    mixed nonlinear units, output weights and backbone remain trainable. Forward
    is inherited unchanged: one shared dense representation and output map.
    This is a restricted model class, not an inference-time gain replacement.
    """

    @torch.no_grad()
    def constrain(self):
        super().constrain()
        wp,wm=self.output.weight.double().chunk(2,-1)
        odd=(.5*(wp-wm)).flatten()
        square=odd.square().sum()
        if float(square)<1e-12:raise RuntimeError('Degenerate odd output map')
        n=self.basis.shape[1]
        target=torch.ones(n,device=odd.device,dtype=odd.dtype)/(self.factor_scale.double()*self.output_scale.double())
        # Alternating projections onto two convex sets for fixed output weights:
        # the input spectral ball and exact inherited linear transfer.
        weight=self.input.weight.double()
        for _ in range(32):
            error=target-odd@weight[:,:n]
            weight[:,:n].add_(odd[:,None]*error[None]/square)
            u,s,vh=torch.linalg.svd(weight,full_matrices=False)
            if float(s[0])<=1.500002:break
            weight=(u*s.clamp_max(1.5)[None])@vh
        else:raise RuntimeError('Gain and spectral constraints did not converge; retain no invalid update')
        self.input.weight.copy_(weight)

    @torch.no_grad()
    def geometry(self):
        result=super().geometry()
        wp,wm=self.output.weight.double().chunk(2,-1)
        gain=(.5*(wp-wm)@self.input.weight.double()).flatten()[:self.basis.shape[1]]*self.output_scale.double()*self.factor_scale.double()
        result['max_factor_gain_error']=float((gain-1).abs().max())
        assert result['max_factor_gain_error']<2e-5
        return result
