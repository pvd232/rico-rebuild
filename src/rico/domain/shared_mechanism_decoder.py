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
        self.execution='reference'
        self.input=nn.Linear(d,self.width,bias=False,device=decoder.device)
        self.output=nn.Linear(2*self.width,1,bias=False,device=decoder.device)

    def features(self, coefficients, activity):
        factors=2*coefficients[:,None,:]*self.basis[None]
        return torch.cat((factors*self.factor_scale,activity*self.activity_scale),-1)

    def projected_features(self, coefficients, activity, weight):
        """Contract batch/hidden/factor first, avoiding batch/gene/factor storage.

        (b,f) * (h,f) -> (b,h,f), then one GEMM against the fixed (g,f)
        basis. This is algebraically the same common dense input map, with all
        coefficient, activity and weight gradients retained.
        """
        n=self.basis.shape[1]
        factors=(2*self.factor_scale*coefficients[:,None,:])*weight[None,:,:n]
        hidden=F.linear(factors,self.basis).transpose(1,2)
        return hidden+F.linear(activity*self.activity_scale,weight[:,n:])

    def forward(self, coefficients, activity):
        hidden=(self.projected_features(coefficients,activity,self.input.weight)
                if self.execution=='contracted' else self.input(self.features(coefficients,activity)))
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


class SignedActivitySharedDecoder(CalibratedSharedMechanismDecoder):
    """Unit channel directions and bounded signed strengths in the common map.

    A gain replaces each activity column's free norm. All activity and response
    inputs still enter the same nonlinear hidden units. Since each upstream
    channel has per-query RMS <= 1, fixed caps bound the full mechanism's
    prediction change by a FIT input-derived response scale, including nonlinear
    interactions. No target responses or held-out scores set these caps.
    """
    def __init__(self,decoder,channels,width=64):
        super().__init__(decoder,channels,width)
        self.activity_gain=nn.Parameter(decoder.new_full((channels,),.05))
        self.register_buffer('activity_cap',decoder.new_ones(channels))
        self.register_buffer('response_rms',decoder.new_ones(()))
        self._calibrating=False

    def effective_weight(self):
        n=self.basis.shape[1]
        direction=F.normalize(self.input.weight[:,n:],dim=0,eps=1e-12)
        gain=self.activity_gain/self.activity_gain.abs().sum().clamp_min(1.)
        return torch.cat((self.input.weight[:,:n],direction*(gain*self.activity_cap)[None]),1)

    def forward(self,coefficients,activity):
        if self._calibrating:return SharedMechanismDecoder.forward(self,coefficients,activity)
        weight=self.effective_weight()
        hidden=(self.projected_features(coefficients,activity,weight)
                if self.execution=='contracted' else F.linear(self.features(coefficients,activity),weight))
        paired=torch.cat((F.silu(hidden),F.silu(-hidden)),-1)
        return self.output_scale*self.output(paired).squeeze(-1)

    @torch.no_grad()
    def calibrate(self,coefficients,activity,mechanism_rms_fraction=.25):
        self._calibrating=True
        try:receipt=super().calibrate(coefficients,activity)
        finally:self._calibrating=False
        self.response_rms.copy_((2*coefficients@self.basis.T).square().mean().sqrt())
        # Paired SiLU is globally <1.6-Lipschitz; output spectral cap is 1.5.
        # Triangle inequality over channels yields a per-query RMS bound.
        cap=mechanism_rms_fraction*self.response_rms/(2.4*self.output_scale*self.activity_scale)
        self.activity_cap.fill_(cap);self.activity_gain.fill_(.05/len(self.activity_gain))
        n=self.basis.shape[1]
        # An almost-orthogonal initial column gives a large norm with negligible
        # response influence. Orient toward the output's odd (linear) direction,
        # retaining a small distinct perpendicular part so directions can learn.
        wp,wm=self.output.weight.chunk(2,-1)
        odd=F.normalize((.5*(wp-wm)).flatten(),dim=0)
        columns=self.input.weight[:,n:]
        perpendicular=F.normalize(columns-odd[:,None]*(odd@columns)[None],dim=0,eps=1e-12)
        self.input.weight[:,n:].copy_(F.normalize(odd[:,None]+.25*perpendicular,dim=0))
        self.constrain()
        off=self(coefficients,torch.zeros_like(activity))
        receipt.update(initial_mechanism_relative_RMS=float((self(coefficients,activity)-off).square().mean().sqrt()/self.response_rms),
            maximum_per_query_mechanism_RMS_in_FIT_reference_units=mechanism_rms_fraction,
            initial_signed_gain=.05/len(self.activity_gain),initial_gain_rule='L1 signed-gain budget <=1, initially .05 total; directions aligned with the common readout, with distinct perpendicular components; FIT loss learns signs jointly',
            response_target_used=False)
        return receipt

    @torch.no_grad()
    def constrain(self):
        self.activity_gain.div_(self.activity_gain.abs().sum().clamp_min(1.))
        n=self.basis.shape[1];sign=torch.where(self.activity_gain<0,-1.,1.)
        old_direction=F.normalize(self.input.weight[:,n:],dim=0,eps=1e-12)
        # Project the effective matrix, then return to unit-direction form.
        # Adam moments are retained; gains cannot be bypassed by column norms.
        self.input.weight.copy_(self.effective_weight())
        super().constrain()
        column=self.input.weight[:,n:].clone();norm=column.norm(dim=0)
        self.activity_gain.copy_((sign*norm/self.activity_cap).clamp(-1,1))
        self.activity_gain.div_(self.activity_gain.abs().sum().clamp_min(1.))
        direction=sign[None]*F.normalize(column,dim=0,eps=1e-12)
        self.input.weight[:,n:].copy_(torch.where((norm>1e-12)[None],direction,old_direction))

    @torch.no_grad()
    def geometry(self):
        raw=self.input.weight.clone()
        try:
            self.input.weight.copy_(self.effective_weight());result=super().geometry()
        finally:self.input.weight.copy_(raw)
        result.update(signed_activity_gains=self.activity_gain.cpu().tolist(),activity_caps=self.activity_cap.cpu().tolist(),
            response_reference_RMS=float(self.response_rms),
            mechanism_RMS_bound_in_reference_units=float(2.4*self.output_scale*self.activity_scale*(self.activity_gain.abs()*self.activity_cap).sum()/self.response_rms))
        return result

