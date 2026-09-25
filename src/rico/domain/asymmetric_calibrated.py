"""Hopfield-only calibration on immutable repaired, MIL-shared priors."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from rico.domain.asymmetric_hopfield import file_sha, views, REGIMES
from rico.domain.hopfield.model import HopfieldEncoder, configure_reproducible_torch

REQUIRED = {
    'control_state': 'abb27ebd81bc8655b9f6b1255f96997295506dfa60218aceec375073ed6844c3',
    'ctrl19': '08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f',
    'family64': '121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30',
    'response_bundle': 'ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c',
}


def calibrated_weights(sim: torch.Tensor, policy: dict, bonus: torch.Tensor | None = None) -> torch.Tensor:
    """A score bonus changes ranking; adaptive temperature still uses the base cosine."""
    _, adaptive, temp, tmin, tmax, theta = next(r for r in REGIMES if r[0] == policy['regime'])
    score = sim if bonus is None else sim + bonus
    selected = torch.topk(score, k=min(int(policy['topk']), score.shape[1]), dim=1)
    if adaptive:
        maxsim = sim.max(1, keepdim=True).values
        tau = tmin + (tmax-tmin)*torch.sigmoid(25*(theta-maxsim))
    else:
        tau = torch.full((len(sim),1), temp, device=sim.device, dtype=sim.dtype)
    return torch.zeros_like(sim).scatter(1, selected.indices, F.softmax(selected.values/tau, dim=1))


def adapted(x: torch.Tensor, config: dict) -> torch.Tensor:
    value=x.clone()
    value[:,64:128] *= float(config.get('response_scale',1.0))
    value[:,128:] *= float(config.get('family_scale',1.0))
    return value


class CalibratedAsymmetricHopfield:
    """Versioned recovery inference; never accepts a defective-prior capsule.

    Upstream canonical Family64 and predicted controls are unchanged. Only the
    downstream adapter, encoder training recipe and recorded retrieval policy vary.
    """
    def __init__(self, root: str | Path, arm: str | None = None, seed: int = 123457, device: str = 'cuda') -> None:
        self.root=Path(root); self.device=torch.device(device)
        manifest=json.loads((self.root/'frozen.json').read_text())
        if manifest['schema'] != 'rico.clean-asymmetric-calibration.v1':
            raise ValueError('Wrong recovery capsule schema')
        for key, expected in REQUIRED.items():
            if manifest['alignment']['sources'][key]['sha256'] != expected:
                raise ValueError('Repaired MIL source contract mismatch: '+key)
        for rel, expected in manifest['artifact_sha256'].items():
            if file_sha(self.root/rel)!=expected: raise ValueError('Frozen artifact drift: '+rel)
        if seed not in manifest['seeds']: raise ValueError('Unregistered seed')
        configure_reproducible_torch(seed,self.device,fast_cuda=True)
        self.arm=arm or manifest['selected_arm']; self.config=manifest['arms'][self.arm]
        cp=torch.load(self.root/'checkpoints'/self.arm/f'{seed}.pt',map_location='cpu',weights_only=True)
        self.policy=cp['policy']; self.model=HopfieldEncoder(192,384,128).to(self.device)
        self.model.load_state_dict(cp['state_dict']);self.model.eval();self.model.requires_grad_(False)
        with np.load(self.root/'inference.npz',allow_pickle=False) as z:
            self.mean=z['family_mean'].copy();self.scale=z['family_scale'].copy();self.beta=z['shift_beta'].copy()
            keys=torch.tensor(z['key_fit'],device=self.device)
            self.key_family=F.normalize(keys[:,128:],dim=1)
            self.values=torch.tensor(z['values'],device=self.device)
            self.gene_ids=z['gene_ids'].copy();self.donor_ids=z['fit_ids'].copy()
        with torch.no_grad():self.key_embeddings=self.model(adapted(keys,self.config))

    @torch.no_grad()
    def predict(self, family64: np.ndarray, predicted_control: np.ndarray) -> np.ndarray:
        f=np.asarray(family64,np.float32);c=np.asarray(predicted_control,np.float32)
        if f.ndim!=2 or f.shape[1]!=64 or not np.isfinite(f).all():raise ValueError('Finite canonical Family64 required')
        if c.shape!=(len(f),self.beta.shape[0]-1) or not np.isfinite(c).all():raise ValueError('Predicted controls must align')
        family=torch.tensor(1.4*(f-self.mean)/self.scale,device=self.device)
        q=adapted(views(family),self.config)
        sim=self.model(q)@self.key_embeddings.T
        b=float(self.config.get('family_bias',0.0))
        bonus=b*(F.normalize(family,dim=1)@self.key_family.T) if b else None
        w=calibrated_weights(sim,self.policy,bonus)
        aug=np.concatenate((c.astype(np.float64),np.ones((len(c),1))),axis=1)
        shift=torch.tensor((aug@self.beta).astype(np.float32),device=self.device)
        return (w@self.values+shift).cpu().numpy()
