"""Frozen asymmetric Hopfield: shared MIL identity, response-bearing FIT keys.

No observed query response or control state is accepted. The control coefficients
passed to predict() must come from the pinned MIL control predictor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.hopfield.model import HopfieldEncoder

if TYPE_CHECKING:
    from rico.domain.asymmetric_calibrated import CalibratedAsymmetricHopfield

REGIMES = (
    ('adaptive_current', True, .055, .05, .40, .70),
    ('adaptive_moderate', True, .055, .04, .30, .70),
    ('fixed_040', False, .040, .05, .40, .70),
    ('fixed_055', False, .055, .05, .40, .70),
    ('fixed_070', False, .070, .05, .40, .70),
)
TOPKS = (200, 300, 400, 600, 800, 960, 1200, 1600)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def views(family: torch.Tensor, response: torch.Tensor | None = None) -> torch.Tensor:
    if family.ndim != 2 or family.shape[1] != 64:
        raise ValueError('Family64 must be n by 64')
    zero = torch.zeros_like(family)
    if response is not None and response.shape != family.shape:
        raise ValueError('FIT response and identity axes differ')
    return torch.cat((zero, zero if response is None else response, family), dim=1)


def weights(similarity: torch.Tensor, policy: dict) -> torch.Tensor:
    _, adaptive, temp, tmin, tmax, theta = next(r for r in REGIMES if r[0] == policy['regime'])
    selected = torch.topk(similarity, k=min(int(policy['topk']), similarity.shape[1]), dim=1)
    if adaptive:
        tau = tmin + (tmax - tmin) * torch.sigmoid(25 * (theta - selected.values.max(1, keepdim=True).values))
    else:
        tau = torch.full((len(similarity), 1), temp, dtype=similarity.dtype, device=similarity.device)
    return torch.zeros_like(similarity).scatter(1, selected.indices, F.softmax(selected.values / tau, dim=1))


class FrozenAsymmetricHopfield:
    """Portable inference on canonical Family64 and predicted control coefficients."""

    def __init__(self, root: str | Path, seed: int = 123457, device: str = 'cpu') -> None:
        self.root, self.device = Path(root), torch.device(device)
        self.manifest = json.loads((self.root / 'frozen.json').read_text())
        for rel, expected in self.manifest['artifact_sha256'].items():
            if file_sha(self.root / rel) != expected:
                raise ValueError('Frozen artifact changed: ' + rel)
        saved = torch.load(self.root / f'encoder_{seed}.pt', map_location='cpu', weights_only=True)
        self.model = HopfieldEncoder(192, 384, 128).to(self.device)
        self.model.load_state_dict(saved['state_dict']); self.model.eval()
        self.policy = saved['policy']
        with np.load(self.root / 'inference.npz', allow_pickle=False) as z:
            self.family_mean, self.family_scale = z['family_mean'].copy(), z['family_scale'].copy()
            self.shift_beta = z['shift_beta'].copy()
            self.values = torch.tensor(z['values'], device=self.device)
            self.keys = torch.tensor(z['key_fit'], device=self.device)
            self.gene_ids, self.donor_ids = z['gene_ids'].copy(), z['fit_ids'].copy()
        with torch.no_grad():
            self.key_embeddings = self.model(self.keys)

    @torch.no_grad()
    def predict(self, family64: np.ndarray, predicted_control: np.ndarray) -> np.ndarray:
        family64 = np.asarray(family64, dtype=np.float32)
        control = np.asarray(predicted_control, dtype=np.float32)
        if family64.ndim != 2 or family64.shape[1] != 64 or not np.isfinite(family64).all():
            raise ValueError('Expected finite canonical Family64 rows')
        if control.shape != (len(family64), self.shift_beta.shape[0] - 1) or not np.isfinite(control).all():
            raise ValueError('Expected aligned predicted control-state rows')
        family = 1.4 * (family64 - self.family_mean) / self.family_scale
        query = views(torch.tensor(family, device=self.device))
        w = weights(self.model(query) @ self.key_embeddings.T, self.policy)
        augmented = np.concatenate((control.astype(np.float64), np.ones((len(control), 1))), axis=1)
        shift = (augmented @ self.shift_beta).astype(np.float32)
        pred = w @ self.values + torch.tensor(shift, device=self.device)
        return pred.cpu().numpy()


APPROVED_CLEAN_MANIFEST_SHA256 = "0db23412188c5984f4a1ae56545327224803d4879e48769ba3dbffe6e2e0ce97"


def load_clean_asymmetric(
    root: str | Path, seed: int = 123457, device: str = "cpu"
) -> FrozenAsymmetricHopfield | CalibratedAsymmetricHopfield:
    """Load a pinned repaired-prior freeze, including the recovered 0.57117 model.

    Legacy reproduction and the superseded wrong-key capsule are not eligible.
    The older clean capsule remains readable for reproduction. Legacy broken-prior
    and wrong-response-key capsules are rejected. Model selection is in models/asymmetric_hopfield.json.
    """
    root = Path(root)
    digest = file_sha(root / "frozen.json")
    if digest == "0d7e85304cee1bec96f263e081f37319e0588aefc65c0dee57aea4db18f1bac7":
        from rico.domain.asymmetric_calibrated import CalibratedAsymmetricHopfield
        return CalibratedAsymmetricHopfield(root, seed=seed, device=device)
    if digest != APPROVED_CLEAN_MANIFEST_SHA256:
        raise ValueError("Not the approved clean asymmetric capsule; legacy or altered inputs rejected")
    return FrozenAsymmetricHopfield(root, seed=seed, device=device)
