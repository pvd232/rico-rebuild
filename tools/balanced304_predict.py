"""Inference from a self-contained frozen catalog bundle; requires NumPy/PyTorch."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


class CatalogPredictor:
    def __init__(self, bundle, device='cuda'):
        self.root=Path(bundle); self.device=torch.device(device)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        for name,sha in self.manifest['files'].items():
            with (self.root/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
                    raise ValueError('Bundle checksum mismatch: '+name)
        self.core=torch.jit.load(str(self.root/'core.ts'),map_location=self.device).eval()
        self.state=torch.load(self.root/'scorer.pt',map_location=self.device,weights_only=True)
        self.data=arrays(self.root/'catalog.npz')
        self.readout=arrays(self.root/'readout.npz')
        self.gain=float(self.manifest['response_gain'])

    def tensor(self, name):
        return torch.as_tensor(self.data[name],device=self.device)

    def embed(self, response, identity):
        a=self.state['log_family_interaction_ratio']
        scale=torch.cat((torch.exp(a/2).expand(64),torch.exp(-a/2).expand(112)))
        bio=F.normalize(identity*scale,dim=1)
        value=torch.cat((F.normalize(response,dim=1),bio),1)
        return F.normalize(F.linear(value,self.state['matrix']),dim=1)

    @torch.no_grad()
    def predict(self, split):
        if split not in ('fit','tune','hold'):
            raise ValueError('Expected a pinned catalog partition: fit, tune, hold')
        x=self.tensor('identity_'+split)
        graph={k:self.tensor(split+'_graph_'+k) for k in self.manifest['graph_fields']}
        # Avoid optional JIT fusion changing numerical evaluation order.
        with torch.jit.optimized_execution(False):
            q=self.core(x,graph)
        logits=self.embed(q,x)@self.embed(self.tensor('teacher_keys'),self.tensor('identity_fit')).T
        logits=logits/self.state['log_temperature'].exp()
        if split=='fit':
            idx=torch.arange(len(x),device=self.device)
            logits=logits.scatter(1,idx[:,None],-torch.inf)
        coeff=(logits.softmax(1)@self.tensor('donor_values')).cpu().numpy()
        response=coeff@self.readout['decoder'].T
        prediction=np.asarray(np.float32(self.gain)*response+self.readout['shift_'+split],np.float32)
        return dict(coefficients=coeff,student_query=q.cpu().numpy(),gene_delta=prediction,
            perts=self.data['perts_'+split],response_gene_ids=self.data['response_gene_ids'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--split',choices=('fit','tune','hold'),required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cuda')
    args=p.parse_args(); model=CatalogPredictor(args.bundle,args.device)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**model.predict(args.split))
    print(json.dumps(dict(output=str(args.out),split=args.split,device=args.device)))


if __name__=='__main__': main()
