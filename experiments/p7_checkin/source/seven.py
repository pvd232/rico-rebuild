"""Build a private copy of the verified trainer before each measured fit."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from .recipe import SEEDS, resolve
from .render import runtime, sha, sources


def validate(job: Path) -> tuple[int, int, int, dict[str, float]]:
    trial = json.loads((job / "trial.json").read_text())
    level, stop, seed = trial["level"], trial["stop"], trial["seed"]
    if not all(
        (
            seed in SEEDS,
            level in range(6),
            stop in (1, 4, 8, 12, 16, 20, 24, 28, 32),
            os.environ["V2_ARM"] == "G",
            os.environ["BAMI_FACTOR"] == "b",
            trial["commit"] == os.environ["G_COMMIT"],
        )
    ):
        raise ValueError(trial)
    c = resolve(trial["recipe"])
    if c != trial["recipe"]:
        raise ValueError("incomplete recipe")
    anchor = json.loads(
        (Path(os.environ["G_ROOT"]) / "expected-spec.json").read_text()
    )["patches"]
    for rel in [
        "arm/step_layers",
        "arm/raw_fit",
        "arm/wide",
        "placement/hooks",
        "placement/response_init",
    ]:
        if sha(job / (rel + ".py")) != anchor[Path(rel).name]:
            raise ValueError(rel)
    return level, stop, seed, c


BLOCK='        return torch.cat([F.normalize(x,dim=1,eps=1e-8) for x in self.blocks(pooled)],dim=1)\n\n    def blocks(self,x):\n        return x.split(self.sizes,1)'
FORWARD='        x = self.activities(queries)\n        parts = zip(x.split(self.sizes,1), self.U.split(self.sizes,0), v.chunk(self.fields,1))\n        raw = torch.stack([(a @ u) @ b.T for a,u,b in parts],dim=-1)\n        rms = raw.square().mean(1,keepdim=True).clamp_min(1e-20).sqrt()\n        return raw / torch.maximum(rms,self.field_scale)\n\n'
INIT='        for i,(a,u,v) in enumerate(zip(activity.split(program.sizes,1),program.U.split(program.sizes,0),program.A.chunk(program.fields,1))):\n            w=descent(a,target).to(a.dtype)\n            u.copy_(w/spectral(w).clamp_min(1e-12))\n            v.copy_(torch.eye(v.shape[0],device=device)[:,:program_rank])\n            rms=((a @ u) @ basis.T).square().mean(1).sqrt()\n            program.field_scale[i].copy_(rms[rms>1e-12].median().clamp_min(1e-12))\n'
def main() -> None:
    job = Path.cwd()
    level, stop, seed, c = validate(job)
    sources(job, c, level, stop)
    requested=json.loads((job/'trial.json').read_text())
    config=job/'arm/mil_config.json'
    params=json.loads(config.read_text())
    params.update(program_fields=requested['fields'],program_rank=requested['rank'])
    config.write_text(json.dumps(params))
    from importlib import import_module

    raw_fit = import_module("arm.raw_fit")
    integrate = import_module("placement.integrate")
    prepare = raw_fit.prepare

    def generate(arm: str, folder: Path, source: Path) -> dict[str, Any]:
        hashes = prepare(arm, folder, source)
        lib = folder / "lib"
        integrate.install(lib / "rico/domain/mil", hashes)
        expected = json.loads(
            (Path(os.environ["G_ROOT"]) / "expected-spec.json").read_text()
        )["patches"]
        checked = {"raw_fit", "step_layers", "wide", "hooks", "response_init"}
        if set(expected) != set(hashes):
            raise ValueError("different generated manifest")
        for key in expected.keys() - checked:
            if hashes[key] != expected[key]:
                raise ValueError(("unexpected generated code", key))
        runtime(lib, c, level, stop)
        from .render import sub
        spec=json.loads((job/'trial.json').read_text())
        mil=lib/"rico/domain/mil"
        if spec["rank"]==64:
            sub(mil/"training.py","program_rank: int = 32","program_rank: int = 64")
            sub(mil/"training.py","self.program_rank != 32","self.program_rank != 64")
        from .render import span
        if spec['rank']==64:
            return_rank=True
        arm=spec['variant']
        m=mil/'model.py'
        f=mil/'programs.py'
        fields=spec['fields']
        if arm not in ("P1","P2"):
            sub(f,'        return F.normalize(pooled, dim=1, eps=1e-8)', BLOCK)
            span(f,'        state = self.states(queries).index_select','    def gene_basis', '        return self.activities(queries) @ self.U\n\n')
            if arm=='P4':
                sub(f,'        self.fields = fields','        self.fields = fields\n        self.source_logits = nn.Parameter(basis.new_zeros(4))')
            if fields>1:
                sub(mil/'config.py','program_fields: int = 1',f'program_fields: int = {fields}')
                sub(f,'fields != 1',f'fields != {fields}')
                sub(f,'basis.new_ones(())','basis.new_ones(fields)')
                sub(f,'basis.new_zeros(basis.shape[1], rank)','basis.new_zeros(basis.shape[1], fields*rank)')
                span(f,'        z = self.coefficients(queries)','    def forward(self, queries: torch.Tensor, v' if False else '    def forward(self, queries: torch.Tensor) -> torch.Tensor:\n        return self.forward_with_basis',FORWARD)
                span(m,'        u=descent(activity,target)','        program.constrain()',INIT)
                sub(m,'head.activity_gain[0] = gain','head.activity_gain.copy_(shares*gain)')
                sub(m,'    lo, hi = 0.0, 1.0','''    for weights in ([.22,.1,.04,.56,.04,.04],[.12,.05,.01,.78,.02,.02],[.01,.01,.01,.95,.01,.01],[0.,0.,0.,1.,0.,0.]):
        shares = head.activity_gain.new_tensor(weights)
        maximum = trial(1.)
        print("FIT calibration", weights, maximum, flush=True)
        if maximum >= target:
            break
    lo, hi = 0.0, 1.0''')
                sub(f,'        for w in (self.U, self.A):','        for w in (*self.blocks(self.U.T), *self.A.chunk(self.fields,dim=1)):')
                sub(f,'*self.blocks(self.U.T)','*(x.T for x in self.blocks(self.U.T))')
        if spec['fields']>1:
            cfg=lib/'rico/stages/mil/config.py'
            sub(cfg,'program_fields: Literal[1] = 1',f"program_fields: Literal[{spec['fields']}] = {spec['fields']}")
        inf=mil/"inference.py"
        sub(f,'        unique, inverse = np.unique(groups, return_inverse=True)',"        prefixes = ('REACTOME:', 'CORUM:', 'MITOPATH:', 'v2:functional:', 'v2:machinery:', 'v2:rna:')\n        labels = np.array([next(i for i,p in enumerate(prefixes) if x.startswith(p)) for x in graph['state_ids']])\n        unique, inverse = np.unique(np.stack((labels[nodes],groups),axis=1),axis=0,return_inverse=True)\n        inverse = inverse.reshape(-1)\n        self.sizes = tuple(int(n) for n in np.bincount(unique[:,0]))\n        assert len(self.sizes) == 6\n        encoder = self.activities_encoder\n        encoder.register_buffer('source',torch.as_tensor(labels,device=basis.device),persistent=False)\n        self.gate = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,32),nn.SiLU(),nn.Linear(32,6)).to(basis.device)\n        nn.init.zeros_(self.gate[-1].weight)\n        nn.init.constant_(self.gate[-1].bias, math.log(9.0))")
        sub(f,'torch.zeros(7, device=device)','torch.zeros(6,7, device=device)')
        sub(f,'self.seed_logits.data[3:]','self.seed_logits.data[:,3:]')
        sub(f,'self.seed_logits[:2]','self.seed_logits[:,:2]')
        sub(f,'self.seed_logits[2:3]','self.seed_logits[:,2:3]')
        sub(f,'self.seed_logits[3:].tanh(),\n            )','self.seed_logits[:,3:].tanh(),\n            ),dim=1')
        sub(f,'effects[self.roles[queries]]','effects[self.source[self.nodes[queries]],self.roles[queries]]')
        sub(m,'activity = model.activity(rows)','activity = model.activity(rows) * 0.9')
        sub(mil/"training.py",'program_predict(model, weights @ fit["memory"], rows)','program_predict(model, weights @ fit["memory"], rows, query=query)')
        sub(inf,'    basis: torch.Tensor | None = None,','    basis: torch.Tensor | None = None, *, query: torch.Tensor,')
        sub(inf,'ix + env.offsets[split], basis)','ix + env.offsets[split], basis, query=query)')
        sub(job/"arm/predict.py",'        rows=np.arange(len(data.perturbations[split]))',"        model.activity.audit = split=='tune'\n        rows=np.arange(len(data.perturbations[split]))")
        sub(job/"arm/predict.py",'        assert np.isfinite(outputs[split]).all()',"        if split=='tune':\n            coeff, fields, gate = model.activity.cache\n            support=fields.abs().amax(1)>0\n            assert gate.shape==support.shape==(82,6)\n            mean=(gate*support).sum(0)/support.sum(0).clamp_min(1)\n            target64=torch.as_tensor(target,device=gate.device,dtype=torch.float64)\n            def metric(pred):\n                def std(x):\n                    x=x.double()\n                    return torch.nn.functional.normalize(x-x.mean(1,keepdim=True),dim=1)\n                return (std(pred)*std(target64)).sum(1)\n            normal=model.shared_decoder(coeff,fields*gate[:,None,:])\n            residual=parts[0]-normal\n            def test(g):\n                return metric(model.shared_decoder(coeff,fields*g[:,None,:])+residual)\n            score=metric(parts[0])\n            zero=[]\n            fixed=[]\n            for j in range(6):\n                forced=gate.clone()\n                forced[:,j]=0\n                zero.append(test(forced))\n                forced[:,j]=mean[j]\n                fixed.append(test(forced))\n            def arr(x):return x.detach().cpu().numpy()\n            np.savez(folder/'gates.npz',names=outputs['tune_names'],gate=arr(gate),support=arr(support),\n                score=arr(score),zero=arr(torch.stack(zero,1)),fixed=arr(torch.stack(fixed,1)),\n                constant=arr(test(mean.expand_as(gate))),mean=arr(mean),gain=arr(model.shared_decoder.activity_gain))\n        assert np.isfinite(outputs[split]).all()")
        span(inf,"    if torch.is_grad_enabled():","@torch.no_grad()","    if torch.is_grad_enabled():\n        activity = torch.cat([model.activity.forward_with_basis(q,basis) for q in rows.split(32)])\n    else:\n        activity = torch.cat([model.activity.forward_with_basis(q,basis) for q in rows.split(128)])\n    gate = model.activity.gate(query).sigmoid()\n    if getattr(model.activity,'audit',False):\n        model.activity.cache = (coefficients,activity,gate)\n    return model.shared_decoder(coefficients,activity*gate[:,None,:])\n\n\n")
        graph_file=job/"process.npz"
        if sha(graph_file)!=spec["process_sha256"]:raise ValueError("process graph drift")
        sub(lib/"rico/domain/mil/inputs.py","        return data\n", """        import os,hashlib
        with open(os.path.join(os.environ['J'],'process.npz'),'rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!='%s': raise ValueError('graph')
            handle.seek(0)
            with np.load(handle,allow_pickle=False) as extended:
                for field, prior in data.mechanism_graph.items():
                    np.testing.assert_array_equal(prior,extended[field][:len(prior)])
                data.mechanism_graph=dict(extended)
        return data
""" % spec["process_sha256"])
        sub(job/"arm/predict.py",'((5728 if key[0] in "cd" else 2981),32)',f"({spec['groups']},{spec['rank']})")
        sub(job/"arm/predict.py",'for split in ("tune","hold"):', 'for split in ("tune",):')

        for file in lib.rglob("*.py"):
            hashes[str(file.relative_to(folder))] = sha(file)
            if file.stem in expected:
                hashes[file.stem] = sha(file)
        for base in ["arm", "placement"]:
            for file in (job / base).rglob("*.py"):
                hashes[str(file.relative_to(job))] = sha(file)
        return hashes

    setattr(raw_fit, "prepare", generate)
    sys.argv = [
        "raw_fit",
        str(job / "work"),
        os.environ["V2_OUT"],
        str(seed),
        "mask256",
    ]
    raw_fit.main()


if __name__ == "__main__":
    main()
