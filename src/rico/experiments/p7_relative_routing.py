"""Render the committed budget-preserving decoder into the pinned P7 snapshot."""

import hashlib
import json
import subprocess
from pathlib import Path

from experiments.p7_benchmark.adapt import replace_once

COMMIT = "5e6114c4e501fc2bd8365d08fb5d9fc1c70ad67b"
BASE = "d1907bedc4fbcad0170bae0c3497a1cf795b52a342e75b5157d3ecd1d168ed2f"
DECODER = "src/rico/domain/mil/decoder.py"


def sha(data: bytes) -> str:
    """Return exact source identity."""
    return hashlib.sha256(data).hexdigest()


def block(text: str, start: str, end: str) -> str:
    """Extract one checked method range, ignoring only the type-check decorator."""
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("decoder method anchor drift")
    return text[text.index(start) : text.index(end)].replace("    @override\n", "")


PREFLIGHT = """import inspect,json,sys,torch
from pathlib import Path
from rico.domain.mil.decoder import FixedBasisDecoder
assert Path(inspect.getfile(FixedBasisDecoder)).resolve()==Path(sys.argv[1]).resolve()
torch.manual_seed(7)
device='cuda'
basis=torch.linalg.qr(torch.randn(32,8,device=device)).Q
head=FixedBasisDecoder(basis,fields=6,width=8)
with torch.no_grad():
 head.activity_gain.copy_(torch.tensor([.4,-.3,.2,0.,.1,.3],device=device))
 head.activity_cap.fill_(.25)
coeff=torch.randn(4,8,device=device)
activity=torch.randn(4,32,6,device=device)
logits=torch.zeros(4,6,device=device,requires_grad=True)
old=head(coeff,activity)
new=head(coeff,activity,gate_logits=logits)
torch.testing.assert_close(new,old)
new.square().mean().backward()
assert logits.grad is not None and logits.grad.abs().sum()>0
torch.testing.assert_close(logits.grad.sum(-1),torch.zeros(4,device=device),atol=1e-7,rtol=0)
challenge=torch.tensor([[5.,-2.,1.,7.,0.,1.],[-2.,5.,1.,0.,1.,-1.]],device=device)
weights=head.activity_weights(challenge)
global_weights=head.activity_weights()
torch.testing.assert_close(weights.abs().sum(-1), global_weights.abs().sum().expand(2))
torch.testing.assert_close(weights,head.activity_weights(challenge+8.))
assert (weights*global_weights>=0).all() and weights[:,3].abs().sum()==0
assert weights[0,0]>weights[1,0] and weights[1,1].abs()>weights[0,1].abs()
print(json.dumps(dict(device=device,neutral_max_abs=float((new-old).abs().max().detach()),
    logit_gradient_norm=float(logits.grad.norm()),global_budget=float(global_weights.abs().sum().detach()),
    routed_budgets=weights.abs().sum(-1).detach().cpu().tolist(),passed=True)))
"""

AUDIT = """        if split=='tune':
            coeff, fields, weights, logits = model.activity.cache
            support=fields.abs().amax(1)>0
            assert weights.shape==support.shape==logits.shape==(82,6)
            head=model.shared_decoder
            global_weights=head.activity_weights()
            torch.testing.assert_close(weights.abs().sum(-1),global_weights.abs().sum().expand(len(weights)),rtol=1e-5,atol=1e-7)
            target64=torch.as_tensor(target,device=weights.device,dtype=torch.float64)
            def metric(pred):
                def std(x):
                    x=x.double()
                    return torch.nn.functional.normalize(x-x.mean(1,keepdim=True),dim=1)
                return (std(pred)*std(target64)).sum(1)
            normal=head(coeff,fields,gate_logits=logits)
            residual=parts[0]-normal
            def test(values, route):
                return metric(head(coeff,values,gate_logits=route)+residual)
            score=metric(parts[0])
            neutral=torch.zeros_like(logits)
            mean_logits=logits.mean(0,keepdim=True).expand_as(logits)
            mean_weights=weights.mean(0)
            ratio=mean_weights.abs()/global_weights.abs().clamp_min(1e-20)
            mean_route=ratio.clamp_min(1e-20).log()[None].expand_as(logits)
            torch.testing.assert_close(head.activity_weights(mean_route)[0],mean_weights,rtol=1e-5,atol=1e-7)
            zero=[]
            field_effect=[]
            for j in range(6):
                removed=fields.clone()
                removed[:,:,j]=0
                zero.append(test(removed,logits))
                y=head(coeff,removed,gate_logits=logits)
                field_effect.append((normal-y).square().mean(1).sqrt())
            def arr(x):return x.detach().cpu().numpy()
            np.savez(folder/'gates.npz',names=outputs['tune_names'],weights=arr(weights),
                logits=arr(logits),support=arr(support),global_weights=arr(global_weights),
                mean_weights=arr(mean_weights),score=arr(score),neutral=arr(test(fields,neutral)),
                constant=arr(test(fields,mean_route)),mean_logits_constant=arr(test(fields,mean_logits)),
                process_zero=arr(test(torch.zeros_like(fields),logits)),
                field_zero=arr(torch.stack(zero,1)),field_effect_rms=arr(torch.stack(field_effect,1)),
                weighted_input_rms=arr((fields*weights[:,None,:]).square().mean(1).sqrt()),
                gain=arr(head.activity_gain))
        assert np.isfinite(outputs[split]).all()
"""


def render(base: bytes, old_decoder: bytes, decoder: bytes) -> str:
    """Transplant exactly the committed routing methods and replace the diagnostics."""
    if sha(base) != BASE:
        raise ValueError("pinned source differs")
    text = base.decode()
    end = "    @torch.no_grad()\n    def initialize("
    old = block(old_decoder.decode(), "    def effective_weight(", end)
    new = block(decoder.decode(), "    def activity_weights(", end)
    # The archive has no runtime @override decorator; identical method bodies.
    text = replace_once(
        text,
        "        runtime(lib, c, level, stop)",
        f"""        runtime(lib, c, level, stop)
        decoder = lib / "rico/domain/mil/decoder.py"
        sub(decoder, {old!r}, {new!r})
        import subprocess
        subprocess.run([sys.executable, "-c", {PREFLIGHT!r}, str(decoder.resolve())],
                       cwd=lib, env=dict(os.environ,PYTHONPATH=str(lib)+os.pathsep+os.environ.get("PYTHONPATH","")),
                       check=True, stdout=(folder/"routing_preflight.json").open("w"))
""".rstrip(),
    )
    text = replace_once(
        text,
        "    gate = torch.ones_like(logits) + 0.0 * logits\\n",
        "",
    )
    text = replace_once(
        text,
        "model.activity.cache = (coefficients,activity,gate,logits)",
        "weights = model.shared_decoder.activity_weights(logits)\\n        model.activity.cache = (coefficients,activity,weights,logits)",
    )
    text = replace_once(
        text,
        "return model.shared_decoder(coefficients,activity*gate[:,None,:])",
        "return model.shared_decoder(coefficients,activity,gate_logits=logits)",
    )
    start = "        sub(job/\"arm/predict.py\",'        assert np.isfinite(outputs[split]).all()',"
    end_anchor = '        span(inf,"    if torch.is_grad_enabled():"'
    a, b = text.index(start), text.index(end_anchor)
    text = text[:a] + start + repr(AUDIT.rstrip()) + ")\n" + text[b:]
    compile(text, "selected_driver.py", "exec")
    return text


def main() -> None:
    """Prepare worker driver and immutable source/decoder snapshots."""
    root = Path.cwd()
    target = root / ".viper/repair/p7_relative_routing"
    target.mkdir(parents=True, exist_ok=True)
    original = root / ".viper/repair/p7_gate_ablation/frozen"
    old = subprocess.check_output(["git", "show", COMMIT + "^:" + DECODER])
    current = subprocess.check_output(["git", "show", COMMIT + ":" + DECODER])
    if current != (root / DECODER).read_bytes():
        raise ValueError("working decoder differs from commit")
    code = render((original / "selected_driver.py").read_bytes(), old, current)
    (target / "selected_driver.py").write_text(code)
    adapter = Path(__file__).read_bytes()
    (target / "relative_routing.py").write_bytes(adapter)
    (target / "decoder.py").write_bytes(current)
    (target / "decoder_prior.py").write_bytes(old)
    trial = json.loads((original / "trial.json").read_text())
    trial.update(
        gate_arm="relative",
        parent_driver=BASE,
        driver=sha(code.encode()),
        routing_commit=COMMIT,
        routing_source_sha256=sha(adapter),
        decoder_source_sha256=sha(current),
        decoder_prior_sha256=sha(old),
        neutral_initialization=True,
    )
    worker = (root / "experiments/p7_benchmark/worker.sh").read_text()
    worker = replace_once(
        worker, "gates.npz spec.json)", "gates.npz spec.json routing_preflight.json)"
    )
    (target / "worker.sh").write_text(worker)
    trial["worker_sha256"] = sha(worker.encode())
    (target / "trial.json").write_text(json.dumps(trial, indent=2) + "\n")
    print(json.dumps(trial, indent=2))


if __name__ == "__main__":
    main()
