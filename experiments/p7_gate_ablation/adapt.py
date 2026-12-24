"""Render two matched P7 gate arms from the verified early-stopping driver."""

import hashlib
import json
from pathlib import Path

from experiments.p7_benchmark.adapt import replace_once

EARLY_STOP_DRIVER = "22082f80444ae5820cd105c8528e9b458df6bbcd2c67ebea9ccba3f5e28a409c"
ARMS = ("centered", "frozen")


def render(source: Path, destination: Path, arm: str) -> str:
    """Change the process gate only; both arms have unit initial gating."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EARLY_STOP_DRIVER or arm not in ARMS:
        raise ValueError("driver or arm differs")
    text = raw.decode()
    text = replace_once(
        text,
        "nn.init.constant_(self.gate[-1].bias, math.log(9.0))",
        "nn.init.zeros_(self.gate[-1].bias)",
    )
    text = replace_once(
        text,
        "        sub(m,'activity = model.activity(rows)','activity = model.activity(rows) * 0.9')\n",
        "",
    )
    gate = (
        "2.0 * logits.sigmoid()"
        if arm == "centered"
        else "torch.ones_like(logits) + 0.0 * logits"
    )
    text = replace_once(
        text,
        "    gate = model.activity.gate(query).sigmoid()\\n",
        f"    logits = model.activity.gate(query)\\n    gate = {gate}\\n",
    )
    text = replace_once(
        text,
        "model.activity.cache = (coefficients,activity,gate)",
        "model.activity.cache = (coefficients,activity,gate,logits)",
    )
    text = replace_once(
        text,
        "coeff, fields, gate = model.activity.cache",
        "coeff, fields, gate, logits = model.activity.cache",
    )
    text = replace_once(
        text,
        "            fixed=[]\\n",
        "            fixed=[]\\n            field_effect=[]\\n",
    )
    text = replace_once(
        text,
        "                zero.append(test(forced))\\n",
        "                zero.append(test(forced))\\n                removed=model.shared_decoder(coeff,fields*forced[:,None,:])\\n                field_effect.append((normal-removed).square().mean(1).sqrt())\\n",
    )
    text = replace_once(
        text,
        "constant=arr(test(mean.expand_as(gate))),mean=arr(mean),gain=arr(model.shared_decoder.activity_gain))",
        "constant=arr(test(mean.expand_as(gate))),one=arr(test(torch.ones_like(gate))),process_zero=arr(test(torch.zeros_like(gate))),logits=arr(logits),field_effect_rms=arr(torch.stack(field_effect,1)),field_input_rms=arr((fields*gate[:,None,:]).square().mean(1).sqrt()),mean=arr(mean),gain=arr(model.shared_decoder.activity_gain))",
    )
    hook = '    record["seconds"] = time.monotonic() - record.pop("start")'
    diagnostic = """    if record["step"] == 1 or record["step"] % 14 == 0:
        record["process_gate"] = {
            name: {"parameter_norm": float(p.detach().norm()),
                   "postclip_gradient_norm": float(p.grad.detach().norm()) if p.grad is not None else None}
            for name, p in model.named_parameters() if ".gate." in name
        }
"""
    text = replace_once(
        text,
        '    sub(job / "placement/hooks.py", \'    write("epochs.jsonl", meta)\'',
        f'    sub(job / "placement/hooks.py", {hook!r}, {diagnostic + hook!r})\n'
        '    sub(job / "placement/hooks.py", \'    write("epochs.jsonl", meta)\'',
    )
    compile(text, str(destination), "exec")
    destination.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    """Create separate arm trials and exact generated driver identities."""
    root = Path.cwd()
    target = root / ".viper/repair/p7_gate_ablation"
    source = root / ".viper/repair/p7_benchmark/selected_driver.py"
    trial = json.loads((root / "experiments/p7_benchmark/trial.json").read_text())
    for arm in ARMS:
        folder = target / arm
        folder.mkdir(parents=True, exist_ok=True)
        digest = render(source, folder / "selected_driver.py", arm)
        cfg = dict(trial, parent_driver=EARLY_STOP_DRIVER, driver=digest, gate_arm=arm)
        (folder / "trial.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(arm, digest, flush=True)


if __name__ == "__main__":
    main()
