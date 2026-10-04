import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from viper.config import MetricConfig
from viper.metrics import MetricContext

from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.shared_program.model import (
    construct_model,
    optimizers,
    predict_split,
    prepare,
)
from rico.domain.shared_program.objective import compute_objective
from rico.domain.shared_program.serialization import seed_all, tensor_sha256
from rico.domain.shared_program.teacher import (
    CellResponseTeacher,
    ResidentCellPool,
    cell_bank,
)
from rico.domain.shared_program.training import objective_inputs
from rico.metrics.pearson_delta import pearson_delta
from rico.metrics.shared_program_objective import shared_program_objective

tick = time.monotonic()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
root = Path.cwd()
folder = root / "inputs/shared_program_external"
m = read_manifest(folder / "manifest.json")
data = load_response_data(folder / "response_data.pt", m)
state = load_tensor_input("dependency", folder / "dependency.pt", m)
pool = ResidentCellPool(**load_tensor_input("cell_pool", folder / "cell_pool.pt", m))
with np.load(folder / "tune_truth.npz") as z:
    data.tune_truth = torch.as_tensor(z["historical"], device="cuda")
seed_all(123460)
teacher = CellResponseTeacher(128, 123460).eval()
with torch.no_grad():
    state["keys"], _ = cell_bank(teacher, data.fit_view(state), pool, "all")
env = data.environment(state)
basis_hash = tensor_sha256(state["basis"])
results = []
arms = [
    ("scalar", Architecture(), 0),
    ("eight", Architecture(program_fields=8), 0),
    ("full32", Architecture(program_fields=33), 0),
    ("affine", Architecture(ag_context="affine"), 0),
    ("off", Architecture(ag_context="off"), 0),
    ("load_zero", Architecture(loading_conditioner="zero"), 0),
    ("load_real", Architecture(loading_conditioner="real"), 0),
    ("load_shuffle", Architecture(loading_conditioner="shuffled"), 0),
    ("fallback", Architecture(process_fallback="evidence_shared"), 0),
    ("propagation", Architecture(), 12),
]
for label, architecture, depth in arms:
    model, meta = construct_model(data, env, 123460, 32, depth, architecture)
    optimizer, gain_optimizer = optimizers(model)
    assert {id(p) for p in model.parameters() if p.requires_grad} == {
        id(p)
        for op in (optimizer, gain_optimizer)
        for g in op.param_groups
        for p in g["params"]
    }
    assert "basis" in dict(model.shared_decoder.named_buffers())
    assert tensor_sha256(model.shared_decoder.basis) == basis_hash
    model.eval()
    with torch.no_grad():
        prediction = predict_split(model, env, "tune")
    assert torch.isfinite(prediction).all()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    restored, _ = construct_model(data, env, 123460, 32, depth, architecture)
    restored.load_state_dict(torch.load(buf, weights_only=True), strict=True)
    restored.eval()
    with torch.no_grad():
        replay = predict_split(restored, env, "tune")
    assert torch.equal(prediction, replay)
    metric = pearson_delta(
        MetricContext(config=MetricConfig()),
        predictions=prediction,
        targets=data.tune_truth,
    )
    del restored, replay, buf
    model.train()
    rows = torch.arange(8, device="cuda")
    hidden = env.episodes.hide(rows, torch.Generator(device="cuda").manual_seed(18))
    with model.core.reuse_evidence():
        batch = objective_inputs(
            data,
            model,
            env,
            rows,
            prepare(env.episodes, env.episodes.roots["fit"][rows], hidden),
            hidden,
        )
        result = compute_objective(batch)
    reported = shared_program_objective(
        MetricContext(config=MetricConfig()), batch=batch.detached()
    )
    assert abs(float(result.total.detach()) - reported) < 1e-6
    result.total.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    assert model.shared_decoder.basis.grad is None
    results.append(
        {
            "arm": label,
            "strict_reload_equal": True,
            "finite_gradients": True,
            "fixed_basis": True,
            "metric_finite": bool(np.isfinite(metric)),
            "objective_matches_viper": True,
        }
    )
    print("CUDA_ARM_PASSED", label, flush=True)
    del model, optimizer, gain_optimizer, batch, result, prediction
    torch.cuda.empty_cache()
report = {
    "passed": True,
    "scope": "Full prepared data; fresh untrained teacher; construction, strict reload, one objective backward, VIPER metric/objective parity. No performance conclusion.",
    "source": __import__("subprocess")
    .check_output(["git", "rev-parse", "HEAD"], text=True)
    .strip(),
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(),
    "seconds": time.monotonic() - tick,
    "arms": results,
}
out = (
    root
    / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/cuda_suite_20261003.json"
)
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
