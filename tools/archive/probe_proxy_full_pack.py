"""Bounded memory probe for evaluating all query graphs in a single GPU pack."""

import gc
import json
import sys
import time
from pathlib import Path

import torch

from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.archive.biological import biological_environment
from rico.domain.shared_program.inputs import (
    load_response_data,
    load_tensor_input,
    read_manifest,
)
from rico.domain.shared_program.model import construct_model

folder = Path("inputs/unified")
manifest = read_manifest(folder / "manifest.json")
data = load_response_data(folder / "response_data.pt", manifest)
state = load_tensor_input("dependency", folder / "dependency.pt", manifest)
# The probe needs a valid key shape for construction, not a trained teacher.
state["keys"] = torch.nn.functional.normalize(state["memory"], dim=1)
env = data.environment(state)
model, _ = construct_model(
    data,
    env,
    123464,
    architecture=Architecture(
        ag_context="affine", unified_width=176, proxy_mode="learned"
    ),
)
model.eval()
report = {
    "queries": 1703,
    "mode": "full_query_pack_grad"
    if "--grad" in sys.argv
    else "full_query_pack_no_grad",
    "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
}
try:
    with (
        torch.set_grad_enabled("--grad" in sys.argv),
        biological_environment(model, env) as current,
        model.core.reuse_evidence(),
    ):
        ep = current.episodes
        roots = ep.roots["fit"]
        node_count = int((ep.node_table[1][roots + 1] - ep.node_table[1][roots]).sum())
        edge_count = int(
            (ep.edge_tables[0][1][roots + 1] - ep.edge_tables[0][1][roots]).sum()
        )
        report.update(
            packed_nodes=node_count,
            first_layer_edges=edge_count,
            kv_tensor_bytes=node_count * 12 * 128 * 4,
            edge_projection_bytes=edge_count * 128 * 4,
        )
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        pack = ep.prepare(roots)
        graph = dict(roots=roots, packs=[pack], pack_chunk=len(roots))
        result = model.query(current.context["student_features"]["fit"], graph)
        if "--grad" in sys.argv:
            result.square().mean().backward()
        torch.cuda.synchronize()
        report.update(
            fits=True,
            seconds=time.monotonic() - start,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            output_shape=list(result.shape),
        )
except torch.OutOfMemoryError as error:
    report.update(
        fits=False,
        error=str(error).split("\n")[0],
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
out = Path(
    "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_full_pack_probe.json"
)
out.parent.mkdir(parents=True, exist_ok=True)
out.with_name(
    out.stem + ("_grad" if "--grad" in sys.argv else "") + out.suffix
).write_text(json.dumps(report, indent=2) + "\n")
print("FULL_PACK_PROBE", json.dumps(report), flush=True)
