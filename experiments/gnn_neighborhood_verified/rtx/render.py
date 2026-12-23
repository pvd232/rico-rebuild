"""Generate one isolated variant after the matched G source builder runs.

Treat edits as versioned changes to the private runtime, with fail-closed anchors.
Each level includes all earlier changes. The full audit remains available at 0.
"""

import hashlib
import math
from pathlib import Path

from .recipe import rates


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sub(path: Path, old: str, new: str, count: int = 1) -> None:
    code = path.read_text()
    if code.count(old) != count:
        raise ValueError((path, old, code.count(old)))
    path.write_text(code.replace(old, new))


def span(path: Path, start: str, end: str, new: str) -> None:
    s = path.read_text()
    if s.count(start) != 1:
        raise ValueError(start)
    a = s.index(start)
    path.write_text(s[:a] + new + s[s.index(end, a) :])


def sources(job: Path, c: dict[str, float], level: int, stop: int) -> None:
    arm = job / "arm"
    place = job / "placement"
    hooks = place / "hooks.py"
    raw = arm / "raw_fit.py"
    pred = arm / "predict.py"
    k = int(c["neighbors"])
    sub(raw, "SEEDS = (123464, 123465, 123466)", "SEEDS = tuple(range(123464,123470))")
    sub(raw, "fixed_epoch_16", f"fixed_epoch_{stop}")
    sub(
        raw,
        "    spec = dict(",
        """    spec = dict(
        experiment=json.loads((folder.parent/"trial.json").read_text()),""",
    )
    sub(pred, '==len(tr["history"])==16', f'==len(tr["history"])=={stop}')
    sub(pred, 'record={"epoch":16', f'record={{"epoch":{stop}')
    sub(
        place / "response_init.py",
        "    w += rate * (a.T @ (scores - a @ w))",
        f"""    for _ in range({int(c["init_steps"]) - 1}):
        w += rate * (a.T @ (scores - a @ w))""",
    )
    sub(
        hooks,
        "int(hidden.sum()) == 341",
        f"int(hidden.sum()) == {math.ceil(1703 * c['hidden_fraction'])}",
    )
    sub(
        hooks,
        "metric_regularization=0.1",
        f"metric_regularization={c['orthogonality']}",
    )
    sub(hooks, "reconstruction=0.1", f"reconstruction={c['reconstruction_weight']}")
    sub(
        hooks,
        "        masked_proxy=0.1,",
        "        masked_proxy=1.0,  # already unweighted",
    )
    sub(
        hooks, '0.1 * raw["masked_proxy"]', f'{c["proxy_weight"]} * raw["masked_proxy"]'
    )
    sub(
        hooks,
        '        lr=[g["lr"]',
        """        rate_by_role={g["study_role"]:g["lr"] for o in (opt,gain) for g in o.param_groups},
        lr=[g["lr"]""",
    )
    sub(
        hooks, 'if record["step"] == 1:', 'if record["step"] in (1,45,112,224,336,448):'
    )
    if level >= 1:
        sub(
            hooks,
            "    base = total",
            """    if not objectives and step not in (1,45,112,224,336,448):
        record.update(blocks=None, branches={}, roots=0, base_loss=float(total.detach()),
                      total=float(total.detach()),rng_end=sha(torch.cuda.get_rng_state()))
        return total, {}
    base = total""",
        )
        sub(
            hooks,
            'record["delta"] = {k: float(torch.stack(v).sum().sqrt()) for k, v in deltas.items()}',
            'record["delta"] = {k: float(torch.stack(v).sum().sqrt()) for k, v in deltas.items()} if before else None',
        )
    if level >= 3:
        sub(
            hooks,
            "    torch.cuda.synchronize()",
            "    # Checks below still run before each update.",
        )
        sub(
            hooks,
            "batch in (1, 14) or (epoch, batch) == (4, 3)",
            "14*(epoch-1)+batch in (1,45,112,224,336,448)",
        )
        sub(
            hooks,
            "raw = {k: float(v.detach()) for k, v in parts.items()}",
            "raw = dict(zip(parts,torch.stack([v.detach() for v in parts.values()]).tolist(),strict=True))",
        )
        sub(hooks, "        weighted={**raw,", "        measured=raw, weighted={**raw,")
        sub(
            hooks,
            '    with (out / name).open("a") as f:',
            """    if name=="steps.jsonl":
        pending.append(json.dumps(d,allow_nan=False))
        if d["step"]%14==0:
            with (out/name).open("a") as f:
                f.write(chr(10).join(pending)+chr(10))
            pending.clear()
        return
    with (out / name).open("a") as f:""",
        )
        sub(
            hooks,
            "capture = False\n\n\ndef write",
            "pending = []\ncapture = False\n\n\ndef write",
        )
    step = arm / "step_layers.py"
    sub(step, "torch.arange(17,", f"torch.arange({k + 1},")
    sub(step, "query[:, None], 18)", f"query[:, None], {k + 2})")
    sub(step, ".topk(16,", f".topk({k},")
    for file in (step, arm / "wide.py"):
        sub(file, "logits / 0.18", f"logits / {c['proxy_temp']}")
    sub(arm / "wide.py", "scores.topk(16,", f"scores.topk({k},")


def runtime(lib: Path, c: dict[str, float], level: int, stop: int) -> None:
    mil = lib / "rico/domain/mil"
    t = mil / "training.py"
    g = mil / "graph_encoder.py"
    gp = mil / "graph_neighborhoods.py"
    inp = mil / "inputs.py"
    k = int(c["neighbors"])
    sub(inp, "math.ceil(0.2 * self.n)", f"math.ceil({c['hidden_fraction']} * self.n)")
    sub(g, ".topk(17,dim=1)", f".topk({k + 1},dim=1)")
    for p in [inp, gp]:
        for old, new in [
            ("topk(17,", f"topk({k + 1},"),
            ("torch.arange(17,", f"torch.arange({k + 1},"),
            ("~valid, 18)", f"~valid, {k + 2})"),
            ("topk(16,", f"topk({k},"),
            ("logits / 0.18", f"logits / {c['proxy_temp']}"),
        ]:
            sub(p, old, new, 2 if p == inp and old == "topk(17," else 1)
    if level >= 2:
        # Seed only observed rows here. reweight supplies every missing row with
        # current, differentiable donors before either graph layer can read it.
        sub(
            gp,
            "        values: torch.Tensor | None = None,\n    ) -> GraphPack:",
            "        values: torch.Tensor | None = None,\n        dynamic: bool = False,\n    ) -> GraphPack:",
        )
        a = gp.read_text()
        original = a[a.index("        top = (") : a.index("        row = self.row[gn]")]
        sub(
            gp,
            original,
            "        if not dynamic:\n"
            + "".join("    " + line for line in original.splitlines(True)),
        )
        sub(
            gp,
            "seed[gp] = torch.where(observed[:, None], values[row.clamp_min(0)], proxy)",
            "seed[gp] = torch.where(observed[:, None], values[row.clamp_min(0)], 0.0 if dynamic else proxy)",
        )
        sub(
            g,
            '                    graph.get("values"),',
            '                    graph.get("values"), dynamic=top is not None,',
        )
    sub(t, " * noise_std * 0.6", f" * noise_std * {c['noise']}")
    sub(t, "aux=0.1*", f"aux={c['reconstruction_weight']}*")
    sub(
        t,
        "total = total + 0.1 * loss_proxy",
        f"total = total + {c['proxy_weight']} * loss_proxy",
    )
    sub(
        lib / "rico/loss/mil/objective.py",
        "0.1 * (matrix.T",
        f"{c['orthogonality']} * (matrix.T",
    )
    sub(mil / "retrieval.py", "math.log(0.115)", f"math.log({c['initial_temp']})")
    sub(
        mil / "retrieval.py",
        "self.matrix.new_zeros(())",
        f"self.matrix.new_tensor({math.log(c['annotation_ratio'])})",
    )
    sub(
        t,
        "    v2.initialize(model,optimizer,gain_optimizer,env)",
        f"""    from rtx.fastpath import group_rates
    group_rates(model,optimizer,gain_optimizer,{rates(c)!r},{c["backbone_decay"]})
    v2.initialize(model,optimizer,gain_optimizer,env)""",
    )
    sub(
        t,
        '0.001 * group.get("multiplier", 1.0) * lr_multiplier',
        'group["study_peak"] * lr_multiplier',
    )
    sub(t, "if epoch == 16:", f"if epoch in (8,12,16,20,24,28,32,{stop}):")
    sub(
        t,
        'termination = "matched_epoch" if epoch==16 else None',
        f'termination = "matched_epoch" if epoch=={stop} else None',
    )
    sub(t, 'rule="fixed_epoch_16"', f'rule="fixed_epoch_{stop}"')
    sub(
        t,
        "fresh_teacher=True",
        'fresh_teacher=not (Path(os.environ["V2_OUT"])/"cache-hit.json").exists()',
    )
    sub(t, "import hashlib", "import hashlib\nfrom pathlib import Path")
    runner = lib / "tune_mil.py"
    sub(
        runner,
        "        teacher = initialize_teacher(data, state, pool, recipe)",
        f"""        from rtx.fastpath import cached_teacher
        teacher = cached_teacher(initialize_teacher,data,state,pool,recipe,files,output,{level})""",
    )
    sub(
        runner,
        "            assert data.tune_truth is not None",
        """            import shutil
            shutil.copyfile(model_path,output/f"model-{payload['epoch']}.pt")
            assert data.tune_truth is not None""",
    )
    sub(
        mil / "teacher.py",
        "v2.draws.update(gather.tobytes())",
        "from rtx.fastpath import observe_draw\n        observe_draw(v2.draws,gather.tobytes())",
    )
    sub(
        t,
        "            losses[name] = losses.get(name, 0.0) + len(rows) * float(value.detach())",
        "            losses[name] = losses.get(name, 0.0) + len(rows) * "
        + (
            'v2.record["weighted"][name]'
            if level >= 3
            else f'(float(value.detach()) * ({c["proxy_weight"]} if name=="masked_proxy" else 1.0))'
        ),
    )
    if level >= 4:
        span(
            mil / "inference.py",
            "    if torch.is_grad_enabled():",
            "    activity = torch.cat(\n        [model.activity",
            """    if torch.is_grad_enabled():
        activity = torch.cat([model.activity.forward_with_basis(q,basis) for q in rows.split(32)])
        return model.shared_decoder(coefficients,activity)
""",
        )
    for path in (
        gp,
        g,
        inp,
        t,
        runner,
        mil / "teacher.py",
        mil / "inference.py",
        mil / "retrieval.py",
        lib / "rico/loss/mil/objective.py",
    ):
        compile(path.read_text(), str(path), "exec")
