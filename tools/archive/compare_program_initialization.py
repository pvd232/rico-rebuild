"""Prespecified FIT-only response-SVD versus reduced-rank ridge screen."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_process_programs import ProcessPrograms

ROOT = Path("/home/machina/rico-controlstate-stopping-experiment")
RANK = 128
RIDGE = 0.01
SEED = 881791
ARMS = ("response_svd", "reduced_rank_ridge", "uncompressed_ridge")
PROTOCOL = (
    Path(__file__).resolve().parents[1]
    / "docs/results/direct_mil_gap/regulatory_priors/program_initialization_v1/PROTOCOL.md"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def pd(x, y):
    x = x - x.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-8)


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


@torch.no_grad()
def right_basis(y, rank=RANK):
    values, left = torch.linalg.eigh(y @ y.T)
    values, left = values[-rank:], left[:, -rank:]
    assert float(values.min()) > 0
    v = (y.T @ left) / values.sqrt()[None]
    error = float((v.T @ v - torch.eye(rank, device=y.device)).abs().max())
    assert error < 0.002, error
    return v


@torch.no_grad()
def fit_bases(x, y, rank=RANK):
    """RRR uses Y' K(K+lambda I)^-1 Y, not squared fitted responses."""
    kernel = x @ x.T
    penalty = RIDGE * len(x)
    chol = torch.linalg.cholesky(kernel + penalty * torch.eye(len(x), device=x.device))
    alpha = torch.cholesky_solve(y, chol)
    eig, q = torch.linalg.eigh(kernel)
    eig = eig.clamp_min(0)
    weighted = (eig / (eig + penalty)).sqrt()[:, None] * (q.T @ y)
    bases = dict(
        response_svd=right_basis(y, rank),
        reduced_rank_ridge=right_basis(weighted, rank),
    )
    return alpha, bases, weighted


@torch.no_grad()
def activities(graph, rows):
    base = MechanismActivity(graph)
    base.execution = "fused"
    program = ProcessPrograms(base, graph, RANK)
    program.program_depth = 0
    program.eval()
    x = torch.cat([program.activities(batch) for batch in rows.split(128)])
    assert program.router is None and program.connected_readout is None
    return x, dict(
        groups=x.shape[1],
        rank=RANK,
        program_depth=0,
        process_states=len(program.process_nodes),
        nonzero_queries=int(x.norm(dim=1).gt(1e-8).sum()),
        seed_logits=base.seed_logits.detach().cpu().tolist(),
        activity_sha256=array_sha(x),
        grouping="Existing response-free FIT graph grouping, fixed across folds; held-out identities may contribute membership covariates, never responses.",
    )


@torch.no_grad()
def numerical_check():
    gen = torch.Generator(device="cuda").manual_seed(192781)
    x = torch.randn((24, 13), device="cuda", generator=gen)
    y = torch.randn((24, 19), device="cuda", generator=gen)
    alpha, bases, _ = fit_bases(x, y, 4)
    lam = RIDGE * len(x)
    gram = x.T @ x + lam * torch.eye(x.shape[1], device="cuda")
    # Independent whitened primal construction of the constrained optimum.
    eig, q = torch.linalg.eigh(gram)
    invsqrt = (q / eig.sqrt()[None]) @ q.T
    _, _, vh = torch.linalg.svd(invsqrt @ x.T @ y, full_matrices=False)
    expected = vh[:4].T
    v = bases["reduced_rank_ridge"]
    error = float((v @ v.T - expected @ expected.T).abs().max())
    assert error < 2e-4, error
    primal = torch.linalg.solve(gram, x.T @ y)
    ridge_error = float((x.T @ alpha - primal).abs().max())
    assert ridge_error < 2e-4, ridge_error
    return dict(
        primal_RRR_projector_max_error=error, primal_ridge_max_error=ridge_error
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / "screen.json"
    if target.exists():
        prior = json.loads(target.read_text())
        assert (
            prior["revision"] == os.environ["GITHUB_SHA"]
            and prior["status"] == "complete"
        )
        print("PROGRAM_INIT_SCREEN", json.dumps(prior), flush=True)
        return
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(192781)
    check = numerical_check()
    gp = ROOT / "direct_mil_mechanisms/36715056818-1/mechanism_graph.npz"
    tp = ROOT / "direct_mil_external_splits/36560927982-1/expanded/truth/fit.npz"
    assert sha(gp) == "bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5"
    assert sha(tp) == "189cfff0e4726e146545416f485daf3f7f51ab719c1e66bdfdd22d963f10790b"
    graph = dict(np.load(gp, allow_pickle=False))
    truth = dict(np.load(tp, allow_pickle=True))
    rows = np.flatnonzero(graph["splits"] == "fit")
    np.testing.assert_array_equal(truth["perts"], graph["perturbations"][rows])
    assert len(np.unique(truth["perts"])) == len(rows) == 1703
    y = torch.as_tensor(truth["historical"], device="cuda", dtype=torch.float32)
    assert y.shape == (1703, 5000) and bool(torch.isfinite(y).all())
    x, geometry = activities(graph, torch.as_tensor(rows, device="cuda"))
    folds = torch.randperm(
        len(y),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(SEED),
    ).tensor_split(3)
    fold_id = torch.empty(len(y), dtype=torch.int64, device="cuda")
    predictions = {name: torch.zeros_like(y) for name in ARMS}
    result = dict(
        status="running",
        revision=os.environ["GITHUB_SHA"],
        run_id=os.environ["GITHUB_RUN_ID"],
        protocol_sha256=sha(PROTOCOL),
        inputs={str(p): sha(p) for p in (gp, tp)},
        environment=dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            GPU=torch.cuda.get_device_name(),
            TF32=False,
            CPU_threads=1,
        ),
        numerical_check=check,
        representation=geometry,
        folds=[],
        protocol=dict(
            rank=RANK,
            ridge_per_training_identity=RIDGE,
            fold_seed=SEED,
            folds=3,
            intercept=False,
            centering=False,
            target="Direct historical 5000-gene response; no residual target.",
            response_access="FIT only. Response basis and all regression coefficients rebuilt on outer training identities. TUNE and HOLD truth never opened.",
            gate="Reduced-rank ridge held-out PD strictly greater than response-SVD in all three fixed FIT folds.",
            purpose="Initialization screen, not full predictor accuracy. The uncompressed map is a diagnostic reference, not a generalization ceiling.",
        ),
    )
    for f, test in enumerate(folds):
        tick = time.perf_counter()
        train = torch.cat([folds[i] for i in range(3) if i != f])
        assert not bool(torch.isin(train, test).any())
        fold_id[test] = f
        xt, yt = x[train], y[train]
        alpha, bases, weighted = fit_bases(xt, yt)
        full = (x[test] @ xt.T) @ alpha
        predictions["uncompressed_ridge"][test] = full
        coefficients = xt.T @ alpha
        row = dict(
            fold=f,
            train=len(train),
            test=len(test),
            train_index_sha256=array_sha(train),
            test_index_sha256=array_sha(test),
            train_identities=truth["perts"][train.cpu().numpy()].astype(str).tolist(),
            test_identities=truth["perts"][test.cpu().numpy()].astype(str).tolist(),
            arms={},
        )
        for name, v in bases.items():
            pred = (full @ v) @ v.T
            predictions[name][test] = pred
            b = (coefficients @ v) @ v.T
            objective = (yt - xt @ b).square().sum() + RIDGE * len(
                train
            ) * b.square().sum()
            row["arms"][name] = dict(
                PD=float(pd(pred, y[test]).mean()),
                MSE=float((pred - y[test]).square().mean()),
                ridge_objective=float(objective),
                basis_sha256=array_sha(v),
                raw_response_energy_captured=float(
                    (yt @ v).square().sum() / yt.square().sum()
                ),
                predictable_regularized_energy_captured=float(
                    (weighted @ v).square().sum() / weighted.square().sum()
                ),
                orthonormal_max_error=float(
                    (v.T @ v - torch.eye(RANK, device="cuda")).abs().max()
                ),
            )
        row["arms"]["uncompressed_ridge"] = dict(
            PD=float(pd(full, y[test]).mean()),
            MSE=float((full - y[test]).square().mean()),
        )
        svd, rrr = row["arms"]["response_svd"], row["arms"]["reduced_rank_ridge"]
        assert rrr["ridge_objective"] <= svd["ridge_objective"] * (1 + 5e-5)
        row["RRR_minus_SVD_PD"] = rrr["PD"] - svd["PD"]
        row["RRR_minus_SVD_MSE"] = rrr["MSE"] - svd["MSE"]
        row["subspace_overlap"] = float(
            (bases["response_svd"].T @ bases["reduced_rank_ridge"]).square().sum()
            / RANK
        )
        torch.cuda.synchronize()
        row["seconds"] = time.perf_counter() - tick
        result["folds"].append(row)
        write(a.out / f"fold_{f}.json", row)
        print(
            "PROGRAM_INIT_FOLD",
            json.dumps({k: v for k, v in row.items() if not k.endswith("_identities")}),
            flush=True,
        )
    scores = {name: pd(pred, y) for name, pred in predictions.items()}
    coverage = x.norm(dim=1) > 1e-8
    result["arms"] = {
        name: dict(
            PD=float(scores[name].mean()),
            MSE=float((pred - y).square().mean()),
            supported_PD=float(scores[name][coverage].mean()),
            zero_support_PD=float(scores[name][~coverage].mean()),
        )
        for name, pred in predictions.items()
    }
    delta = scores["reduced_rank_ridge"] - scores["response_svd"]
    boot = torch.randint(
        len(y),
        (2000, len(y)),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(81919),
    )
    ci = torch.quantile(
        delta[boot].mean(1), torch.tensor([0.025, 0.975], device="cuda")
    )
    result["paired_RRR_minus_SVD"] = dict(
        PD=float(delta.mean()),
        interval95=ci.cpu().tolist(),
        fraction_positive=float((delta > 0).float().mean()),
        uncertainty="Identity bootstrap conditional on these three fixed fits; excludes refitting/fold/seed variability.",
    )
    result["gate_passed"] = all(f["RRR_minus_SVD_PD"] > 0 for f in result["folds"])
    result["next_action"] = (
        "Run prespecified matched joint-training follow-up."
        if result["gate_passed"]
        else "Stop this initialization hypothesis; no joint-training follow-up."
    )
    arrays = a.out / "per_identity_scores.npz"
    np.savez_compressed(
        arrays,
        perts=truth["perts"],
        fold=fold_id.cpu().numpy(),
        supported=coverage.cpu().numpy(),
        **{k: v.cpu().numpy() for k, v in scores.items()},
    )
    result["scores_sha256"] = sha(arrays)
    result.update(
        status="complete",
        seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    write(target, result)
    print(
        "PROGRAM_INIT_SCREEN",
        json.dumps(
            {
                **result,
                "folds": [
                    {k: v for k, v in f.items() if not k.endswith("_identities")}
                    for f in result["folds"]
                ],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
