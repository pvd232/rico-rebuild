"""Paired donor movement and agreement, evaluated after endpoint locking."""

from pathlib import Path

import numpy as np

from confirm.validation import digest, lean, manifest, read_rows, require


def donors(root: Path) -> dict[str, list[int]]:
    q = []
    fit = None
    hashes = manifest(root / "donor.sha")
    with np.load(root / "tune.npz") as truth:
        names = truth["perts"].tolist()
        y = truth["historical"].astype(float)
    for arm in ("U", "C"):
        path = root / f"donor_{arm}.npz"
        require(digest(path) == hashes[path.name], "donor replay digest")
        with np.load(path) as d, np.load(root / arm / "predictions.npz") as p:
            np.testing.assert_array_equal(d["names"], p["tune_names"])
            np.testing.assert_array_equal(d["prediction"], p["tune"])
            order = d["names"].tolist()
            x = d["q"][[order.index(g) for g in names]]
            require(
                x.shape == (82, 1703)
                and x.dtype == np.dtype("<f4")
                and bool(np.all(x > 0)),
                "donor domain",
            )
            q.append(x)
            if fit is None:
                fit = d["fit"]
            else:
                np.testing.assert_array_equal(fit, d["fit"])
    if fit is None or fit.shape != (1703, 5000):
        raise ValueError("FIT")
    f = fit.astype(float)
    sim = (y / np.linalg.norm(y, axis=1, keepdims=True)) @ (
        f / np.linalg.norm(f, axis=1, keepdims=True)
    ).T
    truth_ids = np.argsort(-sim, axis=1, kind="stable")[:, :96]
    logits = np.take_along_axis(sim, truth_ids, axis=1) / 0.2
    weights = np.exp(logits)
    weights /= weights.sum(1, keepdims=True)
    top = [np.argsort(-x, axis=1, kind="stable")[:, :16] for x in q]
    paths = root / "donor.txt"
    with paths.open("w") as h:
        for i in range(82):
            for row in [
                truth_ids[i],
                top[0][i],
                top[1][i],
                q[0][i].view("<u4"),
                q[1][i].view("<u4"),
            ]:
                print(" ".join(map(str, row.tolist())), file=h)
    a, b, shared, tv = map(int, lean("Donor", paths).split())
    require(
        abs(tv / 10**12 - np.abs(q[0].astype(float) - q[1]).sum() / 164) < 1.01e-12,
        "TV",
    )
    result = {
        "U_hits": [a, 1312],
        "C_hits": [b, 1312],
        "shared": [shared, 1312],
        "tv": [tv, 10**12],
    }
    for i, arm in enumerate(("U", "C")):
        hit = sum(len(set(x) & set(z)) for x, z in zip(top[i], truth_ids, strict=True))
        require(hit == [a, b][i], "overlap")
        ce = -(
            weights * np.log(np.take_along_axis(q[i].astype(float), truth_ids, axis=1))
        ).sum(1)
        result[arm + "_CE"] = [int(round(float(ce.mean()) * 10**12)), 10**12]
    steps = read_rows(root / "C/steps.jsonl")[44:]
    result["retained"] = [
        sum(s["visible"]["retained"] for s in steps),
        96 * sum(s["n"] for s in steps),
    ]
    result["head_limits"] = [
        sum(
            min(
                s["blocks"],
                key=lambda k: s["blocks"][k]["ref"] / (s["blocks"][k]["post"] + 1e-12),
            )
            == "head"
            for s in steps
        ),
        180,
    ]
    head = [s["blocks"]["head"] for s in steps]
    result["opposed"] = [sum(h["ref_post"] < 0 for h in head), 180]
    result["strongly_opposed"] = [sum(h["ref_post"] < -0.5 for h in head), 180]
    result["head_reduced"] = [
        sum("head" in s["branches"]["post"]["reduced"] for s in steps),
        180,
    ]
    result["head_reference_cosine"] = [
        round(sum(h["ref_post"] for h in head) * 10**9),
        180 * 10**9,
    ]
    for group in ("head", "W", "layers.0", "layers.1"):
        ratios = [
            s["branches"]["post"]["weights"][group]
            * s["blocks"][group]["post"]
            / s["blocks"][group]["ref"]
            for s in steps
        ]
        result[group + "_ratio"] = [round(sum(ratios) * 10**9), 180 * 10**9]
    expected = manifest(root / "probe.sha")
    require(
        digest(root / "prior.npz")
        == "a71424401f5d36a15184fee12371dd3a7e715e773066a5feeef45582889800c4",
        "previous C predictions",
    )
    require(
        digest(root / "probe.py")
        == "60f728e39a9b54f2b332a0f1f1a8843e00338e67e800688cca3c3022d91408f6"
        and digest(root / "probe.sh")
        == "94792d30945a8ed6c3478aeec1fda9af344d2be7107dd468bc8580afacfd993e",
        "probe identity",
    )
    batch = np.asarray([128] * 13 + [39])
    for label in ("U", "P", "C"):
        path = root / f"probe_{label}.npz"
        require(digest(path) == expected[path.name], "probe digest")
        endpoint = (
            root / "prior.npz" if label == "P" else root / label / "predictions.npz"
        )
        with np.load(path) as d, np.load(endpoint) as pred:
            np.testing.assert_array_equal(d["prediction"], pred["tune"])
            np.testing.assert_array_equal(d["names"], pred["tune_names"])
            order = d["names"].tolist()
            v = d["q"][[order.index(g) for g in names]]
            if label == "P":
                loss = -(
                    weights
                    * np.log(np.take_along_axis(v.astype(float), truth_ids, axis=1))
                ).sum(1)
                result["P_CE"] = [round(float(loss.mean()) * 10**12), 10**12]
            else:
                np.testing.assert_array_equal(v, q[int(label == "C")])
            loss = d["ce"]
            require(
                loss.shape == (14,) and bool(np.all(np.isfinite(loss))), "FIT losses"
            )
            result[label + "_FIT_CE"] = [
                round(float(loss @ batch) * 10**9),
                1703 * 10**9,
            ]
    return result
