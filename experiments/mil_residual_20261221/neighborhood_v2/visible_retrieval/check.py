"""Check the exported VIPER records and recompute the paired claim from the witnesses."""

import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
from typing import Any

FRACTION = "2f3f1ddfaec9ced7a41740a6aae603791cd9225b3d97d2f0fef1c5fdc6df049d"
CHANGE = "949f982fc1ab2837916c7e73da1325f6f3976796f1a6c2cd040d3b87416181f4"
SLACK = "cc7afe6731e51f2f739e35f13d19e6ad0c5e183d05be5933c6e9aa8c2a242847"


def require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(label)


def expected(data: dict[str, Any], full: bool) -> dict[str, F]:
    u, c = data["queries"]["U"], data["queries"]["C"]
    require(len(u) == len(c) == 82 and data["scale"] == 10**12, "TUNE shape")
    v = data["counts"]
    results = {
        "U": F(sum(u), 82 * 10**12),
        "C": F(sum(c), 82 * 10**12),
        "C_minus_U": F(sum(c) - sum(u), 82 * 10**12),
        "wins": F(sum(b > a for a, b in zip(u, c, strict=True)), 82),
        "epoch5_blocks": F(v["epoch5_blocks"], 182),
        "epoch5_partial": F(v["epoch5_partial"], 14),
        "epoch5_veto": F(v["epoch5_veto"], 14),
        "minimum_normalized_slack": 1 - 4 * F(v["max_ratio"]),
        "attenuated": F(v["attenuated"], 2340),
    }
    if full:
        results["optimizer_counters"] = F(v["clocks"], 406)
        for key, n in (("floors", 180), ("epoch5_floors", 14)):
            results[key + "_lower"] = F(v[key], n * 10**9)
            results[key + "_upper"] = F(v[key] + n, n * 10**9)
    results.update({k: F(a, b) for k, (a, b) in v["donor"].items()})
    return results


def check(folder: Path) -> None:
    full = folder.name == "full"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    data = json.loads((folder / "report.json").read_bytes())
    require(receipt["archive"] == data["archive"], "archive")
    for k, digest in receipt["exports"].items():
        require(hashlib.sha256((folder / k).read_bytes()).hexdigest() == digest, k)
    if full:
        require(
            receipt["exports"]["Coefficients.lean"] == data["coefficients"], "proof"
        )
        for name, h in data["checkers"].items():
            require(
                hashlib.sha256((folder.parent / name).read_bytes()).hexdigest() == h,
                name,
            )
    wanted = expected(data, full)
    refs = data["metrics"]
    require(refs.keys() == wanted.keys(), "metric set")
    index = {m["digest"]: name for name, m in refs.items()}
    rows = (folder / "measurements.jsonl").read_text().splitlines()
    require(len(rows) == len(index) == len(wanted), "record count")
    for row in rows:
        item = json.loads(row)
        p = item["producer"]
        e = json.loads(p["evidence"])
        obs = e["observation"]
        name = index.pop(e["ref"]["digest"])
        spec = {"C_minus_U": CHANGE, "minimum_normalized_slack": SLACK}.get(
            name, FRACTION
        )
        parents: list[list[str]] = (
            [
                ["treated", refs["C"]["digest"], "value"],
                ["control", refs["U"]["digest"], "value"],
            ]
            if name == "C_minus_U"
            else []
        )
        require(
            p["run_id"] == receipt["run"]
            and p["attempt_id"] == 1
            and p["stage_id"] == "paired_visible"
            and obs["status"] == "certified"
            and obs["route"] == "specification"
            and obs["specification_sha256"] == spec
            and obs["dependencies"] == parents
            and obs["exact"] == [["value", str(wanted[name])]]
            and obs["words"] == item["fields"]
            and refs[name]["exact"] == str(wanted[name]),
            name,
        )
    print(
        receipt["run"],
        len(rows),
        "certified measurements",
        "C minus U",
        float(wanted["C_minus_U"]),
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for phase in ("full",):
        check(root / phase)
