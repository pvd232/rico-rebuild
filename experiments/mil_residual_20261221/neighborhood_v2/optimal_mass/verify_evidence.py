"""Cross-check the exported VIPER evidence against the certified batch sums."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

SPEC = "9e402b44e0a2166c91f6ccd7b8e9a96bd413aab36efd89505f5a36fd09ef9d53"


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def rates(values: list[int], n: int) -> dict[str, Fraction]:
    expected = {}
    for name, units in zip(
        ("global", "local", "binary", "continuous"), values[:4], strict=True
    ):
        expected[name + "_lower"] = Fraction(units, n * 10**9)
        expected[name + "_upper"] = Fraction(units + n, n * 10**9)
    global_count, local_count, reduced, full = values[4:]
    expected["global_veto_rate"] = Fraction(global_count, n)
    expected["local_veto_rate"] = Fraction(local_count, n * 12)
    expected["attenuated_block_rate"] = Fraction(reduced, n * 12)
    expected["full_offer_batch_rate"] = Fraction(full, n)
    return expected


def check(root: Path) -> None:
    receipt = json.loads((root / "receipt.json").read_bytes())
    report = json.loads((root / "report.json").read_bytes())
    require(report["archive"] == receipt["archive"], "archive")
    for name, digest in receipt["exports"].items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)
    records = (root / "measurements.jsonl").read_text().splitlines()
    require(len(records) == 24, "measurement count")
    i = 0
    for window, n in (("epoch5", 14), ("all26", 26)):
        metrics = report["metrics"][window]
        expected = rates(report["totals"][window], n)
        require(metrics.keys() == expected.keys(), window)
        for name, value in expected.items():
            record: dict[str, Any] = json.loads(records[i])
            producer = record["producer"]
            evidence = json.loads(producer["evidence"])
            obs = evidence["observation"]
            require(
                producer["run_id"] == receipt["run"]
                and producer["attempt_id"] == 1
                and producer["stage_id"] == "gradient_mass"
                and evidence["position"] == i
                and evidence["metric_id"] == "bounded_rate"
                and obs["route"] == "specification"
                and obs["status"] == "certified"
                and obs["definition"] == "Mass.ratio"
                and obs["specification_sha256"] == SPEC
                and obs["exact"] == [["value", str(value)]]
                and obs["words"] == record["fields"]
                and metrics[name]["exact"] == str(value)
                and metrics[name]["digest"] == evidence["ref"]["digest"],
                window + "/" + name,
            )
            i += 1
    print(receipt["run"], i, "certified measurements match the report")


if __name__ == "__main__":
    check(Path(__file__).resolve().parent)
