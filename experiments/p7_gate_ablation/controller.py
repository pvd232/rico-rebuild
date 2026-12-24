"""Isolate the repaired supervisor's packet paths and impose the authorized deadline."""

import sys
import time
from functools import partial

from experiments.p7_benchmark import controller
from experiments.p7_gate_ablation.score import ARMS, ROOT, publish


def main() -> None:
    """Own only the supplied arm's exact VM and enforce the 45-minute limit."""
    arm = sys.argv.pop(1)
    if arm not in ARMS:
        raise ValueError(arm)
    vm, deadline = sys.argv[1], int(sys.argv[4])
    controller.DATA = ROOT / "inputs/recovered/p7_gate_ablation" / arm
    controller.publish = partial(publish, arm, controller.DATA)
    try:
        controller.main()
    except Exception:
        if time.time() >= deadline - 90:
            controller.release(vm)
        raise


if __name__ == "__main__":
    main()
