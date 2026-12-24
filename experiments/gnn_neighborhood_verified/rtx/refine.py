"""Screen projection rates around the Phase 1 boundary on paired G draws."""

from itertools import product

from .recipe import DEFAULT, REFINE_DEPTHS, REFINE_RATES


def recipes() -> dict[str, dict[str, float]]:
    """Cross each initialization depth with the same rates in millionths."""
    return {
        f"x{depth}-r{rate}": DEFAULT
        | {"init_steps": depth, "projection_lr": rate / 1e6}
        for rate, depth in product(REFINE_RATES, REFINE_DEPTHS)
    }
