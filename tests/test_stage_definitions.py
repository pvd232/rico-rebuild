"""Verify generated stages expose their VIPER definitions."""

from mantra_rebuild.stages.build import build
from mantra_rebuild.stages.embed import embed
from mantra_rebuild.stages.eval import eval
from mantra_rebuild.stages.diagnostic import diagnostic
from mantra_rebuild.stages.train import train

from viper.stages import stage_definition


def test_stage_kinds() -> None:
    """Match each callable with the stage kind fixed by its decorator."""
    stages = (build, embed, train, eval, diagnostic)

    assert tuple(stage_definition(stage).kind for stage in stages) == (
        "build",
        "embed",
        "train",
        "eval",
        "diagnostic",
    )
