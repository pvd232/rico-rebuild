"""Verify generated stages expose their VIPER definitions."""

from rico.stages.build import build
from rico.stages.embed import embed
from rico.stages.eval import eval
from rico.stages.diagnostic import diagnostic
from rico.stages.train import train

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
