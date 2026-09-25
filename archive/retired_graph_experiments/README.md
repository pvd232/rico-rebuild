# Retired graph exploration

The user ended the wholesale graph/AlphaGenome sweep and requested a clean
asymmetric Hopfield freeze aligned with the step-1500 MIL stack.

These five one-off experiment scripts have no imports from retained source or
tests. They and their six launch workflows were removed from the active paths,
not deleted. Replay historical experiments at parent commit
8aaae7f (paper/direct-mil-unified-retrieval); their old module paths belong to
that version. Shared MIL, prior-building and Hopfield modules are unchanged.

The active frozen entry point is `rico.commands.freeze_asymmetric_clean`.
No artifacts, trained checkpoints, source datasets or uncommitted work were removed.
