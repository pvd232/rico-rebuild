# mantra_rebuild

This workspace contains one decorated callable for each VIPER stage kind.

Run the focused workspace tests:

    python -m pytest -q

After replacing the stage templates, commit the workspace and build a plan with
`viper.authoring.plan()`. Pass that plan directly to `viper.execution.run()`.

Benchmark specifications belong under `benchmarks/`.
