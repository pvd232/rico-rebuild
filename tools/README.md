# Repository tools

Run tools as modules from the repository root with the project environment:

```bash
source .venv/bin/activate
python -m tools.fetch_process_activity_sources --help
python -m tools.compile_process_interventions --help
```

Input builders resolve source identities and compile regulatory, process, and
mechanism priors. They accept source files through their declared command-line
arguments. Fetchers acquire those source files and record their identities.
Publication and verification tools connect existing artifacts to Viper and
check recorded hashes and predictions.

Install the `inputs` extra for the RDF parser used by the GO-CAM compiler.
Training and evaluation belong to the component plans in `rico.plans` and the
publication commands in `rico.commands`. The retained tools contain no alternate
model implementations or independent prototype training pipelines.

[Validation reports](../archive/quality/active-quality-20261004/README.md)
include every active tool alongside source and tests. Historical source
snapshots are checked separately.

The retired bundle converter lives in
[the historical source archive](../archive/source/historical_model_inputs_20261006/tools/migrations/).
Current model commands use original-source reconstruction artifacts.
