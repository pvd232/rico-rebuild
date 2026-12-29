# Declaring an experiment

Start with [the process ablation](p7_process_ablation/design.py). Its
`declare(inputs)` returns one VIPER `ExperimentDraft` for the full comparison.
Each factor level identifies an intervention. Replicates identify the shared
seeds. Selecting one variant on a worker leaves the entire comparison in
that worker's plan.

## Where changes belong

| Responsibility | Location |
| --- | --- |
| Scientific question expressed as factors, variants, seeds, input roles, source identities and model settings | `rico.experiments.<study>.design` |
| Reusable stages, their connections, registered measurements, objective and selected estimator | [`rico.plans`](../plans/p7.py) |
| Reading artifact references, checking the reviewed input contract and handing selected pointers to a scorer | [Command adapter](../commands/p7_process.py) |
| Parsing arguments, inspecting the design and choosing a worker | [Shared experiment command](../commands/experiment.py) |
| Expanding variants and replicates, running and checking VIPER receipts | [Shared runner](../commands/compute.py) |

Keep module import and declaration independent of the checkout, private
data, storage, hardware and execution. Supply already bound VIPER inputs to
`declare`. Build the comparison with VIPER's `factor`, `variant`, `replicate`
and `experiment`. Reuse plan functions for stage graphs. A study's design
must be inspectable without opening an artifact or running a stage.

For a new study, register its design and input adapter in `EXPERIMENTS`.
Reuse an existing adapter for the same artifact contract. Keep the command
parser, sweep, device policy, execution and verification in the shared code.
Test the complete declaration, its selection rule, disallowed input roles
and expansion of a single variant.

## Inspect the process ablation

Run these commands from the repository root in the project environment.
Inspection uses symbolic bindings. It prints the stage connections, roles,
configurations, measurements, objectives, estimators and replicate matrix.
It never submits those bindings for execution.

```sh
python -m rico.commands.experiment p7_process_ablation inspect
```

For preflight and execution, `MODEL_INPUTS` points to a JSON map of the
seven FIT/TUNE and prior artifact pointers. The adapter checks all three
[reviewed intents](../../../experiments/p7_process_ablation/intent),
the pointer roles, manifest, graph, bank and prior identities before
expansion. Preflight stops after printing the authenticated declaration.

```sh
python -m rico.commands.experiment p7_process_ablation preflight --model-inputs "$MODEL_INPUTS"
python -m rico.commands.experiment p7_process_ablation run --model-inputs "$MODEL_INPUTS" --variant causal --replicate seed_123465
```

Omitting both filters runs all three variants in declaration order on
the selected worker. Use `--gpu-model` to describe the worker's GPU.
The command does not provision a machine. VIPER expands each selected
pair, freezes its run at execution, and verifies the saved run reference.
The runner also requires a verified confirmation when given a benchmark.

For P7, TUNE selects the checkpoint. The worker replays that checkpoint
and exports `selected.json` only after verification. HOLD outcomes remain
on the [separate CPU scorer](score_p7_process.py). The worker's unscored
predictions do not establish a HOLD result.

## Migration

New P7 process runs share `p7_process_ablation` as the experiment ID.
Historical per-arm records retain their original IDs. The original
`python -m rico.experiments.p7_process_ablation` invocation still accepts
one arm, its explicit `--intent` and `--model-inputs`. Other studies can
migrate individually while keeping their own populations and identifiers.
