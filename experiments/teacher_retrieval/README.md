# Does the cell teacher improve associative retrieval?

**Draft protocol.** No fits or scores have been produced for this experiment.
The primary comparison is paired by seed. Does the reference improve HOLD
Pearson-Δ over a student that predicts coefficients directly?

The reference uses the native implementation of the paper's six sigmoid-gated
process fields and learned gene identity. We use the verified, graph-extended
grouped bank from the [P7 input audit](../p7_process_ablation/README.md).
Run the reference alongside all controls. An archived paper score cannot serve
as its paired baseline.

## Six variants in one VIPER experiment

| VIPER variant | Change from reference | What the comparison tests |
| --- | --- | --- |
| `reference` | Train the teacher for 25 epochs and update it once after each student pass | Full prediction pipeline |
| `no_direct` | Omit teacher coefficient error, decoded gene error and direct gene correlation | Does direct reconstruction help the key encoder? |
| `no_retrieval` | Omit teacher leave-one-out coefficient error and retrieval correlation | Does training keys to predict other responses help downstream retrieval? |
| `frozen` | Keep the epoch-25 teacher keys for every student pass | Is the cost of further teacher updates justified? |
| `anchors` | Use the unit FIT response anchors as keys, with no cell teacher | How much do learned keys add over fixed response coordinates? |
| `direct_student` | Map the masked query to coefficients through a trainable affine layer | How much does the explicit donor prediction path add? |

Both loss ablations keep the same decaying cosine target, measured FIT
responses as values, and retrieval by the student. The teacher reconstruction
MSE in `no_direct` measures an untrained output head. It cannot select a model.
The `anchors` student still aligns queries to the supplied keys.

The direct student skips the cell teacher, key alignment, donor metric penalty,
donor softmax, value mixture and off-basis residual correction. The head maps
the query width to the fitted basis rank. Both prediction losses use its
output. Decoder calibration and checkpoint evaluation use the same path.
This comparison includes residual recovery and changes the trainable parameter
count. The graph still supplies masked FIT context to every variant, including
the direct student. A reference advantage alone cannot establish which of
these mechanisms explains it.

## Matched design and analysis

- One VIPER experiment, `teacher_retrieval`, with three replicates per variant.
  Each stage takes the VIPER torch seed before local initialization. Use
  123464, 123465 and 123466 for all variants.
- Use the same 1,703 FIT perturbations, 82 TUNE perturbations, 272 HOLD
  perturbations, response basis, graph masking, learned identity auxiliaries,
  rank-32 process fields, gene decoder and student update schedule.
- Select the first maximum TUNE Pearson-Δ, with a minimum of eight passes,
  plateau patience of five and a maximum of 32. Evaluate only the selected
  model on HOLD. Use the native residual convention, unadjusted on TUNE
  and reliability-adjusted on HOLD, wherever retrieval applies.
- Report TUNE and HOLD side by side for each seed, with run ID, selected
  pass, and benchmark receipt. Report each paired difference as reference
  minus control, its three individual values and their mean. Retain every
  seed. Treat the five contrasts as exploratory.
- Compare the common core initialization and per-pass mask stream digests
  across paired variants. Use VIPER stage durations, teacher update counts,
  student passes and peak predictor GPU memory to interpret costs. Separate
  reused stages and independent confirmation attempts from fresh fit time.

## Running the protocol

Use a committed checkout with the locked VIPER revision and access to the
authenticated upstream runs. The training pointer map must contain exactly
`response_data`, `dependency`, `cell_pool`, `manifest`, `tune_truth`,
`annotations` and `string_availability`. The existing grouped intent checks
the shared inputs. The [experiment declaration](../../src/rico/experiments/teacher_retrieval.py)
sets the architecture, interventions and replicate seeds.

The benchmark map supplies `benchmark_split` and `benchmark_truth` as VIPER
pointers. The launcher checks their roles and pinned digests against the
existing P7 scorer before execution. Only the declared evaluation stage
receives them. Run this integrated benchmark on an authorized workspace
with access to both sets of pointers. Keep the private maps outside Git.

Preview the selected plans in the project environment with the following command.

```sh
python -m rico.experiments.teacher_retrieval \
    --model-inputs "$TRAIN_POINTERS" \
    --benchmark-inputs "$BENCHMARK_POINTERS"
```

Add `--execute` to run every pair sequentially. For a single pair, also pass
`--variant reference --seed 123465`. Filtering preserves the experiment
definition. Each of the 18 candidate plans requests one NVIDIA L4 and
requires a separate VIPER benchmark confirmation, which can repeat training.
The launcher provisions no infrastructure.

A failed run, mismatched seed or selection record, or failed independent
benchmark stops reporting. A successful pair prints both scores together.
The VIPER run and benchmark records retain the underlying evidence.
