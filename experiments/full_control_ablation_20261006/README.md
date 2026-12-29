# All original controls in OT

This comparison adds the 115 control cells excluded by QC to OT donors and the
global control reference: 10,691 controls in total. All original FIT and TUNE
treated cells remain included. The control-program bank stays fixed. Saved
control-state projections for treated cells, their control-predictor cluster
targets, and MIL's biological priors are reused.

The response basis, main and separate control Family64 fits, control predictor,
response dictionary, MIL cell pool and final networks are refitted. The added
expression correction remains zero. The split remains 1,703 FIT / 82 TUNE /
272 HOLD. This quick pass uses MIL seed 123464 and Hopfield seeds
123457–123459. Checkpoints are selected on TUNE.

The run calls the existing numerical functions directly through
[the comparison driver](https://github.com/pvd232/rico-rebuild/blob/9c6005a6ad5e0b29338f0511b8af085a5677dc14/tools/run_full_control_ablation.py). It runs no
Viper execution, independent confirmation or checkpoint replay. The adopted
[baseline](../treated_qc_ablation_20261006/README.md) and model pointers remain
unchanged.

The original Atlas is read in contiguous blocks once. Each completed OT group
and each selected checkpoint is saved before later fitting or scoring. Source
inputs come from the existing stopped-disk records; this run downloads no new
data. Unchanged gene embeddings and biological evidence use existing files.

Both models and their saved baseline predictions are scored against the same
full-control reference. Scores against the original benchmark reference are
also reported to keep comparison with the adopted baseline interpretable.

Numerical outputs reside on `rico-source-l4-uswest4c`, in `us-west4-c`, under
`/home/machina/rico-treated-qc-20261006/experiments/full_control_ablation_20261006/`.
The run used one NVIDIA L4 on `g2-standard-8`; the initial `g2-standard-12`
starts in west4-c and east4-a failed. The VM is stopped after collection;
its disks retain the prepared inputs and numerical outputs.

## Results

HOLD Pearson delta against the **unchanged original benchmark target**:

| Model | Seed | Adopted baseline | All controls | Change |
|---|---:|---:|---:|---:|
| MIL | 123464 | 0.624489 | 0.620959 | −0.003530 |
| Hopfield | 123457 | 0.602931 | 0.604658 | +0.001726 |
| Hopfield | 123458 | 0.603771 | 0.605761 | +0.001990 |
| Hopfield | 123459 | 0.607799 | 0.603253 | −0.004545 |
| Hopfield mean | 3 seeds | 0.604834 | 0.604557 | −0.000277 |

Adding all controls reduced MIL HOLD and produced mixed Hopfield results,
with a nearly unchanged three-seed mean. The adopted baseline remains in place.

The full-control global reference changes the response target. Scoring both
sets of saved predictions against that same new target gives:

| Model | Adopted predictions | All-control predictions | Change |
|---|---:|---:|---:|
| MIL | 0.618528 | 0.615436 | −0.003093 |
| Hopfield, 3-seed mean | 0.598325 | 0.598650 | +0.000325 |

The two tables use different targets; values across tables are not direct
comparisons. Full scores are in [comparison.json](comparison.json).

OT matching took 68.5 seconds after expression normalization and projection.
MIL training and scoring took 219.3 seconds, selecting pass 5 and stopping
after pass 8. Hopfield training and scoring took 4.3, 11.3 and 8.6 seconds;
the latter two ran alongside MIL. These timings exclude upstream fitting and
data preparation.

Saved checkpoints and TUNE/HOLD predictions are retained locally under
`artifacts/mil/` and `artifacts/hopfield/` and on the stopped VM. Prepared
datasets remain on its preserved disk. Selection records are in
[records/](records/), with the executed driver retained as text. No model
forward passes were repeated for result collection.

## Source checks

[Full source reports and file lists](../../archive/quality/full-control-ablation-20261006/summary.json)
cover 272 active and 48 archived Python files. Active Ruff and Pyrefly exited
0 with no findings. Archived Ruff exited 1 with 629 existing findings;
archived Pyrefly exited 1 with 528 existing findings. The driver passed
Pyright and Ruff formatting. No tests, Viper verification or checkpoint
replay were run.
