# Prepared-input replay on the NVIDIA L4

The December 20, 2026 replay checks whether the original RICO implementations still produce the October checkpoints and prediction files. A matching replay establishes a baseline for later ablations.

## Scope

We used RICO commit [671a72b8](https://github.com/pvd232/rico-rebuild/commit/671a72b8a082c382bf8f8311bd277b89aef8c167), VIPER [a6bc9452](https://github.com/pvd232/viper/commit/a6bc9452a04796fa17397896903bdc13e8afd8bb), Python 3.13.15, PyTorch 2.14.0+cu130 and one NVIDIA L4. We checked all 16 prepared input files against their [Hopfield](../hopfield_certification_20261007/bundle.json) and [MIL](../mil_string112_certification_20261006/bundle.json) SHA-256 records. We reused the original OT matches, control programs, response representations and priors.

- Hopfield started from fresh encoder weights for seeds 123457, 123458 and 123459. The prepared inputs include donor keys, the teacher and loss calibration.
- MIL used the [STRING112 configuration](../string_interactions_20261006/sources.json) for seed 123464 and trained both the cell teacher and predictor.
- Both models used 1,703 FIT, 82 TUNE and 272 HOLD perturbations on the ordered 5,000-gene response panel. With the training settings fixed, TUNE selected the Hopfield checkpoint and retrieval policy for each seed and the MIL training pass. We then scored the selected models on HOLD.

## Replay checks

We ran the native VIPER candidates with `--candidate-only`. The comparison is against the independently confirmed October [Hopfield](../../models/asymmetric_hopfield.json) and [MIL](../../models/direct_mil.json) records. We skipped a second independent VIPER confirmation in December.

| Model | Seed | TUNE Pearson Δ | HOLD Pearson Δ |
|---|---:|---:|---:|
| Hopfield | 123457 | 0.6510025397 | 0.6029312756 |
| Hopfield | 123458 | 0.6483377789 | 0.6037712136 |
| Hopfield | 123459 | 0.6527180537 | 0.6077985935 |
| MIL · STRING112 | 123464 | 0.6628920543 | 0.6245667841 |

All four selected checkpoints and all eight TUNE and HOLD prediction files matched the SHA-256 digests in the October records. We also compared the decoded predictions, targets, perturbation IDs and gene order. We rescored each file on CPU with RICO’s double-precision Pearson Δ implementation using one PyTorch thread. The three-seed Hopfield mean on HOLD was 0.6048336942. MIL used one seed. The original model pointers remain unchanged.

MIL selected pass six and stopped after pass seven. All 98 recorded training objective values matched the October [fresh MIL run](../fresh_training_20261007/README.md) in sequence.

## Restore

[The archive index](archives.json) records each private object generation, checksum and parent snapshot. Each replay archive contains the new VIPER snapshots, run records, model weights, predictions and runtime records. It also preserves failed setup attempts so the successful run IDs in [results.json](results.json) identify the comparisons unambiguously.

For each model, check out the pinned RICO commit in its own original workspace. Verify both SHA-256 digests, extract the October parent first and overlay the replay archive there. Preserve the original workspace paths and store identities. This VIPER version checks the workspace path and store identity when it resolves the prepared inputs. The archive includes the replay shell commands and the package list. The shell script records the original execution layout and expects the VM’s staging directories. For a fresh workspace, use the CLI invocations below with fresh experiment IDs.

### Repeating the comparison

In each restored checkout, activate the pinned environment. Install the RICO package and make the checked-out source visible to VIPER so it can identify each metric's implementation. Keep both October input producer commits in Git history, `5f518182` for Hopfield and `b1ab81b0` for MIL. VIPER also checks every tracked Python file, including archived scripts.

```bash
export PYTHONPATH="$PWD/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

In the Hopfield checkout, use the prepared encoder inputs and a new name for each seed.

```bash
for seed in 123457 123458 123459; do
  python -m rico.commands.publish_hopfield_benchmark \
    --prepared --candidate-only --seed "$seed" \
    --experiment-id "repeat_hopfield_$seed" \
    --model-inputs experiments/hopfield_certification_20261007_inputs/runs/frozen/01M4BH34VA83GDRGGCXCM98N7J/model_inputs.json
done
```

In the MIL checkout, read the selected recipe from the same source record used by the paper run.

```bash
config=$(mktemp)
python -c 'import json; print(json.dumps(json.load(open("experiments/string_interactions_20261006/sources.json"))["mil_config"]))' > "$config"
python -m rico.commands.publish_mil_benchmark \
  --candidate-only --config "$config" --experiment-id repeat_mil_123464 \
  --model-inputs experiments/fresh_training_20261007_inputs/runs/frozen/01M4B9WNT6DBD27TB4SSRZJ3V2/model_inputs.json
```
