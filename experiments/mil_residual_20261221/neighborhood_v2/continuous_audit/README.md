# Checking the continuous C pilot

The [training amendment](../CONTINUOUS.md) fixes the comparison and the [gradient analysis](../optimal_mass/README.md) specifies the feasible set. Both the U control and C use seed 123464. U comes from its archived generation. C restarted at initialization. The early diagnostic has no role in checkpoint selection.

## What was verified

| Claim | Evidence and boundary |
| --- | --- |
| The reference and input correction were restored | The worker checks archive generations, SHA-256 digests, reference parity, predictive masking probes and a zeroed-feature correction. These are runtime checks. |
| The two runs were paired | The [trace checker](lean/Trace.lean) reads both JSONL logs, checks all scheduled batch sizes, mask and RNG digests, learning rates and zero hidden retrieval. The [adapter](confirm/validation.py) also checks the training and initialization receipts, teacher histories, epoch streams, clipping and collapse alarms. |
| The budget reached the shared encoder | [Training code](../placement/continuous.py) checks the emitted pre-clip gradient tensor by tensor against the original base gradient plus the rounded contribution. It records separate double-precision moments. The adapter independently checks those reductions against the logged block summaries with the stated tolerance. |
| The coefficients are maximal | [Route.lean](lean/Route.lean) decodes nonnegative binary32 magnitudes as integer multiples of 2⁻¹⁴⁹. For each block, the selected coefficient satisfies the offer, norm and descent constraints. The next representable coefficient fails at least one. The numeric predicate is checked again by kernel reduction in a closed theorem for every step. Negative controls move each of five test coefficients one representable value up and down. |
| The norm bounds include the true value on the recorded summaries | For each offered batch, Lean compares squared integers to bracket the concatenated auxiliary norm divided by the concatenated reference norm. VIPER computes the mean of the lower and upper endpoints. The interval width is 10⁻⁹ in ratio units. This diagnostic uses pre-clip coefficients and block norms. |
| The selected state is the final state | The [worker checker](confirm/checkpoint.py) compares all 196 selected state entries with the final training snapshot, checks moment finiteness, ownership group sizes, learning rates and exact TUNE prediction replay. [Optimizer.lean](lean/Optimizer.lean) checks the two sets of observed counters. The expected step counts are 224 for the student, 16 for gain and 574 for the teacher. |
| The TUNE endpoint and paired difference are correctly calculated | The [Pearson checker](lean/Pearson.lean) reads the binary32 prediction and target vectors. It requires positive centered variances, verifies the sign and brackets each correlation magnitude by adjacent multiples of 10⁻¹² using integer arithmetic. The [VIPER metrics](confirm/metrics.py) use [Lean specifications](lean/Neighborhood.lean) for rational means, rates, normalized slack and C minus U. The difference cites its two measured parents. A float64 calculation checks every row independently. |

The reference floor is relative to the response component before clipping. The base includes additional losses. The checks do not prove that the optimizer direction preserves the same floor. The trusted boundary includes source selection, Python and PyTorch execution, GPU arithmetic, tensor logging, checkpoint extraction, row alignment and translation to numeric witnesses. The Lean kernel checks the stated theorems. Executable Lean programs perform the trace, counter and vector checks on supplied data. The primary mean is exact for the 82 truncated witnesses. Its distance from the real Pearson mean is below 10⁻¹², and the paired difference error is below 2 × 10⁻¹².

## Verify the exports

Run `python3 check.py` from this directory. It requires both result directories. It verifies export hashes, the reported metrics against per-query witnesses and counts, source identifiers and the certified parent links. GitHub contains no TUNE target arrays or HOLD labels. The published source archives include the inputs needed for the respective audits. A trusted receipt is required to authenticate the exports.

## Replay either VIPER audit

From the repository root, use the pinned project environment with Lean 4.37.0, Git and read access to the experiment workspace. The archive contains the exact verifier used at that endpoint. The prefix run verifies 70 steps and the epoch-five decision. The full run requires all 224 paired steps and the selected checkpoint receipts. Use `phase=prefix` for the earlier diagnostic.

```bash
set -eu
root=$(git rev-parse --show-toplevel)
d="$root/experiments/mil_residual_20261221/neighborhood_v2/continuous_audit"
phase=full
p=$(mktemp -d)
read -r sha generation < <(python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); print(j["archive"],j["generations"]["evidence.tar"])' "$d/$phase/receipt.json")
gcloud storage cp "gs://bami-viper-495543090294/viper/pvd232/bami_milfactor_1221_1633/blobs/$sha#$generation" "$p/input.tar"
cd "$p"
echo "$sha  input.tar" | shasum -a 256 -c -
tar xf input.tar
cp "$root"/{pyproject.toml,uv.lock,.python-version,viper.toml} .
ln -s "$root/.venv" .venv
printf '%s\n' '.venv' '.lake/' '.viper/' 'experiments/' 'inputs/' '__pycache__/' 'input.tar' > .gitignore
git init -q
git remote add origin https://github.com/pvd232/rico-rebuild.git
git add .
git commit -qm 'Replay the paired C audit'
(cd lean && lake build Neighborhood)
bash do.sh
```

The run ID and occurrence digests may change. Compare the input archive, exact rational values and measured parents. Replaying the audit uses the original observed traces and predictions. Repeating training requires the separate worker inputs and CUDA environment.

The TUNE witness procedure, trace checks and rational definitions build on the independent [GNN verification project](https://github.com/pvd232/rico-rebuild/tree/ea62d500b049a47f85eefa478a9ad59232010da6/experiments/gnn_neighborhood_verified). That study's results do not enter this comparison.
