> Historical execution evidence. The stage and metric implementation described here is superseded by [the shared-program integration](../viper_shared_program/PROTOCOL.md). The receipts below remain unchanged evidence for the earlier source revision.

# VIPER frozen 128/32: verified from prepared external inputs

VIPER returned **verified** after fresh candidate training and an independent same-seed confirmation. Both reproduced the canonical HOLD score exactly.

| Check | Candidate | Independent confirmation |
| --- | ---: | ---: |
| Seed | 123460 | 123460 |
| TUNE-selected pass | 8 | 8 |
| TUNE Pearson delta | 0.6620431627595067 | 0.6620431627595067 |
| HOLD Pearson delta | 0.6219074188586312 | 0.6219074188586312 |
| Accepted model | Byte-identical | Byte-identical |
| HOLD prediction artifact | Byte-identical | Byte-identical |

The historical canonical HOLD score was also 0.6219074188586312. Historical TUNE differs by approximately 4.19e-9 under the deterministic VIPER execution. The separate historical five-seed HOLD mean remains **0.6208171248624657**, sample SD **0.0013537061694912339**; this pass is a same-seed reproduction, not another five-seed study.

## What was reproduced

The fixed FIT-derived 128-dimensional response basis and learned rank-32 activity composition use the existing predictor objective and decoder. Each attempt initializes a fresh teacher and predictor, trains the teacher for 25 initial epochs, and runs eight alternating predictor/teacher passes. The best TUNE checkpoint is selected without accessing HOLD outcomes during training.

Prepared FIT representations, biological priors, main/control Family64 dependencies, control predictions, normalized cell pool, split axes, and basis are declared external inputs. The prepared package contains no trained teacher or predictor. HOLD truth is published separately and consumed only by evaluation. The evaluator reconstructs HOLD predictions from the accepted model, and VIPER independently recomputes the metric from the prediction/target artifact.

This verifies training reproducibility from prepared inputs. Rebuilding that preparation from primary raw sources remains outside this first-pass contract. HOLD is a previously used development set. The benchmark has no accuracy threshold; its `verified` status records exact reproducibility.

## Evidence

- Pinned implementation: `03060c6ca0ea0671337799a26cd9b2a6786faba9`.
- VIPER revision: `f1559e581514c414aa0d73e6efc992996e04f47f`.
- Run: `01M3YH6M8N9H9KE5D92Q1ZF759`, candidate attempt 1 and independent confirmation attempt 2.
- Final benchmark receipt: [benchmark_result.yaml](../../../../../archive/reports/direct_mil_gap/regulatory_priors/viper_frozen128_external/benchmark_result.yaml).
- Candidate success receipt: [candidate_resolved.yaml](../../../../../archive/reports/direct_mil_gap/regulatory_priors/viper_frozen128_external/candidate_resolved.yaml).
- Input hashes and preparation provenance: [manifest.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/viper_frozen128_external/manifest.json).
- Canonical checkpoint inference parity: [parity.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/viper_frozen128_external/parity.json), maximum absolute prediction difference **0.0**, checked without HOLD truth.
- Candidate and confirmation training histories and resolved stage receipts are included beside this report. Large inputs and artifacts are preserved in the hash-addressed GCS snapshots referenced by those receipts.

Accepted model file SHA-256: `388078db7c453d825bf2adbd6b1b5ebaa36635ce5e261e4b376136bd84f2bff3`.

Prediction file SHA-256: `59df5bb90f30fb4a4ac622c77309e34356d58c9684cdcd98e2f3c01dec568543`.

VIPER's canonical artifact digests also match exactly; these are separately recorded in the benchmark receipt.

## Validation and integration corrections

Two adapter tests passed on the L4 environment: byte-stable model export/restoration and rejection of tampered prepared inputs. Resume-state serialization, loading, and semantic validation passed against the actual frozen run specification. Both final attempts passed declared-file-access enforcement and full run verification, followed by exact model, prediction, and metric confirmation.

Earlier attempts exposed adapter errors: an isolated-loader import, output data-role propagation from TUNE, a generic resume loader incompatible with VIPER's structured state, and omitted legacy NumPy RNG capture. These were corrected without changing the numerical recipe or weakening verification. The failed receipts are retained in [integration_attempt_receipts.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/viper_frozen128_external/integration_attempt_receipts.json); those attempts are not counted as successful benchmarks.

The structured resume artifact retains optimizers, predictor/teacher states, RNG state, and resident sampler progress. A separate full training snapshot includes dependency state. Interrupted mid-training restoration was not tested in this pass; the demonstrated guarantee is fresh same-seed reproduction.

Each final attempt kept all predictor passes in one resident GPU worker. Artifact publication and verification additionally materialized and transferred the approximately 3 GB runtime input. Duplicate input copies from finished failed attempts were removed after preserving their published snapshots and receipts.

## Run again

With the hash-matching prepared files and benchmark truth in `inputs/frozen128_external`, use the pinned source and captured Python/CUDA environment:

```bash
PYTHONPATH=src:tools CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m rico.commands.publish_frozen128_benchmark \
  --root . --input-dir inputs/frozen128_external \
  --experiment-id rico_frozen128_external_repeat
```

The command runs fresh training and evaluation, then VIPER's independent confirmation. It does not rebuild the external preparation. The source exporter is `tools/prepare_frozen128_viper_inputs.py`.

Predictor-pass totals: candidate **177.63 seconds**, confirmation **177.45 seconds**.

GPU shutdown: `mantra-rico-l4` is **TERMINATED**, confirmed at shutdown timestamp `2026-10-02T08:07:52.668-07:00`; see [power_state.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/viper_frozen128_external/power_state.json).
