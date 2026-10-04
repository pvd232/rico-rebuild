> Historical execution evidence. The stage and metric implementation described here is superseded by [the shared-program integration](../viper_shared_program/PROTOCOL.md). The receipts below remain unchanged evidence for the earlier source revision.

# VIPER frozen 128/32: prepared external-input protocol

This first pass declares prepared representations and data as external VIPER inputs. It preserves the fixed FIT-derived 128-dimensional response basis, learned rank-32 activity composition, full existing predictor objective, fresh 25-epoch teacher, and eight alternating predictor/teacher passes. Seed 123460 is fixed; the highest TUNE score selects the accepted checkpoint. The prior five-seed HOLD mean, 0.6208171248624657, remains separate evidence of seed robustness.

`prepare_frozen128_viper_inputs.py` exports the frozen dependency state, biological graph/runtime tensors, and the cell pool in its existing normalized response frame. TUNE outcomes are a separate validation input. HOLD truth is published by a separate benchmark-input run and is supplied only to evaluation. The external package contains no trained teacher or predictor checkpoint; a separate checkpoint export checks prediction parity before fresh training.

Training and evaluation request VIPER declared-file-access enforcement. Historical numerical kernels remain at the frozen repository revision; the adapter replaces the legacy initializer's absolute-path metadata read with explicitly captured metadata. The training loop stays in one GPU process for all passes. The accepted model contains weights and dependency state; timing logs and optimizer/RNG resume evidence are separate artifacts. The evaluator reconstructs predictions from that model and recomputes the current Pearson metric from saved prediction/target arrays.

VIPER confirmation repeats the same frozen plan independently, with stage reuse disabled. Exact model and prediction artifact parity and exact metric parity are required by the benchmark. Deterministic torch algorithms are enabled, with TF32 disabled and CUBLAS_WORKSPACE_CONFIG=:4096:8. Differences from the historical execution are reported explicitly; a failed artifact comparison cannot be reported as verified.

HOLD is a previously used development set. A verified execution establishes reproducibility from the declared prepared inputs. Rebuilding those inputs from primary raw sources is future upstream work.
