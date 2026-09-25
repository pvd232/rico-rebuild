> Current approval: see the repository-root FROZEN_MODEL.md. The corrected-key clean run 36140377724 is approved; the defective-prior legacy rollback is not.

> **Not the selected asymmetric model.** See [the frozen winner](../../FROZEN_MODEL.md). This historical evidence is retained unchanged below.

# Response-key restoration after the clean Hopfield freeze

Run `36138438188` was not a faithful preservation of the original Hopfield descriptor: it projected `coefficient_targets_fit` (the MIL response input) instead of Hopfield's historical `control_coefficients_fit`. Sharing upstream Family64/control artifacts did not require changing this model-specific input. This was an unintended change in the freeze implementation.

The historical float32 SVD and normalization from `control_coefficients_fit` reproduce the stored historical FIT descriptor exactly (maximum absolute difference 0). The restored key view is recorded separately from the unchanged `coefficient_targets_fit` donor-KL training target.

Run `36140377724` at commit `50999c55edb994d01fb65155fd57919eb1251ff0` restores only that response-key construction, retaining the same clean MIL-shared files, Family64 normalization, donor values, shift coefficients, architecture, optimization and TUNE search. Parent-parity assertions passed before training. Three seeds were trained; HOLD was scored after TUNE selection and prediction freeze. All six prediction matrices replay exactly in a fresh process.

| Model | Canonical HOLD PD | Three-seed mean HOLD PD |
|---|---:|---:|
| Historical asymmetric reference | 0.570738316 | 0.570699275 |
| Initial clean freeze, wrong response-key view | 0.567522144 | 0.568097846 |
| Clean freeze, original response-key view restored | 0.567982337 | 0.568996706 |

The repair recovers part, not all, of the observed decrease. The remaining difference is not causally assigned to PPI, GRN, normalization, or shift estimation individually. This is a reproducible aligned candidate, not a demonstrated performance-preserving replacement. No HOLD-based seed switch is made; canonical remains 123457.

The historical checkpoints and prior tag remain untouched. The initial freeze is superseded due to its input semantics; its original evidence is retained. No architecture or hyperparameter sweep was added.

Viper snapshot: `2004a5168244e06e9cbac04400185406ca1df1e19ca5379f272ab576a393d005` under `pvd232/rico_rebuild`; 39 cloud files verified. Exact source alignment, per-seed policies/scores, restoration assertions and replay receipts are in `evidence/asymmetric_response_key_restoration/`.
