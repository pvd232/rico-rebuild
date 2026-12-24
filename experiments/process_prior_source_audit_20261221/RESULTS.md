# Process prior source audit — results

**Status:** verified audit completed. [VIPER run receipt](runs/canonical/01MAE50DX80V3DNBHEQ0XT5QKN/resolved.yaml), [run spec](runs/canonical/01MAE50DX80V3DNBHEQ0XT5QKN/spec.yaml), [successful attempt 1](runs/canonical/01MAE50DX80V3DNBHEQ0XT5QKN/attempts/1/resolved.yaml). All six CPU stages succeeded on December 22 UTC, 05:53:58–06:02:49 (December 22, 00:53–01:02 EST). These results are audit artifact observations, not predictive performance metrics. The run declares no measurement or metric-verification files.

## Verified source recovery and semantics

| Observation | Count |
|---|---:|
| Declared files verified (bytes and SHA-256) | 19/19 |
| Identifier mapping decisions | 1,316,674 |
| — unique resolutions | 303,111 |
| — unmapped | 836,876 |
| — rejected | 176,687 |
| Distinct mapped HGNC identities | 2,052 |
| Assertion occurrences | 308,986 |
| Unique typed claims | 213,370 |
| Contradiction groups | 7 |

Mapping decisions are not distinct genes. Exact cross-source claims were zero under the typed definition; this does not mean sources do not overlap in genes or biological relationships. All 19 declared input payloads were verified against [source expectations](sources.json), not all conceivable historical assets. In particular, DepMap 24Q4 uses its recovered derived coessentiality relation, not a fresh recomputation from the separately pinned raw gene-effect CSV; GO-CAM and K562 eCLIP assertions are historical compiled witnesses linked to verified raw inputs, not fresh raw re-derivations. GENCODE v29 and the historical mechanism graph establish derivation lineage rather than additional independent evidence. Source terms/license review remains pending.

## Coverage relative to the exact current process graph

The pinned current comparison is the graph from rebuild run `01M46RZ2E7HA3R6TXT7CQHFFSM`, artifact `inputs/mil/process_exposures.npz`, SHA-256 `5a070f4c2b57382b920c7c625e240985b710ea93720750dfdccc10c947b3ec5e` (resolved-run receipt SHA-256 `7edd501e4253d8aef106d44564200566e1035b79b983f8609c9c24b8c2fa7f59`). The historical [process probe](../mil_residual_20261221/PROCESS_PROBE.md) quoted 1,404 FIT; this exact graph has 1,405. The historical comparator is not used for increments.

| Frozen split | Current direct any | Current FIT-supported | Current fallback only | Current strict peers | Direct ∪ recovered identifiers | Newly touched identifiers |
|---|---:|---:|---:|---:|---:|---:|
| FIT | 1,405/1,703 | 1,269 | 136 | 1,183 | 1,698/1,703 | +293 |
| TUNE | 77/82 | 73 | 4 | 71 | 82/82 | +5 |
| HOLD | 243/272 | 229 | 14 | 223 | 272/272 | +29 |

Strict peer support requires enough distinct nonzero FIT-linked genes on a directly linked process, excluding the query itself for FIT. The union column only asks whether an identifier occurs in the current direct graph or recovered source evidence. It is **not** a direct process-exposure reconstruction, supported-process gain, causal edge count, or model improvement.

| Source | Direct-uncovered FIT IDs touched | Interpretation |
|---|---:|---|
| GOA | 281 | Ontology/annotation assertions; distinguish categories and evidence codes. |
| DepMap | 262 | Functional association; not directed regulatory mechanism. |
| eCLIP | 237 | 222 through complete genomic-binding assertions; binding is not regulation. |
| EpiFactors | 18 | Regulator class or membership, not inferred target regulation. |
| GO-CAM | 9 | 6 through complete activity assertions; retain activity context. |
| Complex Portal | 0 | Does not rescue new direct-uncovered FIT IDs; can preserve richer complex structure. |

Increments overlap and cannot be added. Complete-assertion increments concern relation coverage, not whether a valid new process edge or predictive signal exists.

## Why each source was dropped, flattened, or retained

The [historical evidence in PLAN.md](PLAN.md#historical-decision-record) links original experiment records. The final decision ledger distinguishes architectural eliminations from genuine source-level rejections.

| Source | Historical evidence and disposition | Proposed next decision |
|---|---|---|
| GO-CAM | Terminal route removed; raw source retained. Real versus shuffle HOLD difference −0.000050 (interval crossed zero); saved-checkpoint removal prediction RMS 1.32e−7. One activity-to-expression readout was tested, not an independently matched GO-CAM source ablation. | Isolated typed activity/causal channel, with matched shuffled relation control. |
| eCLIP | Direct terminal channel removed; raw source retained. Saved-checkpoint removal raised HOLD by 0.000132; isolated terminal channel trailed shuffled. Neither is independently retrained source-specific evidence. | Revisit binding representation, not inferred expression regulation. |
| EpiFactors | Acquired in v870; v871 multiresource bundle scored HOLD 0.609574 vs 0.612757 (−0.003183) despite full coverage. No EpiFactors-specific ablation found. | Isolate regulator/class and complex membership channels before judging. |
| GOA | Current annotation use retained. One-seed removal was +0.001054 TUNE / −0.000511 HOLD with intervals including zero; separate three-seed modern GO addition improved mean HOLD by 0.001251978. These were historical development comparisons. | Preserve current use; isolate any incremental ontology/annotation representation from it. |
| Complex Portal | Retained after PPI deduplication; historical import covered 174 perturbation rows and 59 within-2,057 pairs. N-ary complexes became pair features; no source-level predictive rejection. | Keep original n-ary complex identity; test incremental representation rather than another pair expansion. |
| DepMap | Retained as a distinct 24Q4 functional prior; derived coessentiality is recovered. | Continue the explicit DepMap exception separately; never use association polarity as causal sign. |

The strongest evidence is that past terminal representations failed to yield enough incremental signal or computational value, not that the databases are biologically invalid. The audit demonstrates technical feasibility of typed, source-specific priors; predictive utility is unresolved.

## Recommended integration experiment (not yet run)

1. Build versioned, digest-pinned **typed sidecars**, preserving original source witnesses, source identifiers, context, evidence strength, contradictions and provenance; keep the existing exposure graph byte-identical. Require reviewed source terms and admissible evidence lineage. Use frozen catalog/split and FIT-only construction where applicable.
2. Run **source-isolated** matched ablations against the unchanged baseline. Distinguish new GOA annotations from existing ones; test DepMap and eCLIP for large incremental identifier coverage, EpiFactors and GO-CAM separately, and Complex Portal for n-ary structure rather than coverage. Use matched capacity/compute, multiple seeds, relation-aware shuffled controls, prespecified TUNE interpretation and independently reserved evaluation rather than repeated selection on historical HOLD.
3. Fuse only validated channels through controlled comparisons, measuring overlap, incremental gain, FIT-supported process eligibility, missingness, and runtime. Never collapse causal regulation, molecular activity, binding, membership, and coessentiality into interchangeable edges.

## Reproducibility

- [PLAN.md](PLAN.md) and [source expectations](sources.json).
- Implementation: [native plan](../../src/rico/plans/priors/process_prior_audit.py), [stage adapters](../../src/rico/stages/priors/process_prior_audit.py), [audit primitives](../../src/rico/priors/process_prior_audit.py), [command](../../src/rico/commands/process_prior_audit.py).
- Tests: [audit tests](../../tests/test_process_prior_audit.py), [plan tests](../../tests/test_process_prior_audit_plan.py), [quality summary and retained full scans](quality/SUMMARY.md).
- Immutable local VIPER stage snapshots and artifact provenance are enumerated in the [attempt receipt](runs/canonical/01MAE50DX80V3DNBHEQ0XT5QKN/attempts/1/resolved.yaml); final report snapshot is `ca56b850fa355be7bf4596111c2ab0e4d97e66054c9fd9fc7424433ea978d161`. Original generated outputs include `source_inventory.json`, `mapping_audit.json`, `mapping_records.jsonl`, `resolved_assertions.jsonl`, `assertions.jsonl`, `assertion_summary.json`, `coverage.json`, `coverage.tsv`, `decision_ledger.json`, and `AUDIT.md`. Large generated payloads are kept in VIPER storage, not Git.

No model training, production graph changes, new external expression-response imports, or predictive improvement claim resulted from this experiment.
