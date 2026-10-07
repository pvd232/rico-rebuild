# Direct-source ablations after CORUM baseline promotion

The selected baseline removes the frozen CORUM contribution from the direct
student query and query/donor identity similarity. The user promoted it after
positive matched TUNE changes on seeds 123464 and 123461. Its frozen receipt is
`archive/configs/frozen_corum_student_removed_baseline_2026-10-04.json`.

All comparisons below use seed 123464 and reuse the completed baseline. Each
candidate starts from that baseline independently. Every fit selected pass 6,
completed 9 passes, and stopped on TUNE plateau.

| Candidate | TUNE PD | Change | Diagnostic HOLD PD | Change |
|---|---:|---:|---:|---:|
| Selected CORUM student removal | 0.664603656 | — | 0.621092629 | — |
| Add CORUM annotation messages to response graph | 0.664648388 | +0.000044731 | 0.621173118 | +0.000080489 |
| Also remove GO257 from direct student input | 0.665657707 | +0.001054050 | 0.620581997 | −0.000510632 |
| Also remove gene-family from direct student input | 0.658569521 | −0.006034135 | 0.609412688 | −0.011679941 |

## Decisions

The CORUM annotation route's TUNE gain falls below the 0.0001 meaningful-improvement
threshold. Its TUNE paired 95% interval is [-0.000075623, +0.000180452]. Keep the
simpler selected baseline. Its small diagnostic HOLD gain has conditional interval
[+0.000002690, +0.000160043].

GO removal is a single-seed candidate for replication. Its paired TUNE interval
is [-0.000663595, +0.003130877], and its diagnostic HOLD interval is
[-0.001559986, +0.000515034]. The selected baseline remains unchanged.

Gene-family removal lowers TUNE substantially and is rejected. Its diagnostic
HOLD change has the same negative direction. Retain the direct gene-family input.
The original per-arm receipts contain the paired intervals and per-identity deltas.

## Matched design and execution

Source removal subtracts one previously authenticated component from the frozen
joint Family64 decomposition. Projection weights, output scale and original
float32 roundoff residual stay fixed. Teacher Family64, graph proxy similarities,
process memberships, control predictions, Interaction112 and the original student
noise distribution retain their baseline values. Each run checks the common
teacher trajectory after training. These are conditional direct-input effects.

The CORUM graph candidate uses zero-initialized mean complex annotations before
the existing response-graph layers. Its CUDA gate verifies identical initial
predictions and common weights, live annotation gradients after the initial
graph projection update, fixed response basis, and strict checkpoint replay.
Source-removal gates verify the retained consumer boundaries and replay.

TUNE selects checkpoints and controls stopping: no minimum passes, patience 3,
meaningful improvement above 0.0001, and the existing 32-pass schedule as a ceiling.
HOLD is evaluated only at the selected checkpoint and remains diagnostic.
GPU tensors remain resident and the numerical precision is unchanged.

GO ran on mantra-rico-l4 while gene-family removal ran on the freed
mantra-rico-l4-regular-2. The GO host was stopped after successful preservation.
New controllers archive low-level storage output and display concise progress.

## Receipts

- Baseline: `corum_student_isolation_20261004/result.json` and
  `corum_student_isolation_20261004_s123461/result.json` beneath this directory.
- CORUM graph: `corum_graph_annotation_20261004_s123464_v2/result.json`;
  [completed Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/37170384744).
- GO: [PR #8](https://github.com/pvd232/rico-rebuild/pull/8),
  `go_student_isolation_20261004_s123464/result.json` on that branch;
  [completed Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/37170740567).
- Gene-family: `gene_family_student_isolation_20261004_s123464/result.json`;
  [Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/37171043357).

Model and report receipts retain cloud references and content hashes. Candidate
artifacts are locally evicted only after cloud verification.
