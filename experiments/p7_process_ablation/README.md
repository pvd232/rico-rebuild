# P7 process identity and causal transport: matched ablation

Status: native implementation and CPU validation in progress. No accelerator
allocated for this ablation and no scores yet. Graph and prepared-bank native
receipts pending.

## Three arms

All use seed 123465, six fixed source fields, identical rank-32 factor
parameterization per source, shared signed decoder gain budget, FIT-only
initialization/calibration (target process RMS influence 5%), unchanged
teacher/predictor batch order and settings, TUNE selection only. Minimum 8
predictor passes, patience 5, maximum 32. No adaptive routing, no learned
edge sign and no HOLD outcome access on training workers.

| Arm | Process representation | Directed propagation |
|---|---|---|
| grouped | source-qualified existing process groups | none |
| identity | one distinct state per process identity | none |
| causal | same identities, same direct seeds | two signed hops, alpha 0.5 |

The grouped arm is a **new matched reference using the same augmented graph**,
not historical P74 score parity. All arms use the identical final merged graph
artifact SHA and one exact native prepared input manifest SHA. The P74 original
graph SHA is `14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3`;
the canonical native prepared Family64+STRING112 input assembly is
`01MACZBK01G64ZC0NK4RFPHM3T`, manifest SHA
`58def60f1bd821a2acb341e14ab7ef1e9b0698a8676718a89d98805d3301a8e6`,
response data SHA
`92a676b7cabe2982bc0fa5eb55914ab0144bbd274996e59a34cd81ecad52fc8d`.
These original bank identities are retained in
[the fit audit](../rr_prior_comparison_1221/fit_audit.json).
Actual native bank hydration is required; foreign local paths are not
treated as available. The historic G runner's corrected STRING-only
representation and dynamic query projection are not this native benchmark.

Graph source: the same verified P74 prior plus unique GO-CAM activity
identities retaining per-model context, uniquely resolved enabling gene
intervention seeds, and direct signed relationships with raw witnesses.
Direct positive/negative RO_0002629/RO_0002630 only; unsigned causal precedence
and provides-input remain separately inventoried, never silently treated
as signed edges. No reverse edge, no manufactured GO-term edges, duplicate
witnesses do not multiply edge mass, contradictory active signs rejected.
Incoming absolute edge mass normalized by target; transport is finite
`s + alpha A s + alpha^2 A^2 s`. Empty active edge inventory gives exact
identity parity.

## Execution and diagnostics

CPU preparation validates all original FIT/TUNE bank digests and ordered
HGNC prefix, replaces only process arrays, independently reloads/hashes
every unchanged payload field, and retains dependency/cell-pool/TUNE hashes.
HOLD is never input to preparation or worker training. Worker freezes
selected checkpoint under normal VIPER verification; separate authorized
scorer opens HOLD afterward. No duplicate training or checkpoint download
to Mac. Report TUNE selection Pearson delta and independently adjusted
HOLD Pearson delta (standard native conventions), both side by side.

Planned diagnostics: actual FIT initial calibration, per-field RMS and
global gains, FIT-supported/rare/unseen process states, U/A effective rank
and gradients, selected TUNE per-query zero-field and all-process-zero
interventions, signed hop activity/RMS/cancellation; actual stream digests,
selected pass, seconds/pass/peak VRAM and input/checkpoint references.
A diagnostic not yet implemented/recorded will be labeled as such rather
than fabricated. No oracle HOLD or synthetic target is used.

## Preflight receipts and implementation notes

The first verified P74+GO-CAM parser artifact was run
`01MAKWG84XGR36NWY127BEHGXV`, SHA
`770ccedf78662dceace02becd7f377b4724c0de0fad551ad4998bec2e9285fc6`.
It contains 20,873 states, 3,296 directly signed links and 411 unsigned
relations. The canonical native bank process digest is
`d8b81391edccd5ab8554dd5c55b23d41f77b66f47755b39edc686cd25637ca77`.
A source comparison found its 14,285 state IDs differ in order from the
historical P74 base and include one additional unseeded Reactome state.
All 42,786 native seeds correspond exactly by query, state ID, role and
value; original group partitions are bijective on shared identities.
The final prepared graph must preserve that exact native base prefix and
append the remapped additions; do not use the initial parser artifact as
the final native-bank extension. Final native-relative receipt pending.

TUNE selected process interventions are replayed without changing weights;
unscored HOLD predictions are written on the worker without resolving
benchmark truth or split artifacts. The separate CPU scorer receives only
the compact frozen predictions and verified HOLD truth/split.
Initial FIT support and parameter participation-rank diagnostics, first-step
per-pass field gradient norms, predictor peak VRAM, selected TUNE field
contributions, all-zero intervention, FIT-mean residual scores, and finite
hop activity/RMS/cancellation are now declared in the native source;
actual values await training.

A synthetic 32-query, 5,000-gene, six-field, rank-32 CPU readout test gave
1.866 ms versus 0.245 ms median (old loop versus batched), max absolute
difference zero. This is a CPU kernel microbenchmark, not observed GPU
epoch speed. No GPU was allocated for validation. The deferred loss/trace
test preserves prior Python summation and exact interleaved draw digest.

The exact original manifest was read and verified from retained storage.
All four bank blobs exist at their recorded hashes and sizes:
response data 1,961,317,268 B, dependency 87,443,109 B, cell pool
63,461,678 B, and TUNE truth 1,531,373 B. The FIT/TUNE-only native-bank
recovery stage checks these immutable inputs and captures them as declared
artifacts. The replace-only preparation stage then emits one shared
graph-adjusted bank and proof that every other tensor/metadata field is
content-identical. Each of the three worker arms resolves the same
prepared manifest and process SHA. Worker publication/recovery of the
shared bank is not yet executed at this preflight checkpoint.

Final verified native-relative graph: run `01MAKWZ7BMT3BCMPQGE7BN6KR7`,
SHA `2045048d62f430369434b9204a680b5ed5c011fee42f21910e90f45dd99d5f61`,
audit SHA `18766bdf778dc7508a6d86e16edfd75c94d678fb980d834252a30124fc25d166`.
The old native graph is preserved as an exact prefix (14,285 states); the
final graph has 20,874 states, 82,379 intervention seeds, 3,296 directly
signed edges to 2,877 targets. Grouped source sizes (2,623, 309, 51, 6,490,
25, 72) yield 9,570 groups; identity source sizes (13,255, 881, 149, 6,492,
25, 72) yield 20,874 coordinates. CPU preflight instantiated both modes
and executed causal activities on two queries. Training source is local
commit `f389ebebdce06b8da473a7fb85492983e1011d39` plus the worker graph
enrollment helper. No public source push.
