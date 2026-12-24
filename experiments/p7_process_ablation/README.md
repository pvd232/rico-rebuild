# P7 process identity and causal transport: matched ablation

Status: all three arms finished and independently scored. These results
are matched exploratory comparisons of the older fixed Family64+STRING112
backbone, **not the learned G/P7 identity architecture**. All arms use the
same verified prepared bank.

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

## Grouped reference (Dec. 24)

The replace-only prepared bank completed as `01MAKXRADSNCVTSHBPSTMAKQ6X`:
response SHA `98183eb810769c3db433ce7ec647b76b3e211ee14c8462c35c7b462bad6d4e96`,
nonprocess content SHA `6c8161332c2257174489b1125a3f5e9399f6a483a0d2f67f0fb0b35bea9d072c`.
The actual shared manifest SHA is
`a559ab98998eade81de9e7180dfb0b3d6392944f3421e73c6ed1905781016bf8`.

| Arm | Native training run | Selected/completed passes | TUNE | HOLD |
|---|---|---:|---:|---:|
| grouped | `01MAKXV4KH3D5PPVVGAEZ91TZ6` | 8/13 | 0.671165315 | 0.635249095 |
| identity | `01MAKYCE9VA9JH5WR79VA3K5M9` | 13/18 | 0.671209391 | 0.636240112 |
| causal | `01MAKYE0XYPYXAR8XGJ6ECYQMZ` | 10/15 | 0.671102333 | 0.636357938 |

The frozen grouped model was scored on CPU by verified VIPER run
`01MAKYHFM9E8F04RZK92FMQAXD` (`p7_hold_pearson_delta`; one verified
measurement). The independent TUNE check matched the worker's selection to
1e-16; the selected TUNE target values equal the pinned truth. The HOLD
scorer checked exact ordered perturbations and gene axis, never accessed
a checkpoint, and produced no protected outcomes as output. See
[`evidence/grouped/scores.json`](evidence/grouped/scores.json) and the
retained compact source receipt. Actual predictions are local immutable
inputs, not Git contents.

On grouped TUNE, zeroing all process contributions obtained 0.670745881
(+0.000419435 for the actual model). FIT-mean residual correlation was
0.558400190 versus 0.556047687 for zero process. The fitted field gains
were small despite exact 5% initialization. This is an observational
within-checkpoint intervention, not independently retrained no-process
performance. Field effects, effective ranks, and gradients are retained
in the training and TUNE diagnostics JSON. This is a new matched native
reference; it must not be presented as an exact historical P74 replay.

## Completed older-backbone exploration

The identity and causal HOLD scorer runs `01MAKZ592EYGAJR73E6CF5E6FK`
and `01MAKZ5MYDYMHSSZCVJTXXQSRP` passed native `verify_run` with one
measurement each. The exact pinned TUNE truth values and HOLD evaluation
axes were independently checked for all three. Teacher initialization,
common predictor core, and prepared bank hashes match all arms.

Identity improved HOLD by +0.000991017 over grouping (TUNE +0.000044076).
Causal improved HOLD by +0.000117825 over identity (TUNE -0.000107058).
Causal selected TUNE propagation activated nine additional query-state
pairs at hop one and two at hop two. The message-to-seed RMS ratios were
0.03633 and 0.00747. Coverage is too limited and one seed insufficient to
make a general causal-effect claim.

**Architecture audit:** the native fixed Family64+STRING112 path used for
these runs reproduces neither historical G nor learned P7: G used FIT-only
annotation PCA256 for fixed teacher covariates and learned response-PC256
student identity, dynamic masked graph proxies, direct reconstruction,
masked-proxy reconstruction, corrected missing STRING rows and PPI messages
off. The three scores are retained only as exploratory results for the old
backbone. Comparisons of the learned architecture require separate frozen
matched runs, not reinterpretation of these receipts. No new run authorized.

## Learned-G source correction and launch contract

The next matched experiment uses `identity_encoder=learned_g` explicitly.
The old fixed Family configuration cannot enter this launcher. The exact
new run intent lives in `intent/grouped.json`, `intent/identity.json`, and
`intent/causal.json`, containing the shared verified manifest, all four
bank blob identities, causal graph identity, prior/availability identities,
model and selection settings, and split/support counts. These are scientific
intent records, **not authorization to provision hardware**.

Exact historical source anchors: `raw_fit.py` SHA `ead972d18767c61eb011cc60ad38f36cf6ce2759d3b7aa86b475580bf2739c3d`,
`step_layers.py` SHA `6f2198da439f7e8512f084e59775fee1d87dfbc07d35db88fb95603f7c15bb33`,
`wide.py` SHA `2c481ad67473013b8b2a8a6d7c6c9647a468b86295988fe669a67a714af775a0`,
`response_init.py` SHA `8228d7eef1c5bd6a2617ff2c4049319a9ebade1b72ca4eaf0525e91cf690553b`.
The historical corrected STRING tensor SHA is
`41d34620f5e67618fa0011b35d847fb589318f9d54fcedd33b1a86dc461e5421`.
The source bank is derived from the original STRING112 manifest
`58def60f1bd821a2acb341e14ab7ef1e9b0698a8676718a89d98805d3301a8e6`.

The native `prepare_learned_g_identity` stage verifies exact source bytes,
HGNC identity and FIT/TUNE/HOLD axes, removes the old Family block and
requires the exact historical corrected STRING tensor. It builds fixed
teacher annotation PCA256 from FIT alone. Teacher controls are explicitly
zero-width. The student is initialized with the historical FIT response-PC
256 two-step projection and learns its full active annotation matrix with
zero weight decay. The teacher and student input widths are 368 (256+112),
query/key width 128, and graph message width 64. Dynamic proxy rankings
use the current projection and select 16 FIT donors after masking, with
retained score gradients. Direct reconstruction head and normalized proxy
MSE each have weight 0.1. Gene MSE scale is 12.667215347290039. PPI graph
messages are off; direct STRING features remain. The same FIT residual
basis is checked against the saved bank; shifts must be zero. Selection
uses TUNE only. The selected learned model replays the same dynamic feature
and graph path before any sealed scorer sees HOLD predictions.

Actual CPU verification: the source annotation and availability archive
hashes matched; 2,057 HGNC identifiers exactly match the merged graph query
axis; unsupported STRING counts are 168 FIT, 2 TUNE, 5 HOLD. On the actual
pinned 2,057×6,766 annotation matrix, FIT PCA produced 6,766×256 loadings,
2,057×256 fixed teacher features, 403 inactive columns, and FIT scale error
at most 1.19e-7. CPU teacher digest
`5ac97f162559766da2d22c4053abc8fb29dada8f931f5e0b1b9138451f1edeb1` is
not asserted equal to a CUDA reduction. 84 focused CPU tests passed, including
bit-exact response-projection parity with the exact archived source on a
small fixture, gradient paths, old-intent rejection before execution, and
zero-control teacher forward. Full scans: active 540 Python files,
Ruff 215 and Pyrefly 275 existing findings; archive 102 files, Ruff 645 and
Pyrefly 668 existing findings. All four scans exit 1; no new findings.
Reports retained locally in `logs/p7_learned_g_validation/`.

The approved private worker source and seven-pointer `model_inputs.json`
map must contain `response_data`, `dependency`, `cell_pool`, `tune_truth`,
`manifest`, `annotations`, and `string_availability`. On the controller,
run each exact command with `--preflight` first; only a separately approved
hardware launch may remove that switch:

```sh
python -m rico.experiments.p7_process_ablation grouped --model-inputs <seven-pointer-map> --intent experiments/p7_process_ablation/intent/grouped.json --preflight
python -m rico.experiments.p7_process_ablation identity --model-inputs <seven-pointer-map> --intent experiments/p7_process_ablation/intent/identity.json --preflight
python -m rico.experiments.p7_process_ablation causal --model-inputs <seven-pointer-map> --intent experiments/p7_process_ablation/intent/causal.json --preflight
```

The controller validates bank artifact content-addresses without fetching
multi-GB payloads. The worker feature stage must still verify the actual
STRING tensor and residual-bank arithmetic before a teacher update. No
full learned-G CUDA training or archived end-to-end score parity has been
established at this source checkpoint. Do not present the earlier scores
as learned-G results.

Controller preflight update: all three actual seven-pointer `--preflight`
CLI invocations exited 0 on the Mac. Source enrollment run
`01MAKZY4VM48J2TZDCQF7GHFXG` was published singly to the approved private
VP recovery bucket. Both source payloads were read again through a fresh
VIPER store with foreign-local paths disabled and matched their pinned
hashes. The seven-pointer map SHA is
`6fc2e34601d903edb4aad414b0b285d6dd360727cbae493246ef8289b63cd9e6`.
Worker source is the clean Python snapshot at commit
`8ee2c83ef8d5dbd4894fe61bb51e4942bb2d7ada` (incremental Git bundle SHA
`9cf4c0252c424b82683b1bdb11d81d54e36bfc041e6fb26b5f9fdd34928d4d1e`).
The actual prepared bank's corrected STRING112 tensor was independently
verified by 8,348,750 bytes of capped remote byte-range reads, obtaining
exactly the historical tensor digest above. No full response bank or
checkpoint was downloaded. Source and range proof receipts are retained in
[`evidence/learned_g_preflight`](evidence/learned_g_preflight). This verifies
input identity, not end-to-end training parity.

## Corrected learned-G matched results (Dec 24)

All three native runs completed successfully using the verified learned-G
source and identical prepared bank. Their common initialization, learned
identity projection and teacher hashes match, as do the 20 pass random
stream hashes. Each stopped by TUNE plateau after 20 passes and selected
pass 15, seed 123465. The independent CPU HOLD scorer verified the frozen
predictions against the ordered sealed HOLD targets and split. Each
compact packet passed all ten member hashes. TUNE truth and names exactly
match the pinned source; causal TUNE re-scoring differs by one float64 ULP.

| Representation | TUNE | HOLD | Training run | Verified HOLD score run |
|---|---:|---:|---|---|
| Grouped | 0.6768189748041753 | 0.6344468100781524 | 01MAM0P03TXEV32G7KK0G1XEYS | 01MAM1J3KGDH7QH9C0SMQTMCAM |
| Identity | 0.676583334829157 | 0.6342506444783873 | 01MAM0MPNAMSVMDT8K7SN5T592 | 01MAM1JD7R20NV8X9FFG4XWQ90 |
| Identity + directed signed propagation | 0.676563092755335 | 0.6342581485127949 | 01MAM0PJ3RTHS8MCPW6S0FP8DR | 01MAM1KE8N7Z3RTD1PV0QQ2Y3B |

The grouped architecture led both metrics. Identity relative to grouped
was -0.00019617 HOLD; adding causal propagation to identity was +0.00000750
HOLD, -0.00002024 TUNE. These single-seed differences do not establish
a reliable advantage. Only nine new TUNE query-state pairs were active
after hop one, and two after hop two; message RMS relative to seed was
3.46% and 0.71%. Thus this is a low-coverage pilot rather than a test
of comprehensive causal knowledge. Zeroing all six process fields
at selected TUNE inference decreased Pearson delta by 0.00052436,
0.00052328, and 0.00050677 respectively. Mean pass time was 24.75,
24.95, and 24.58 seconds; peak predictor allocation ~13.6 GB each.
The full compact diagnostics and score provenance are in
[evidence/learned_g_grouped](evidence/learned_g_grouped),
[evidence/learned_g_identity](evidence/learned_g_identity) and
[evidence/learned_g_causal](evidence/learned_g_causal).
No full model checkpoint was transferred to the Mac. These are matched
current-backbone experiments; they are not exact end-to-end replays of
the historical archived P7. The previous Family64 results remain
explicitly separate exploratory results.

## Locked-zero process control (Dec. 24; pending)

The old fixed Family64 scores do not isolate process identity as the cause of the higher HOLD result: the three selected passes differ and there is one optimizer seed. On the identical augmented graph, learned-G grouped TUNE is +0.005654 relative to fixed Family64 grouped; after zeroing all six fields at inference the difference is still +0.005549. This is an inference intervention, not an independently refitted baseline. Across 10,000 paired resamples of the 82 TUNE perturbations (random seed 123465), the old identity-minus-grouped difference is +0.0000441, 95% percentile interval [−0.003137, 0.003323]; causal-minus-identity is −0.0001071 [−0.002063, 0.001847]. The corresponding current learned-G differences are −0.0002356 [−0.000742, 0.000206] and −0.0000202 [−0.000157, 0.000118]. These intervals are conditional on the fitted checkpoints, not seed-level intervals.

The pinned merged graph (SHA `2045048d62f430369434b9204a680b5ed5c011fee42f21910e90f45dd99d5f61`) directly covers 1,692/1,703 FIT, 82/82 TUNE and 272/272 HOLD query identifiers. Per-field direct FIT coverage is Reactome 1,347, CORUM 834, MitoPath 189, functional 1,673, machinery 170 and RNA 1,504. Functional evidence overlaps every other TUNE field; additional sources need complementary mechanistic semantics, not just more gene memberships. Reactome 9,370/13,255 states and functional 4,579/6,492 states are unseen by FIT at selected diagnostics. Existing explicit biological-process hierarchy sharing is a grounded follow-up for sparse states; no new source is justified by coverage alone.

A predeclared 2×2 current-source comparison holds the seed 123465, grouped process representation, exact graph and prepared bank, rank 32 per field, stochastic streams, teacher/predictor settings, and TUNE-only selection rule fixed. Within each of prepared Family64+STRING112 and learned-G, compare the standard calibrated fixed six-field process gain with that same calibrated initialization but all process gains locked at zero throughout training. The zero arm removes gain gradients from clipping and prevents gain updates; six-field dimensions and the fixed response head remain unchanged. This preserves the shared architecture rather than substituting an independently sized decoder. TUNE controls model selection (minimum 8, patience 5, maximum 32 passes); HOLD predictions are independently scored only afterward. Compare same-pass TUNE curves where available and selected HOLD, rather than comparing best HOLD epochs. A single seed remains exploratory.

Controller source `9d186a52982806f205ed454a05addc0f6c9457e7`, source tree `f105018dc0b7412421a8cd285e0b7c505bf5daf2`; 18 focused CPU tests passed (including exact output equality under zero gain and no gain optimizer update). On the worker the identical canonical source tree was reconstructed from pinned private commit 8ee2c83e through a checked source-only patch, because the incremental bundle referenced unavailable promisor objects. Worker private commit `2c01c0185502ded7c3644f4a90869da002bbfacc`; source-only patch SHA `4706b869ba395e271790dd8f902a69e9968408462ac2e357c0fdf91e1f076abd`. One bounded Spot L4, g2-standard-8, provider identity verified. Exact checkpoint bytes remain remote; only compact evidence is collected. No outcomes yet.
