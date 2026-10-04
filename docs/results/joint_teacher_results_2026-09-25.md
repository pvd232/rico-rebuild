# Joint teacher–student comparison — 25 September 2026

Completed Actions 36213955737, source 1d2ec23a720c1bda4b4df596889cb7fd293bcd4a. Two historical-rule replays and six matched no-AG graph fits. No candidate reached +0.003 selected TUNE PD; no second seed; no production promotion.

| Variant | Selected update | TUNE gene PD | HOLD gene PD | Terminal HOLD gene PD |
|---|---:|---:|---:|---:|
| frozen | 32 | 0.323657431 | 0.541458447 | 0.541458447 |
| joint | 29 | 0.322085384 | 0.540116571 | 0.539887117 |
| joint_slow | 23 | 0.322248890 | 0.537759626 | 0.537560313 |
| joint_anchored | 32 | 0.322539955 | 0.538119655 | 0.538119655 |
| joint_response_only | 21 | 0.323754462 | 0.539913144 | 0.541341502 |
| teacher_independent | 22 | 0.323756294 | 0.540476001 | 0.541353710 |

All controlled fits use the same seed, student initialization, teacher checkpoint, 32 full-FIT updates and original student loss. Every update 1–32 is TUNE-eligible. Teacher supervision is retained; live donor-key gradients are restored exactly through recomputation. The variables are teacher learning rate, alignment feedback and the explicitly declared initial-key anchor. See [policy](../../archive/reports/joint_teacher/36213955737/policy.json) and [decision](../../archive/reports/joint_teacher/36213955737/decision.json).

## Findings

Historical frozen coefficient correlation is 0.583845 and joint is 0.584147; their Step03 HOLD PD values are 0.573252 and 0.562461. The old 0.584 result was not a new scale of gene PD. Historical replay uses the saved teacher from the later architecture audit, not a claim of bitwise reconstruction of an unsaved earlier checkpoint.

Full joint sends alignment feedback into a pretrained teacher from an initially untrained student. Its initial teacher-parameter alignment gradient norm is 0.435912, versus 0.015934 for student response feedback and 0.090667 for teacher supervision. Teacher LOO retrieval coefficient correlation falls from 0.738917 to 0.636739 and centered key stable rank from 10.03 to 3.88, while its direct coefficient head improves from 0.758514 to 0.817480. Improving a direct head is not the same as improving the retrieval bank.

At the same slow teacher learning rate, removing alignment feedback preserves LOO correlation at 0.741362 and key stable rank 9.66, versus 0.702964 and rank 6.26 for full slow joint. This supports alignment feedback as a contributor to degraded teacher geometry in this experiment, but preserving it did not produce a material prediction gain.

The fixed 128-gene teacher probe gives 0.713 cosine between disjoint half-bag estimates and 0.280 after bag permutation while identity conditioning is retained. The teacher uses cells. Higher half-bag consistency after unrestricted joint training coincides with reduced key diversity, so it is not automatically improved estimation.

The frozen model FIT-versus-TUNE PD-gradient cosine falls from +0.763 to +0.143 to -0.058 at updates 0/8/32. These are local raw-gradient observations, not actual AdamW update attributions. Full parameter trace JSONs include all loss-term norms/connectivity, teacher and student routes, composition errors, and true cross-split metric-gradient alignment. Maximum observed relative composition error is 5.60e-7 across 18 checkpoints.

## Scope and storage

The raw-prior late four-layer graph has 976,980 student parameters; the teacher has 269,778 parameters and 169,637 observed cells in fixed bags capped at 192. FIT controls and teacher Family64 remain in-sample. This is one seed, 32 updates, and developmental HOLD, without independent numerical replay certification. Syntax and restored-key agreement were checked; three unused imports were removed after the run with no training-code behavior change. No full test-suite or independent review approval is claimed.

Raw results and selected/terminal HOLD row scores are in [the run directory](../../reports/joint_teacher/36213955737). Model states and predictions remain on the dedicated L4 under /home/machina/rico-controlstate-stopping-experiment/joint_teacher_panel/36213955737-1. The original run source remains pinned at 1d2ec23; the later import-only cleanup does not replace its execution identity.
