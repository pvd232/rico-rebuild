# Candidate normalization revision status

The revised configuration is explicitly dispatched as run36277920530, sourcec06c1107fb3b1958ae10d3a8c54a2e9dc4c96065, experimentrebuttal_v1_seed1/scope=rooted. It is queued for mantra-rico-l4; another branch's run36277943726 occupies that runner. No rooted training score is available as of 2026-09-26 23:04UTC. No competing GPU process was started.

The original global experiment has since continued in a second attempt from1024 to2048updates. Its MC16global-control native validationPD fell from0.218853330 at1024 to0.199308699 at2048, with deterministic contexts still empty for all82queries. The registered matched comparison retains the original0–1024 segment; no comparison to a more-trained global model will be substituted.

Four new selector tests plus four existing local tests passed; two existing actual-GAT cases were skipped on the Mac because PyG is absent. The six original tests (including GAT) remain the L4 job's launch gate. This does not assert numerical reproduction or generalization.

The scientific implementation is unchanged byte-for-byte from3ffd316 except for the runtime candidate-scope parameter. The reused rooted path is now the active experimental configuration: root plus top10incoming neighbors, same temperature/threshold/weighted pooling/parameters/optimizer and fixed validation schedule. It tests an unresolved source interpretation, not an exact author-code correction. See PROTOCOL.md for hypotheses, limitations and review.

Future launches are dispatch-only. The inadvertent infrastructure-push run36278072673 was cancelled before it began; run-attempt-specific output names avoid log/artifact collisions. Original checkpoints and existing source histories are preserved.
