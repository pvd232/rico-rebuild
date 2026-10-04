# Learned proxy implementation review

2026-10-04. Review performed after the first implementation pass and before training launch. This is an explicit self-review against the actual call graph; no independent reviewer is claimed. Parent revision: db22e34553254274a8316de5e6bc062354ab29fa. Runtime gates are in tools/check_learned_proxy_cuda.py and saved in each arm's cuda_gate.json.

## Scope reviewed

Architecture validation and checkpoint serialization; model construction/calibration and RNG state; graph parameter collection and optimizer coverage; live biological environment and cache lifetime; proxy numerical construction and query/hidden masks; supervised targets and objective weighting; score/selection/HOLD boundaries; experiment runner and workflow; GPU residency and allocation.

## Findings and resolutions

1. **Fixed annotation similarity bypassed the learned graph.** The unified environment previously retained the offline proxy_similarity matrix for all proxy selection. Learned mode now computes GraphProxyHead(G), and proxy_pack routes to that live differentiable kernel. Fixed mode preserves the previous top16 computation.
2. **Final-loss gradients are initially blocked by a deliberate zero projection.** The initial student graph_input weight is zero. The first CUDA gate correctly found zero prediction-to-proxy gradient at initialization. This is the inherited initialization, not evidence of a permanently detached proxy path. The gate now checks that response reconstruction reaches graph annotations immediately and that the final prediction objective reaches the proxy head after one optimizer update. No initialization change was made to force that test.
3. **Masked values require explicit zeroing.** Multiplying zero attention by NaN values still produces NaNs. statistics masks both logits and response values before matrix multiplication. Hidden-value poisoning must leave the masked query unchanged.
4. **A per-query dense attention tensor would waste GPU memory.** Cache the complete gene-to-FIT kernel plus numerator/denominator once per hidden mask and use leave-one-out sufficient statistics. Explicit masked softmax output and gradient comparisons check this algebra. Query exclusion through subtraction has normal float32 rounding; this is documented, not claimed bitwise equivalent to all alternative summation orders.
5. **Calibration could confound the arms.** Both arms register the same head, initialize it inside a forked RNG context, and calibrate with the fixed kernel. Learned routing activates only after calibration. Full initial state hashes must match.
6. **A new module could be omitted from the optimizer.** ResponseContextEncoder.graph_parameters includes proxy_head. Existing optimizer coverage validation enforces every trainable parameter exactly once. The fixed head has grad=None and therefore receives no optimizer update.
7. **Masked response packs were being built twice.** model.prepare previously built masked packs that the resident core ignored and rebuilt. It now returns only a descriptor when hidden is supplied. The resident core remains the sole masked-pack assembler. This removes redundant compute without changing roots, topology, ordering, masks, or random draws.
8. **Batch size changes would change the experiment.** hide(rows) excludes every query and expands to at least20% FIT. One episode with all1703 query rows has no donors. Keep paired stochastic episodes, compute the full biological graph and full proxy kernel, and separately probe full query-pack memory. Full-batch optimization with new masks is outside this isolated experiment.
9. **Artifact transport must not delay scores.** The runner has no Viper imports/calls and no publication phase. Selected checkpoint, predictions, history, and hashes remain on the VM. Only compact receipts are uploaded by Actions. Cloud-preservation claims remain false.
10. **Interpretation must match the intervention.** Learned mode changes similarity, donor support (16→all eligible), and adds response reconstruction. Results can establish the combined intervention's effect; they cannot attribute the effect to one of those changes alone.

## CUDA acceptance gates

- Full registered initial states identical across arms.
- Direct biological input176, retrieval matrix304×304; no direct Family64/GO257/Interaction112.
- Legacy descriptor NaN poisoning leaves student predictions bitwise unchanged.
- Hidden response poisoning leaves masked queries bitwise unchanged.
- Dense proxy outputs and gradients match an explicit independently masked reference within stated float32 tolerances.
- Hidden donor logits have zero proxy gradient.
- Proxy reconstruction reaches graph annotation parameters.
- Final prediction objective reaches the proxy head after one optimizer update.
- Learned head receives gradients; fixed head remains unused.
- Complete objective has finite gradients and exact optimizer coverage.
- Response decoder basis remains unchanged.
- Strict state-dict reload reproduces TUNE predictions bitwise.
- Report actual CUDA peak memory and complete-objective time.

The full-FIT VarPro auxiliary retains its prior leave-query-out policy, while masked prediction and proxy MSE use episode-wide hiding. Teacher/control retain their pre-existing inputs and objective; the experiment introduces no Family64 recovery shortcut or additional teacher distillation. Existing graph internal self-state updates are unchanged.

## Post-run review procedure

Verify common teacher trajectories, minibatch/hiding stream hashes, initialization, input manifests, checkpoint selection, saved prediction scoring, and paired TUNE/HOLD differences. Record failures and uncertainty in LEARNED_PROXY_RESULTS.md. Do not promote a candidate solely from its proxy-training MSE.

## Prelaunch verification result

Learned-arm CUDA gates passed after resolving the initialization-aware test: output reference error2.09e-7, gradient error2.38e-7, live final-objective proxy gradient after one update0.09770, strict replay and hidden/legacy poison checks passed. A full-query autograd memory probe produced a controlled CUDA OOM; inference alone fit at 20.40GB. Training will retain resident execution packs. The pinned workflow reruns acceptance checks on each arm before training.

## Completed post-run review

Both Actions jobs passed on launch revision `c45b234cd5342c20cd6e3c8e893d62e399f549b0`. All 39 common teacher epochs and 14 common query/mask passes match exactly. Actual training initial-state hash is `3d164486dbfe6c1e05f656f787bf20560ab7fcfe08bea999a7317e14fb487494` in both arms. The CUDA gate hash differs because its teacher is untrained; both gates match each other.

Selected checkpoints are finite, have the declared shapes, preserve the fixed decoder basis, and match the input manifest. TUNE selects pass11 for fixed and13 for learned; recomputed saved TUNE/HOLD prediction scores agree with reports. The fixed arm exactly reproduces the prior unified176 TUNE and HOLD scores. Paired comparisons use identical perturbation, gene, and truth arrays. No HOLD selection or cloud publication occurred.

Receipts: [paired review](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_20261004_review.json), [fixed checkpoint](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_fixed_20261004_s123464/checkpoint_review.json), [learned checkpoint](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_learned_20261004_s123464/checkpoint_review.json). Interpretation and uncertainty are in [results](LEARNED_PROXY_RESULTS.md). No blocking implementation issue remains within the reviewed experiment scope.
