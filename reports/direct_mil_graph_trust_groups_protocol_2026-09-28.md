# Graph trust gates, grouped donors, and cell reliability diagnostics

Authorized September 28 following the ranked stack proposals. Short screen: three separate arms, two teacher seeds123460/123461, two student seeds123460/123461. Teacher15, student32 primary and16 secondary, saves0/8/16/24/32. No best-epoch selection. Current reference is fresh combined donor withholding20% plus exact decoder ridge0.01 and weight0.1. All arms retain full128 teacher anchor1 through5, fading linearly to0.1 at15, frozen thereafter; full student alignment1. No ensembles, old predictor supervision, historical parameter initialization, or joint updates.

## Trust gate

Keep the current spectral-PPI graph, fixed edge weights, observed-node clamps, student widths, and message/text transforms. Add four trainable parameters to the existing shared mixing logit. Each receiving node gets alpha= sigmoid(shared_logit + four_confidence_features dot weights), where weights initialize to zero. Features are weighted observed-neighbor coverage, normalized neighbor disagreement, receiver/message cosine mismatch, and edge-weight concentration. Features are bounded and computed only from currently available graph seeds/states. Hidden donors cannot leak through these features. This changes node mixing, not edge attention. Log gate weights and root/unknown-child gate distributions on full and masked graphs every epoch.

## Group masking

Build groups solely from the symmetrized FIT-induced top4 spectral-PPI graph. Deterministic seeded BFS groups are capped at32 nodes; no response values, labels, or evaluation scores determine group membership. Each original query minibatch is hidden as before. Fill the remaining exact20% budget by randomly ordering whole groups; truncate only the final group. Thus query membership remains identical but additional hiding is correlated along PPI neighborhoods. Guarantee at least16 surviving donors and use the same masking for retrieval, observed clamps, and all graph KNN proxies. The auxiliary readout retains its ordinary complete FIT graph, as in the adopted recipe.

Measure nearest16 KNN survival, PPI-edge co-withholding, and whole-group hiding each epoch. Preflight must demonstrate increased edge co-withholding at the matched donor budget; otherwise the intervention is invalid. This is donor regularization with fixed FIT-derived upstream features, not complete upstream cross-fitting.

## Cell diagnostics

Use the cached observed FIT bags, without changing their basis, population, or targets. For perturbations with at least8 selected cells, construct five independently randomized disjoint half-bag pairs. Measure response64 split-half reliability, within/between variation, same-perturbation key cosine distances relative to nearest other perturbations, donor-distribution KL, and changes in FIT leave-one-out retrieval correlation. Use newly trained same-run teachers. These measurements do not inspect HOLD/TUNE outcomes and are not OOS model validation. They sample within the cached selected bags, not the complete source-cell pool.

Evidence to justify teacher resampling: mean across seeds/repeats of median split-key cosine distance >0.02, or mean FIT LOO correlation drop >0.01. Evidence to justify reliability scaling: at least8/64 coordinates have split-half reliability<0.5 and these carry >25% of split noise. Report diagnostics before deciding any subsequent training experiment; do not blindly add two more regularizers.

## Verification and follow-up

The reference must reproduce the adopted recipe at score tolerance1e-7 and common FIT loss tolerance1e-6. Verify neutral gate initialization and a nonzero gate gradient on a disposable graph-active probe, with no teacher gradient. Poison hidden response seeds under both masking schemes and require no change to gated student queries. Keep original hidden donor/key poison checks. Replay every saved checkpoint, loss, decoder and inference output in a separate process. Preserve executed source, protocol, every-epoch component losses, cell diagnostics, and individually verified cloud artifacts.

A new arm qualifies for a third-teacher check at mean HOLD gain>=0.0002, at least3/4 paired wins, and worst HOLD at most0.0001 below reference. Report TUNE as well; HOLD is adaptive development data. No automatic gate/group combination. Any extension must be described explicitly rather than retroactively passing this gate.
