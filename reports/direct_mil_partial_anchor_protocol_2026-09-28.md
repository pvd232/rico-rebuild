# Partial teacher direction anchor

Hold the baseline student recipe fixed: the reconstruction head gave only a tiny mean HOLD change and late alignment decay reduced HOLD in the preceding four-arm screen. Compare full128 with partial32 teacher direction anchoring, crossing teacher seeds123460/123461 and student seeds123460/123461. Fresh teacher/student/GNN/metric weights in every trajectory; fixed biological and FIT-derived inputs remain unchanged.

The partial loss is1-cos(k_p[:32],u_p[:32]), where u is the same normalized observed FIT response SVD128 projection. This is equivalent to using normalized top32 response coordinates. It directly constrains only the first32 key coordinates. It does not enforce an energy quota on that block, so log its mean squared-norm fraction at every teacher epoch to detect suppression. The remaining96 coordinates have no direct anchor gradient, verified through the full key normalization in preflight. Reconstruction and retrieval still train the full teacher.

Use the same fading coefficient in both arms:1 through teacher epoch5, then linear to0.1 at epoch15. Teacher budget remains15. Train matched students32 epochs with the existing schedule, full-strength student alignment and no auxiliary loss. Primary student32; secondary16. No best-epoch selection, ensembles, historical predictor supervision, or joint updates.

Reuse the complete per-epoch raw/weighted loss and fixed FIT128 student-gradient logging from the preceding panel. Require full128 controls to reproduce its baseline checkpoints, teacher/key freezing, fresh initialization, and fresh-process replay of all40 predictions and loss logs. HOLD is adaptive development data; the original frozen pointer remains unchanged.

Control reproduction reports score error and float32 FIT-reference loss error separately, with fixed tolerances of1e-7 and1e-6, respectively. These bounds follow the preceding panel's numerical audit and are fixed before launch.
