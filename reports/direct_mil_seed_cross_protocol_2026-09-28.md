# Teacher/student seed and teacher-checkpoint diagnostic

The previously observed HOLD gap is about0.0056 between two full training initializations. Both the teacher and student changed, and the FIT-only teacher selector retained epoch15 for seed123460 versus epoch30 for seed123461. This diagnostic separates those factors with a fixed 2x2x2 design.

| Factor | Values |
|---|---|
| Teacher initialization | 123460, 123461 |
| Teacher checkpoint | Epoch15, epoch30 for each initialization |
| Student/GNN initialization | 123460, 123461 for every teacher/checkpoint |

All eight student/metric trajectories use the same identity192 metric initialization, initial learned temperature0.115, FIT population, fixed upstream descriptors and graph, optimizer, data shuffle, minibatch128 and16-epoch schedule. Student LR0.001 for epochs1-8 then0.0003 for9-16; metric LR is one tenth. The student objective is unchanged: observed FIT coefficient MSE +0.2 coefficient-correlation loss + cosine alignment to the newly learned teacher +0.1 Gram-matrix proximity penalty. No joint updates are applied.

Primary comparison: all eight at student epoch16. Secondary: matched epoch8 and learning curves at4/8/12/16. No best-HOLD checkpoint selection. The previously used HOLD population remains an adaptively examined development set; this is a causal diagnostic within the fixed setup, not an untouched-test estimate or a population seed-variance estimate.

Two teacher trajectories are retrained from scratch on measured FIT responses through30 epochs, retaining fixed15 and30 checkpoints. They use the same direct reconstruction and raw-key leave-one-out retrieval objectives and common minibatch shuffle stream as the earlier fresh experiments. Student weights and metric weights start fresh for each arm. No historical predictor weights, probabilities, queries or activations supply training targets. Existing fixed biological/FIT-derived preprocessing is reused with verified hashes.

Preflight requirements: changing teacher seed leaves every student initial parameter identical; changing student seed leaves every teacher initial parameter identical; both same-seed initial states exactly equal the previously used factory; initial metric and temperature are identical across all arms; teacher parameters receive no student-phase gradients while student/metric parameters do.

Two reproduction anchors: teacher123460@15 + student123460, and teacher123461@30 + student123461. Their temperature0.115 student curves must reproduce the committed fresh_narrow run36368593524 at every saved epoch within1e-7. These historical scores are read after all training solely as verification, never supervision.

Report teacher FIT reconstruction/retrieval diagnostics, per-checkpoint student FIT coefficient loss/alignment, TUNE/HOLD, and paired effects for each factor. Explicitly assert teacher weights and key bank remain unchanged throughout student training. Replay all40 saved checkpoints in a separate process before cloud publication and individually verify cloud artifacts.

Code review: teacher factory and student factory use separate seed controls despite legacy global seeds; preflight verifies independence exactly. Teacher training and student minibatch orders are common across arms. Teacher15 and30 checkpoints come from the same uninterrupted trajectory for each seed. Optimizer state is new for each student, and all returned teacher state dictionaries are deep copies. The original score anchors distinguish a valid factorial intervention from a changed training implementation. Original frozen go-forward and other model streams remain unchanged. Ensembles are prohibited.
