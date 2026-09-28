# Fresh teacher coordinate anchoring and combined stabilization

The first stabilization panel improved mean/worst HOLD modestly with weak observed-response donor KL, while orthogonal post-training rotation reduced teacher sensitivity but increased student sensitivity. Strong KL hurt. This follow-up tests a combined intervention and a coordinate constraint during teacher learning.

| Mode | Teacher objective change | Post-training change |
|---|---|---|
| control | None | None |
| kl01_rotate | Add0.1 KL(observed-response donor probabilities || teacher donor probabilities) | Orthogonal alignment to FIT response coordinates |
| coordinate01 | Add0.1 times1-cos(teacher key, observed FIT response coordinates) | None |
| coordinate1 | Add1 times the same coordinate loss | None |

The coordinate target is a deterministic, FIT-derived representation of the actual measured response: standardize210 coefficient columns with FIT mean/std, project onto the top128 right singular vectors of that FIT matrix (signs fixed by largest-magnitude loadings), then normalize each row. This basis captures81.64% of standardized coefficient energy. No historical teacher/student predictor supplies weights, outputs, activations, logits, probability targets or coordinate targets.

The added coordinate loss is applied directly to the teacher's normalized key during its15-epoch fresh training, alongside the existing coefficient/gene reconstruction and leave-one-out retrieval losses. Unlike post-training rotation alone, this allows the teacher's encoder to organize its key coordinates around measured response directions during optimization. Whether this helps is an empirical question; an increased coordinate agreement alone is not sufficient evidence of useful stabilization.

The combined arm uses the previously tested0.1 observed-response KL and fits a single orthogonal Procrustes rotation after fresh teacher training. It preserves that teacher's key cosine geometry and does not mix or average predictions.

All four modes use both teacher seeds123460/123461 and both independent student seeds123460/123461. Eight teacher trajectories train fresh for15 epochs. Every one of16 student/GNN/metric trajectories starts fresh and trains for exactly16 epochs. Teacher/student losses, controls, shuffles, biological/preprocessing inputs, graph and schedules otherwise match the previous stability panel. Initial unified metric identity192, learned temperature0.115. No joint refinement. Save student0/8/16 for48 replayable checkpoints.

Primary endpoint: all16 fixed student16 scores. Secondary: matched student8. Report per-combination and mean/worst/best HOLD, mean TUNE, paired changes relative to the four controls, and between-teacher geometry. A reduced seed spread obtained solely by reducing the strong model's score is not treated as a useful result. These two teacher/two student seeds and the repeatedly examined HOLD population do not establish population robustness or independent test accuracy.

Preflight verifies the unchanged control forward, finite self-masked KL gradients, a nonzero teacher gradient from the coordinate objective, and cosine-geometry preservation under orthogonal rotation. Every control must exactly reproduce seed_cross at student0/8/16 within1e-7. All teacher weights/keys stay fixed during the student stage. Every saved checkpoint must replay in a fresh process and every cloud artifact must verify. No ensembles or change to the frozen go-forward pointer.
