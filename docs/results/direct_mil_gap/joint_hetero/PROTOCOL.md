# Joint heterogeneous response graph

Pinned parent: a0ef30197b45a083c8fcf04c95be16ad10779bf9. This is a fresh-student
graph replacement, not continuation of the small residual adapters. Teacher
123460 is frozen (farthest192 training views, all-cell normalization, reliability,
and final keys). Historical treated cells, current5-MAD controls, expanded
1703 FIT /82 TUNE /272 HOLD; all5000 genes. No ensemble or production promotion.

## Intervention

Existing response64 observations or eligible Family64-KNN16/T0.18 proxies
initialize nodes. Only unobserved nodes receive the existing learned GenePT64
projection. Query response and shared20% withheld donors are excluded at every
node in both hops and from all fallback neighbor lists. Topology and raw priors
remain fixed; response labels cannot create edges. The full reconstruction
auxiliary retains ordinary per-query FIT leave-one-out, without20% withholding,
matching the established objective. It is not approximated by minibatch ridge.

Two64D joint layers replace the old graph operator. Relation types are
Interaction112-derived top4 neighbors, six curated GRN sign/traversal types,
and symmetric binary DepMap. All existing edges and weights are reused; no
new cap or sampling is added. Each type has its own2-head attention and64x64
value projection. Neighbor attention uses saved edge weights as its prior.
Node-specific softmax weights combine only relations that have incoming edges.
The learned self path and relation mixture produce a single next node state.
Both observed and unobserved hidden states participate in these updates;
measured response seeds and retrieval values remain immutable.

AG retains its exact cached promoter features, FIT log1p standardization,
canonical protein mapping, availability and TF/target orientation. Its original
factor1+eta*available*sigmoid(z) multiplies attention AFTER within-relation
normalization. Moving it entirely into the softmax would erase singleton
effects. Eta starts0 and is projected nonnegative after Adam updates. Eta is
monitored; it is not itself bounded by the sigmoid. Missing AG remains neutral.

## Matched initialization and optimization

All four arms instantiate the same fresh student, unified C304 scorer, GenePT
projection and graph-to-student projection at a canonical seed. Shared tensors
and initial query outputs must match exactly. Graph-to-student and GenePT
projections retain the original zero initialization. This intentionally blocks
graph gradients on the first update in EVERY arm; the second-update graph,
GenePT and AG gradients must be nonzero in the AG arm.

New relation value, self, source and target matrices start as64D identities,
preserving the response coordinate scale. Attention starts with small nonzero
weights N(0,0.01/sqrt32); relation gate weights N(0,0.001/sqrt128). Both layer
self/neighbor blend parameters start at the existing0.38 neighbor fraction.
Messages are a normalized relation mixture, not an unnormalized sum whose
magnitude grows with relation count. No LayerNorm or response-vector norm
removal is introduced. Per-component hash-derived seeds inside fork_rng make
shared initialization independent of arm construction order or parameter count.
AG and no-AG graph outputs must be bitwise equal at eta0.

Arms: fresh legacy reproduction; new operator with Interaction112 alone;
new operator with all relations; all relations plus AG. Train16 epochs,
LR0.001 for1-8 and0.0003 for9-16. Original AdamW groups: graph/student1x,
metric0.3x, temperature0.1x, biological balance30x; eta1x/no decay. Clip5.
Original batch128, feature noise0.6, masks, row order and full reconstruction.
Hash all input/noise RNG streams. Last epoch only, no checkpoint or LR search.

The train/inference readout difference is explicitly fixed across every arm:
training gain1/shift ridge10000/temperature multiplier1; saved inference
gain2/shift ridge100/temperature multiplier0.975. This test changes the graph,
not calibration or the loss. Report both policies in receipts.

## Gates and diagnostics

Preflight: exact shared state and initial-query parity; constructor RNG isolation;
direct masked-KNN equivalence; poison all excluded responses and verify no
node seed changes; chunked/checkpointed forward and gradient equivalence;
AG singleton derivative; initial and second-step gradient routing; real full
FIT forward/backward runtime and peak GPU memory. Chunking changes computation
scheduling only. No architecture weakening to fit memory. Stop before training
if projected compute exceeds the documented short-sprint budget.

Log every step's gradient L2/RMS, parameter-relative norms, group fractions,
clipping and signed AG derivative. First step of each epoch logs update norms,
per-relation messages, weights, contributions, GenePT and AG magnitudes and
feature sensitivities. Fixed probes at0/1/8/16 log each loss's gradients and
retrieval-versus-alignment/reconstruction gradient cosines per parameter group.
Raw AG feature gradients describe sensitivity, not updates to AlphaGenome.
Stop on nonfinite gradients or persistent extreme gradients/AG multipliers.

Evaluate TUNE and HOLD with the saved policy. Profiles use FIT-derived response
magnitude quartiles and HGNC families; compare against the archived original
Interaction112 baseline. TUNE primary; user-authorized HOLD tie-break within
1e-5. HOLD is development evidence. First seed123460, then confirm any promising
graph candidate and its matched graph control at123461/123462. If AG provides
a meaningful independent gain, add a coverage-preserving wrong-TF diagnostic.
Replay every checkpoint in a new process, archive to Viper, and report every
arm including failures. Baseline prediction pointers remain unchanged.
