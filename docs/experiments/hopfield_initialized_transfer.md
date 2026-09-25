# Improving the recovered model without discarding its function

The protected reference is the repaired-prior, step-1500 asymmetric Hopfield:
canonical HOLD PD 0.5711695111111512 and three-seed mean 0.5706092076082351.
This experiment does not modify or promote a default model.

## Two distinct comparisons

The scratch-initialized matched experiment is Actions run 36162331548, training
commit de28e4212194a8f59a81bb0f903ec899dd044837. It holds the recovered coefficient-
neighborhood KL, optimizer, response scaling, retrieval grid, and predicted shift
fixed while comparing eleven identity constructions over three seeds. It requires
exact re-training parity for all three incumbent checkpoints.

The function-preserving continuation is Actions run 36164871931, training commit
4e25538e24ac5d23d0b0dc03f9505b2fbc2e9c96. It loads each original checkpoint, freezes
the Hopfield weights in the main arms, and initializes the new identity readout to
zero. Thus each candidate starts at exactly the incumbent's predictions. The graph
can learn an identity refinement instead of first reconstructing the successful
identity from scratch. One unchanged donor readout follows one identity; there is
no averaging of checkpoints, separately trained predictions, or response experts.

The representation is `normalized_clean_identity + learned_identity_delta`.
The delta is upstream of the shared Hopfield encoder and affects both query and
FIT key identities. Existing response-bearing FIT key coordinates are unchanged.
The stored `identity.npz` is explicitly in the Hopfield adapter input coordinates,
not a newly normalized canonical Family64 artifact. MIL's shared input is unchanged.

This is a separate optimization intervention, not misrepresented as an isolated
replication of TxPert or as the unchanged-loss scratch comparison. It adds a FIT-
only identity-change penalty (weight 0.1) and uses a pretrained initialization.
Checkpoint zero remains eligible, so learning nothing is reported as learning
nothing. The training teacher is still coefficient-neighborhood KL, not gene MSE.
The same adaptive/fixed retrieval search is used; fixed-original-policy TUNE is
also recorded to distinguish identity changes from retrieval-policy selection.

## TxPert mechanisms actually used

The attached paper is arXiv:2505.14919v1, SHA256
b606eda1354239d8fcf5bed94a4af198d06d578c82525c1c587135dfee898bd1.
Appendix A, pages 22-24, motivates three separate mechanisms: attention within a
relation rather than equal neighbor averaging; separate-channel node-dependent
fusion (GAT-Hybrid); and unique-edge union attention with multi-hot source
provenance plus explicitly nonbiological shortcut edges (Exphormer-MG).

The matched run tests GAT-Hybrid-inspired four-layer channels and union attention
at depths two/four. The union uses per-head edge-modulated keys and edge bias.
Duplicate node pairs are not counted repeatedly. Two seeded undirected permutation
cycles add four computational neighbors per node, with separate source flags.
They are not signed regulatory relationships or a claimed exact replication of
the published expander implementation. Propagation is on the full graph before
extracting query rows, rather than four layers inside a one-hop-only neighborhood.

The continuation isolates two versus four layers, shortcuts on/off, identity seeding
on/off, graph permutation, TF features, and four-modality features. No-graph MLP
and continued-Hopfield-only controls are included. The joint variant permits a
small Hopfield learning rate; it is distinguished from the frozen-Hopfield arms.

## Finite scope and score discipline

Twelve configurations by three fixed seeds produce 36 independently evaluated
candidates: three original checkpoint replays and 33 fits, at most 120 updates
per fit. The original canonical seed remains 123457. Configuration selection is
by mean TUNE; checkpoint/policy selection is by TUNE within each fit. HOLD truth
is opened only after every candidate's checkpoint, predictions, and ranking are
saved. HOLD is repeatedly inspected developmental evidence, not an untouched test.
Every exported model receives a fresh-process replay and independent NumPy scoring.
The results, source cloud references, identities, histories and checkpoints are
published together to Viper Cloud when verification succeeds.

## AlphaGenome boundary

This continuation initially uses the already verified 2,057-row K562 cache, not a
claim that the wider context extraction has completed. All variants have matching
AG block widths; disabled values and masks are zero. The additional HF archive was
located separately: coordinate mapping permits 16,358/18,455 context genes to be
extracted from 1Mb stored windows. That is a metadata-supported extraction plan,
not proof of complete raw-chunk validation or a finished full-context matrix.
The wider source is a distinct feature version and will not silently replace inputs
in these immutable runs. AlphaGenome tracks are not labeled a signed GRN.
