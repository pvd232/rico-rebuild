# Consistent two-branch perturbation identity

This is the implementation of the agreed source-owned identity migration. The
root is the pinned PPI-source candidate, canonical HOLD Pearson delta
0.5902556829332624 on historical_treated_current_controls_v1. Exact root replay
is mandatory. Source preparation run36354176239 replayed it with zero error.

## Source ownership

Non-graph: reviewed sequence/ESMC300M, all676 HGNC gene groups,2467 Pfam domains,
six ComPPI localization dimensions, and1680 Reactome pathway memberships. There
is no RNA-only vocabulary restriction, InterPro copy, GO feature block,
AlphaGenome input, biological imputation, or PPI PCA append. Global identifier
checks removed16 sequence assignments requiring the old restricted alias
rescue;18 nodes now have missing sequence masks.

Graph: globally resolved physical BioGRID/IntAct/HuRI/APID/ComPPI records,
separately typed ComplexPortal and CORUM co-complex membership, GO annotation
Jaccard, and DoRothEA/CollecTRI directed regulatory evidence. Signed evidence is
qualified by the existing producer; unresolved signs use an unsigned channel.
Curated GRN evidence is general, not measured K562-specific activity. Repeated
provider records do not become repeated graph edges or independent experiments.
Physical and GO graphs use top20 incoming neighbors with deterministic ties.
All CORUM complexes with2..200 globally mapped members are eligible; this is
not the previous128-column truncation. Sources and typed relation counts are
pinned in the source registry from preparation.

Every source is ingested once. The graph transforms the same non-graph node
feature trunk; this is an explicit shared computation, not a second ingestion
of its raw inputs. Graph topology uses all2057 known perturbations, with FIT
response supervision only. The graph-versus-nongraph contrast includes adding
graph-only information and does not isolate message passing at fixed sources.

## TxPert fidelity

Pin author commit08d82eea86746b044cf7531f4ec8c5f60e1cb73f and source
SHA256bbf96278e6d727abe29fc4a4d2c213ff41bad595269387ad4ff9f819952e9560.
Execute the actual ExphormerModel/ExphormerLayer/generator class/function
bodies. Preserve four128-D layers, two attention heads, dropout0.1, local
physical GATv2, self edges, reverse relations, expander degree3 and multihot
edge types. This is the released ExphormerMG module, not the separately
implemented earlier GAT-Hybrid approximation.

Explicit adaptations: native deterministic torch additive scatter replaces the
torch_scatter runtime dependency; learned non-graph features replace the node
ID table; batch normalization moments use FIT rows; RICO source topology and
176-D identity output replace original STRING/GO inputs and full TxPert cell
predictor. Source substitutions and the objective/interface changes mean this
is not a literal reproduction of the full paper model.

Checks run in Actions: author forward and parameter/input gradient parity for
the feature-table interface; additive scatter against an independent dense
oracle; FIT normalization unchanged when non-FIT rows change. Pure Python PyG
is installed into an experiment-specific dependency directory, leaving the shared
environment unchanged. Upstream license and source accompany publication.

## Learning and consistency

Two fixed-budget arms: nongraph and graph. Encoder seed51,120 full-batch AdamW
updates, lr0.0008, weight decay0.0001. FIT objective is standardized direct
coefficient MSE +0.2 direct row-correlation loss + standardized self-excluded
donor-retrieval MSE +0.2 retrieval row-correlation loss. Encoder retrieval uses
temperature0.1. The reconstruction head is training-only; no learned donor
value head is deployed. No responses from TUNE/HOLD supervise the encoder.

Freeze one176-D biological identity. Use precisely the same vectors for the
student, teacher's biological query and biological-similarity term. Rebuild
the raw210 teacher for10 epochs with its existing objective and FIT cell bags;
use deterministic seed123471 for its resized query input layer while retaining
the other initial teacher parameters. Retrain the existing MIL student for16
epochs, seed123460, scorerT0.2/weight4 with1427 FIT donors and self-excluded FIT
retrieval. Neither teacher nor MIL consumes old Family64/144 inputs.

Response basis, coefficient donors/targets, decoder, cluster control predictor,
ctrl19/control20 and gene shift remain frozen. The control predictor's own
previous input branch is outside this migration by explicit user instruction.

Record FIT/TUNE individual loss terms, coefficient correlations, TUNE PD,
identity rank/cosines, teacher alignment and donor statistics. Freeze prediction
hashes before opening new HOLD truth, then report every HOLD arm, including
query-only performance. Replay the encoder, identities, teacher keys and all
MIL predictions in a fresh process and publish artifact hashes to Viper.
No FIT+TUNE refitting. Coherence is a primary objective; tiny TUNE changes are
not a veto. These two arms are a bounded diagnostic, not a claimed promotion.
