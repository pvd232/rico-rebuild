# AlphaGenome context comparison: execution status

Status: BLOCKED BEFORE PAIRED TRAINING. No paired HOLD score exists.

## Approved comparison
Use the same archived 1 Mb AlphaGenome bank and the same fitted preprocessing
for both arms. Expose AG features on perturbation nodes only versus all covered
context nodes. Keep query features, graph, model initialization, supervision,
retrieval, fixed priors, controls, and gene-shift handling matched within each pair.
No prediction ensembles. The recovered production model is not modified.

## Observed source-access failure
Extraction Actions run 36168565457 (job 108182240705), source commit
41f2f30afb4442f67326667dd84236c372984e95, failed in the first raw-window smoke.
The logged cause is HTTP 401 Unauthorized from HF dataset pvd232/MANTRA at
revision f22639591e5df74df8affd9e477ca85e805fdea4. Full extraction was skipped.
The ordinary Hugging Face client on the original runner reports no configured
authentication and cannot read that repository. No authentication values were
printed, copied, or stored in this record. This is not evidence the data are absent.

## Execution boundary
Only runner mantra-rico-l4 (label rico-l4) is permitted. The second L4 is prohibited.
No replacement extraction or paired training was dispatched after the 401 check.
The paired implementation is incomplete, local-only, and not a production model.
A proposed ordered-reduction attention implementation still requires real-data
forward/backward and fresh-process numerical checks; no repair is claimed yet.
Read authentication on the original runner is required to recover the pinned bank.
The completed bank must pass its hashes and Viper publication before paired fits.
