# AlphaGenome context comparison: execution status

Status: HF ACCESS RESTORED; extraction requeued. Paired training has not started. No paired HOLD score exists.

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
The failed extraction was requeued after the successful authenticated source check below.
Paired training has not been dispatched.
The paired implementation is incomplete, local-only, and not a production model.
A proposed ordered-reduction attention implementation still requires real-data
forward/backward and fresh-process numerical checks; no repair is claimed yet.
Read authentication on the original runner was restored and verified.
The completed bank must pass its hashes and Viper publication before paired fits.

## Authenticated restart

The ordinary HF client now resolves the exact pinned revision on `mantra-rico-l4`.
A real TF-track chunk (`chip_tf/0.0.0`, 3,202,029 bytes) was downloaded and verified
against its recorded SHA256. The prepared-data SHA256 also matches the existing
context/FIT axis. No credentials were printed or copied.

Actions run **36168565457**, attempt **2**, was requeued without code changes.
The workflow still requires the original runner and publishes the completed bank
with source verification and FIT-only preprocessing. The paired model comparison
remains a separate, unfinished implementation; neither completion nor new PD is claimed.
Receipt: `provenance/alphagenome_context_recovery/authenticated_restart.json`.
