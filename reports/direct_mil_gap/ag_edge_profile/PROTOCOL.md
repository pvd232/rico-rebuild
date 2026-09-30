# AG edge profile: short matched experiment

Base: ebde2b0e03637095e41389688dd465c748741334. Fixed teacher 123460,
fresh student 123460, expanded 1703 FIT / 82 TUNE / 272 HOLD. Historical
treated population and current control QC remain unchanged. No ensemble.

Three arms share the entire joint heterogeneous graph and a 51-to-32-to-1
edge model: real AG, wrong-TF AG, and a flat binding-profile control.
The flat arm retains assay availability but sets binding coordinates to their
FIT means; nominal parameter count is equal, effective input information is not.
Wrong-TF rotates the existing 28-regulator permutation, including assay bundles,
while preserving targets, covered edge positions, topology and degree.

The 16 cached promoter bins remain separate. Log1p and per-channel, per-bin
standardization use only FIT. Bins are averaged within canonical protein and
each of three recorded assay contexts: no modification label, genetically
modified, and stably expressing. Three 16-bin profiles plus three availability
indicators form 51 inputs. These categories preserve provenance, without
claiming equivalence between individual tagging experiments.

A shared SiLU MLP produces the gate 2*sigmoid(logit), multiplying each covered
GRN edge message after neighbor attention. The gate remains effective for
singleton edges. Uncovered edges stay at 1; both traversal directions share
the same TF/target evidence. Curated signs and every non-GRN relation are fixed.
No distal intervals or new regulatory edges are added in this stage.

Named RNG initialization and a zero final edge layer give exactly neutral gates.
The graph interface retains its existing zero initialization. Thus the first
step reaches that interface, the second can reach the new output head, and
subsequent steps can reach its hidden layer. Actual gradients are logged.

Same 16-epoch optimizer, schedule, donor withholding, objective and saved readout
as the completed joint-graph run. Per-loss diagnostics run only at epochs 1/16;
training gradient norms and first-batch feature/gate statistics remain logged.
No tests, separate preflight, checkpoint replay, or remote readback pass are run,
per the user's explicit request. Artifacts and content hashes are archived.

Reference is the saved full joint-graph seed 123460, TUNE 0.6625077597087649,
HOLD 0.6188527202431726. Selection uses TUNE; HOLD is reported as development.
This is a one-seed screen, not a new three-seed mean or production promotion.
