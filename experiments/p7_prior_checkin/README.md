# P7 prior check-in

The original P74/P75/P76 trials used the same 19,442,772-byte process graph,
SHA-256 `14028f23578705c9058b37381c24b96993e2df25902d628ce467946dec7de3d3`.
The graph contains 15,805 states and 81,752 sparse intervention seeds on the
2,057 perturbation axis. Source-qualified grouping yields 4,502 groups,
ordered Reactome (2,623), CORUM (309), MitoPath (51), functional (1,422),
machinery (25), RNA (72). Its compilation was external to VIPER. The checked
record binds the exact graph, historical compiler text and trial declaration;
its native check-in verifies their bytes and graph schema, not that the
original external process ran exactly as claimed.

The retained trial points to process-prior audit
`01MAE50DX80V3DNBHEQ0XT5QKN`, audit assertion and summary hashes,
the typed assertion stream and union hashes. The historical compiler
excluded ambiguous or negated assertions and contradictory claims upstream,
deduplicated source links and required three or more distinct FIT
interventions for each new retained process. No HOLD outcomes were read.
The audit was benchmark evidence, not a training-stage dependency; the
external graph itself is now explicitly enrolled as a training biological
prior. The original source compiler is preserved as plain evidence text,
never imported or executed by the installed model.

The standard MIL source assembly already accepts a declared `process`
artifact. Use this checked graph in place of the original three-source
process artifact in the source-reference mapping, then assemble MIL inputs
as usual. The prepared manifest binds its SHA-256 and the prepared response
payload. Declare `MILTrainConfig(program_fields=6)` (fixed routing) or
`MILTrainConfig(program_fields=6, program_routing="relative")`.
The original sigmoid is explicit historical replay only.

The check-in does not rerun the large source audit or compiler, fetch remote
checkpoints, or verify historical training. The graph payload remains in
VIPER's store, not Git. No cloud publication is performed by the check-in.

The verified check-in is run `01MAKTJ4CENHHPZ4X8STDNGYQ9`, stage
`checkin_p7_process_prior`, artifact `graph` (TRAIN role). Its ordinary
VIPER pointer is [p7_process_prior.json](../../configs/inputs/p7_process_prior.json).
To select it, merge this JSON's single `process` reference into your existing
MIL original-source reference mapping, replacing only `process`. Then use
the existing reconstruct/assemble MIL source pipeline. The check-in resolved
entirely from the primary local VIPER store with foreign-local access disabled.
Other hosts require normal VIPER publication/hydration of that artifact;
this check-in deliberately did not publish it remotely.
