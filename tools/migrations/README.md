# Historical artifact conversion

`python -m tools.migrations.hopfield_inputs` authenticates the frozen Hopfield
and MIL bundles and writes `inputs/hopfield/modern_family64/`. Run it once before
using the current Hopfield command. The destination must be new.

The output separates response data, query identities/shifts, validation truth,
canonical Family64, the gene catalog and split membership. File-byte hashes of
all sources and outputs are recorded in `migration.json`. Historical receipt
compatibility lives here. Active model stages consume the resulting declared
inputs and have no migration imports.
