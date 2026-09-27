# Source-owned identity migration

The current production reference remains unchanged: canonical HOLD
0.5902556829332624, population historical_treated_current_controls_v1.

Source build run36354176239 verified exact baseline replay and built the agreed
clean inputs with global identifier resolution. Source Viper revision:
53f6b760e3d12032aa5ea744699fe40944a0c11ef9e1a40a89d42ed74a039ccc.

## First completed probe

Run36354635190, source a5607ad0fbddaebb98605ffb011deec8723e3b37.
The first attempt36354561102 stopped before training because PyG required the
missing psutil package; its correction changed the isolated dependency set.

| Arm | TUNE PD | HOLD PD | Query-only HOLD | FIT identity stable rank |
|---|---:|---:|---:|---:|
| Pinned reference |0.367612|0.590256|—|—|
| Unified non-graph, direct neural objective |0.314171|0.515317|0.505754|5.378|
| Unified typed graph, direct neural objective |0.277229|0.458279|0.459218|5.656|

All encoder, teacher-key and MIL prediction replay checks are exactly zero.
All published cloud files were verified. Viper revision:
fa8e26dee1b1ea6b442134eb87c043f99718d366c50fb6f4bb65ceac85a389d9.

The author Exphormer class bodies passed forward and parameter/input gradient
interface checks with zero error, using the documented native-scatter runtime
adapter. Local GAT and expander edges were retained. These results qualify the
RICO adaptation; they are not a reproduction of the full TxPert cell predictor.

The graph encoder's TUNE retrieval coefficient correlation fell from0.584651
at update20 to0.493894 at update120 while FIT correlation rose. Both final
identities had low stable rank. These observations identify overfitting under
the direct neural coefficient objective; they do not identify which single
source causes the loss. Neither arm is promoted or extended with more epochs.

## Next bounded probe

Four fixed alternatives retain the same cleaned source ownership and frozen
response/control contracts:

1. Linear fusion of non-graph attributes into the existing response64 frame.
2. The same regularized fusion with typed graph-neighbor profiles.
3. FIT response-neighbor neural fusion, then the same response64 projection.
4. The same response-neighbor objective with the actual TxPert graph operators.

The linear graph-profile arm is explicitly a regularized graph representation,
not a GNN/TxPert result. Ridge penalties scale with block width so vocabulary
size alone does not set prior weight. All consumers receive the same resulting
64-D identity; the student input layer becomes64-D and the original64-D teacher
architecture is retained. This probe jointly changes regularization and final
identity geometry, so it is not a one-factor estimate of an individual loss.
Controls, response basis, values and decoder remain fixed. No additional HOLD
results exist yet for these four arms.
