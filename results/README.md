# Graph unfreezing during post-fit training

These interim comparisons cover individual seeds on previously inspected panels. Each linked JSON records the exact rational values, VIPER references and verified bundle digest. The training schedule is fixed. The final pooled estimates require all six verified batches.

R replays epoch 16. W180 replays the saved annotation encoder. G180 updates graph operators with W180 frozen. G updates graph operators with the original projection frozen. M trains the projection at the annotation output. Q trains it at the query output. J trains the projection and graph together at the query output. D splits supervision equally across both outputs. Direct STRING is present throughout. The static switch controls STRING graph messages.

## Paired changes in mean Pearson correlation

| Static STRING | Seed | Contrast | TUNE | HOLD | Selected eight | Other 264 |
|---|---|---|---:|---:|---:|---:|
| On | 123464 | G180-W180 | -0.007028 | -0.005813 | -0.061374 | -0.004130 |
| On | 123464 | G-R | -0.006501 | -0.004992 | -0.074709 | -0.002879 |
| On | 123464 | W180-R | -0.002308 | +0.002115 | +0.008347 | +0.001927 |
| On | 123464 | M-R | -0.000759 | +0.002400 | +0.003011 | +0.002382 |
| On | 123464 | Q-M | -0.001083 | -0.001139 | -0.001855 | -0.001118 |
| On | 123464 | J-Q | -0.005085 | -0.004816 | -0.069011 | -0.002871 |
| On | 123464 | D-J | -0.000286 | +0.000101 | -0.001025 | +0.000135 |
| On | 123464 | D-M | -0.006454 | -0.005854 | -0.071892 | -0.003853 |
| Off | 123464 | G180-W180 | -0.008108 | -0.005613 | -0.070923 | -0.003634 |
| Off | 123464 | W180-R | -0.002355 | +0.002561 | +0.021848 | +0.001977 |

## Verified diagnostics

| Checkpoint | Arms and exact results | VIPER run |
|---|---|---|
| both_123464 | [D, J, M](both_123464_D_J_M.json) | `01MAE1X45ZF1D4D3HEZ75F7ANJ` |
| both_123464 | [Q, M, J](both_123464_Q_M_J.json) | `01MAE1KNEKTQK31QP9TET2MC9C` |
| both_123464 | [R, W180, G180, G, M](both_123464_R_W180_G180_G_M.json) | `01MAE16DPJ2VHC69QF6WZP8RTT` |
| direct_123464 | [R, W180, G180](direct_123464_R_W180_G180.json) | `01MAE1RCRJWD4NETB0N4ARXZEP` |
