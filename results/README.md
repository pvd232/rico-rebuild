# Post-fit graph unfreezing · stopped early

**Training the annotation projection improved HOLD in both static STRING settings. Updating graph message operators reduced HOLD in every matched test of unfreezing.** These results describe seed 123464 on previously inspected panels. Both projection-only variants lost a small amount on TUNE. Direct STRING and dynamic imputation stayed enabled in every arm.

The sweep stopped at the user's request after 15 of 48 planned outputs. Thirteen outputs have independently verified scores. The other two are baseline replays for seed 123465 with static STRING on. The planned three-seed estimates, intervals and promotion decision remain open. No incomplete training trajectory contributed to a score.

[Archive index](archive.json) lists all 15 training receipt hashes. The eight arms with static STRING enabled for seed 123464 form one verified training export. The remaining outputs carry individual receipts from interrupted batches. The five diagnostic exports link exact VIPER metrics to Lean specifications and independent Pearson replay. The raw predictions, model deltas and verification bundles are retained privately.

## Verified means for seed 123464

| Static STRING | Arm | TUNE | HOLD | Selected eight | Other 264 |
|---|---|---:|---:|---:|---:|
| On | R | 0.670514 | 0.628113 | 0.564527 | 0.630040 |
| On | W180 | 0.668205 | 0.630229 | 0.572874 | 0.631967 |
| On | G180 | 0.661177 | 0.624415 | 0.511500 | 0.627837 |
| On | G | 0.664013 | 0.623121 | 0.489818 | 0.627161 |
| On | M | 0.669754 | 0.630513 | 0.567538 | 0.632422 |
| On | Q | 0.668672 | 0.629374 | 0.565683 | 0.631304 |
| On | J | 0.663586 | 0.624558 | 0.496672 | 0.628433 |
| On | D | 0.663300 | 0.624659 | 0.495646 | 0.628569 |
| Off | R | 0.667904 | 0.628768 | 0.541662 | 0.631408 |
| Off | W180 | 0.665549 | 0.631330 | 0.563510 | 0.633385 |
| Off | G180 | 0.657441 | 0.625717 | 0.492587 | 0.629751 |
| Off | G | 0.662259 | 0.623979 | 0.483042 | 0.628249 |
| Off | M | 0.667289 | 0.631195 | 0.550933 | 0.633627 |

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
| Off | 123464 | G-R | -0.005645 | -0.004790 | -0.058620 | -0.003158 |
| Off | 123464 | W180-R | -0.002355 | +0.002561 | +0.021848 | +0.001977 |
| Off | 123464 | M-R | -0.000614 | +0.002427 | +0.009272 | +0.002220 |

## Verified diagnostics

| Checkpoint | Arms and exact results | VIPER run |
|---|---|---|
| both_123464 | [D, J, M](both_123464_D_J_M.json) | `01MAE1X45ZF1D4D3HEZ75F7ANJ` |
| both_123464 | [Q, M, J](both_123464_Q_M_J.json) | `01MAE1KNEKTQK31QP9TET2MC9C` |
| both_123464 | [R, W180, G180, G, M](both_123464_R_W180_G180_G_M.json) | `01MAE16DPJ2VHC69QF6WZP8RTT` |
| direct_123464 | [R, G, M](direct_123464_R_G_M.json) | `01MAE237F0JH4NBPXB6BQ916CY` |
| direct_123464 | [R, W180, G180](direct_123464_R_W180_G180.json) | `01MAE1RCRJWD4NETB0N4ARXZEP` |
