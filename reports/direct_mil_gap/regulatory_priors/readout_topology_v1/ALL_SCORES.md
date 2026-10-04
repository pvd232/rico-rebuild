# All scores: connected-readout topology test

All endpoints are fixed in the pre-outcome protocol. FIT here is the fixed 128-identity monitor used by the inherited evaluation policy. HOLD is development evidence.

| Arm | Endpoint | FIT PD | TUNE PD | HOLD PD |
|---|---|---:|---:|---:|
| baseline | initialized, full | 0.429765507520 | 0.663589919449 | 0.620002092137 |
| baseline | final, full | 0.432441704451 | 0.663947635828 | 0.620082071743 |
| real | initialized, full | 0.432421889266 | 0.663906177604 | 0.620332941644 |
| real | initialized, new_field_off | 0.429765507522 | 0.663589919453 | 0.620002092137 |
| real | final, full | 0.436087774015 | 0.664282878842 | 0.620002864078 |
| real | final, new_field_off | 0.432504150100 | 0.663958680037 | 0.620070764672 |
| rewired | initialized, full | 0.432761515436 | 0.663644322633 | 0.620389506175 |
| rewired | initialized, new_field_off | 0.429765507522 | 0.663589919449 | 0.620002092137 |
| rewired | final, full | 0.436193598313 | 0.663918229194 | 0.620088843341 |
| rewired | final, new_field_off | 0.432483308239 | 0.663950456940 | 0.620069458936 |

## Paired differences

Intervals resample identities, conditional on this one training seed and one constrained graph. They do not cover training/graph variability or identity dependence.

| Split | Endpoint | Contrast | Group | n | Mean delta PD | Conditional 95% interval | Positive / negative / zero |
|---|---|---|---|---:|---:|---|---|
| tune | initialized | real_minus_baseline | all | 82 | +0.000316258 | [-0.000274124, +0.000926080] | 34 / 29 / 19 |
| tune | initialized | real_minus_baseline | product_supported | 63 | +0.000327087 | [-0.000426748, +0.001121531] | 33 / 29 / 1 |
| tune | initialized | real_minus_baseline | unsupported | 19 | +0.000280353 | [+0.000000000, +0.000841060] | 1 / 0 / 18 |
| tune | initialized | rewired_minus_baseline | all | 82 | +0.000054403 | [-0.000569957, +0.000670688] | 35 / 29 / 18 |
| tune | initialized | rewired_minus_baseline | product_supported | 63 | +0.000007398 | [-0.000790763, +0.000803707] | 34 / 28 / 1 |
| tune | initialized | rewired_minus_baseline | unsupported | 19 | +0.000210262 | [-0.000000000, +0.000630787] | 1 / 1 / 17 |
| tune | initialized | real_minus_rewired | all | 82 | +0.000261855 | [-0.000117375, +0.000874167] | 35 / 29 / 18 |
| tune | initialized | real_minus_rewired | product_supported | 63 | +0.000319689 | [-0.000177889, +0.001122691] | 33 / 29 / 1 |
| tune | initialized | real_minus_rewired | unsupported | 19 | +0.000070091 | [+0.000000000, +0.000210273] | 2 / 0 / 17 |
| tune | final | real_minus_baseline | all | 82 | +0.000335243 | [-0.000392647, +0.001254085] | 42 / 40 / 0 |
| tune | final | real_minus_baseline | product_supported | 63 | +0.000363599 | [-0.000578056, +0.001547521] | 29 / 34 / 0 |
| tune | final | real_minus_baseline | unsupported | 19 | +0.000241222 | [-0.000020388, +0.000721156] | 13 / 6 / 0 |
| tune | final | rewired_minus_baseline | all | 82 | -0.000029407 | [-0.000654040, +0.000661324] | 40 / 42 / 0 |
| tune | final | rewired_minus_baseline | product_supported | 63 | -0.000091577 | [-0.000882541, +0.000789087] | 29 / 34 / 0 |
| tune | final | rewired_minus_baseline | unsupported | 19 | +0.000176736 | [-0.000041349, +0.000563828] | 11 / 8 / 0 |
| tune | final | real_minus_rewired | all | 82 | +0.000364650 | [+0.000002466, +0.000869668] | 48 / 34 / 0 |
| tune | final | real_minus_rewired | product_supported | 63 | +0.000455175 | [-0.000014548, +0.001111849] | 36 / 27 / 0 |
| tune | final | real_minus_rewired | unsupported | 19 | +0.000064485 | [+0.000003710, +0.000165183] | 12 / 7 / 0 |
| hold | initialized | real_minus_baseline | all | 272 | +0.000330850 | [+0.000031588, +0.000645418] | 105 / 82 / 85 |
| hold | initialized | real_minus_baseline | product_supported | 184 | +0.000388974 | [-0.000022535, +0.000827317] | 101 / 81 / 2 |
| hold | initialized | real_minus_baseline | unsupported | 88 | +0.000209316 | [+0.000000000, +0.000568998] | 4 / 1 / 83 |
| hold | initialized | rewired_minus_baseline | all | 272 | +0.000387414 | [+0.000071379, +0.000729964] | 110 / 71 / 91 |
| hold | initialized | rewired_minus_baseline | product_supported | 184 | +0.000468352 | [+0.000008391, +0.000959390] | 106 / 71 / 7 |
| hold | initialized | rewired_minus_baseline | unsupported | 88 | +0.000218181 | [+0.000000000, +0.000569595] | 4 / 0 / 84 |
| hold | initialized | real_minus_rewired | all | 272 | -0.000056565 | [-0.000362625, +0.000230838] | 88 / 99 / 85 |
| hold | initialized | real_minus_rewired | product_supported | 184 | -0.000079377 | [-0.000531778, +0.000335132] | 87 / 95 / 2 |
| hold | initialized | real_minus_rewired | unsupported | 88 | -0.000008865 | [-0.000032546, +0.000008256] | 1 / 4 / 83 |
| hold | final | real_minus_baseline | all | 272 | -0.000079208 | [-0.000427969, +0.000267353] | 127 / 145 / 0 |
| hold | final | real_minus_baseline | product_supported | 184 | -0.000060351 | [-0.000556322, +0.000418833] | 87 / 97 / 0 |
| hold | final | real_minus_baseline | unsupported | 88 | -0.000118635 | [-0.000440405, +0.000074714] | 40 / 48 / 0 |
| hold | final | rewired_minus_baseline | all | 272 | +0.000006772 | [-0.000385818, +0.000399028] | 134 / 138 / 0 |
| hold | final | rewired_minus_baseline | product_supported | 184 | +0.000064981 | [-0.000502871, +0.000624315] | 95 / 89 / 0 |
| hold | final | rewired_minus_baseline | unsupported | 88 | -0.000114938 | [-0.000468925, +0.000112535] | 39 / 49 / 0 |
| hold | final | real_minus_rewired | all | 272 | -0.000085979 | [-0.000391023, +0.000187325] | 131 / 141 / 0 |
| hold | final | real_minus_rewired | product_supported | 184 | -0.000125332 | [-0.000571158, +0.000285122] | 89 / 95 / 0 |
| hold | final | real_minus_rewired | unsupported | 88 | -0.000003697 | [-0.000040632, +0.000027381] | 42 / 46 / 0 |

## Prespecified enrichment

Supported-group paired advantage minus unsupported-group advantage.

| Split | Endpoint | Contrast | Enrichment | Conditional 95% interval |
|---|---|---|---:|---|
| tune | initialized | real_minus_baseline | +0.000046733 | [-0.000903835, +0.000977240] |
| tune | initialized | rewired_minus_baseline | -0.000202864 | [-0.001140022, +0.000663989] |
| tune | initialized | real_minus_rewired | +0.000249598 | [-0.000284083, +0.001077461] |
| tune | final | real_minus_baseline | +0.000122377 | [-0.000944892, +0.001404414] |
| tune | final | rewired_minus_baseline | -0.000268313 | [-0.001131187, +0.000670761] |
| tune | final | real_minus_rewired | +0.000390690 | [-0.000085488, +0.001052068] |
| hold | initialized | real_minus_baseline | +0.000179659 | [-0.000356441, +0.000690581] |
| hold | initialized | rewired_minus_baseline | +0.000250171 | [-0.000313806, +0.000791015] |
| hold | initialized | real_minus_rewired | -0.000070512 | [-0.000527331, +0.000353412] |
| hold | final | real_minus_baseline | +0.000058284 | [-0.000497564, +0.000646371] |
| hold | final | rewired_minus_baseline | +0.000179919 | [-0.000454128, +0.000833043] |
| hold | final | real_minus_rewired | -0.000121635 | [-0.000567455, +0.000286066] |

## Change during the six updates

| Split | Arm | Mean final minus initialized PD | Conditional 95% interval |
|---|---|---:|---|
| tune | baseline | +0.000357716 | [-0.000168114, +0.000922532] |
| tune | real | +0.000376701 | [-0.000396294, +0.001157684] |
| tune | rewired | +0.000273907 | [-0.000459993, +0.001000024] |
| hold | baseline | +0.000079980 | [-0.000277016, +0.000448640] |
| hold | real | -0.000330078 | [-0.000958099, +0.000243868] |
| hold | rewired | -0.000300663 | [-0.000924653, +0.000300668] |

## New-field prediction influence

RMS and maximum query RMS are fractions of the fixed FIT reference.

| Arm | Endpoint | Split | Aggregate RMS | Maximum query RMS | Active identities |
|---|---|---|---:|---:|---:|
| real | initialized | fit | 0.045489452779 | 0.076448641717 | 78 |
| real | initialized | tune | 0.055154427886 | 0.076445095241 | 62 |
| real | initialized | hold | 0.051756571978 | 0.076455146074 | 177 |
| real | final | fit | 0.044912084937 | 0.076644547284 | 77 |
| real | final | tune | 0.055330842733 | 0.076637834311 | 62 |
| real | final | hold | 0.051999606192 | 0.076648801565 | 176 |
| rewired | initialized | fit | 0.045489441603 | 0.076514251530 | 78 |
| rewired | initialized | tune | 0.055801745504 | 0.076512604952 | 62 |
| rewired | initialized | hold | 0.050503820181 | 0.076521500945 | 176 |
| rewired | final | fit | 0.045121487230 | 0.076642021537 | 79 |
| rewired | final | tune | 0.055467296392 | 0.076638303697 | 62 |
| rewired | final | hold | 0.050564832985 | 0.076648697257 | 177 |
