# F · Fixed retrieval supervision

The primary comparison is F minus E at the end of epoch 16 on the 82 TUNE queries. U provides a secondary baseline. Use seed 123464, the same graph masks, temperature, soft FIT targets, donor scorer, optimizers and 224-update schedule. No HOLD labels enter this analysis. This exploratory run uses native checks without Lean.

Only the auxiliary coefficient changes. In E, every encoder block could lower a shared coefficient to keep its auxiliary gradient within 25% of its reference norm. In F, updates 1–44 use the base loss alone. For update s from 45 through 224 add the retrieval cross-entropy multiplied by 0.01 times min(1, (s - 44) / 14). No block or conflict can lower it. Keep the base trainer's global gradient clip at 5 and log any clipping.

The fixed coefficient was chosen from E's FIT gradient norms before F training. From step 58 onward, the median of the reference-to-auxiliary norm ratios at the query projection was 0.00859. A coefficient of 0.01 would have put the two gradient norms on roughly equal footing there. The actual ratios may evolve with F. This test changes both the scale and the adaptivity of the coefficient.

Run the controller on a fresh worker using inputs/gnn_uncapped for pairing and collection. U and E remain under inputs/gnn_retrieval. After collection, run the module experiments.gnn_neighborhood_verified.compare_f from the repository root. Record paired Pearson differences, top-16 donor overlap, mass on the target 96, total variation in donor probabilities, and training diagnostics. The E branch remains available at da0c0819.
