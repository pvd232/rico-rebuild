# Response-aware cell sampling sprint

Parent: bb2b79dbf86ce2b9b1f654572888a4ed61173723. Teacher/student seed 123460 for the initial screen. All-FIT normalization and reliability, full-population targets, all-cell final teacher keys, architecture, 25/16 epochs, and calibrated readout .975/2/100 remain fixed. Reuse the verified uniform teacher from run 36626449586; freshly train only the two new teachers. No ensemble. HOLD is development.

1. Uniform rotating 192-cell views: exact existing control.
2. Farthest192: retain the largest distances from the perturbation's own mean; fixed 192-cell subset.
3. Diverse192: four within-perturbation response-magnitude rank quartiles crossed with four spherical response-direction clusters. Allocate the 192 slots as evenly as capacity permits across nonempty strata; rotate seeded permutations within strata.

Geometry uses matched-response64 with the matched control as zero, scaled by all-FIT per-axis cell SD. Direction clusters use seeded k-means++ initialization and 12 spherical updates. Four-by-four strata is a fixed exploratory setting, not a biological claim or a tuned optimum. Every view contains unique cell IDs. Bags with at most 192 cells use all cells. Unlike uniform rotation, the farthest policy intentionally omits central cells; the diversity policy guarantees eventual coverage within each stratum's sampling cycle, not necessarily within 25 epochs. Actual coverage is recorded.

Diagnostics: selected-mean displacement and cosine to the population mean; response-magnitude/dispersion ratios; directional diversity; selection-induced changes in stratum proportions; actual cell exposure; teacher cross-half agreement and reconstruction/retrieval; student gradient and parameter norms; HOLD response-magnitude and HGNC-family error profiles. Comparisons focus on perturbations with more than 192 cells when describing selection.

Review: no held-out cell access, no target or coordinate-basis refits, fixed teacher optimizer and detached full-cell key-bank refresh, unchanged student loop, full-cell replay gates. Local geometry tests pass for N=5/192/193/385/1996: deterministic views, unique IDs, correct budget and exact farthest ranking.

The positive first-seed signals were followed by matched students 123461/123462 using the same saved teachers, in run 36628492055. No additional teacher training, sampling-policy tuning or readout calibration was performed.
