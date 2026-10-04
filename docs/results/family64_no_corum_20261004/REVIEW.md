# Main Family64 CORUM exclusion

Hypothesis: joint CORUM fitting and its shared output normalization may be unnecessary once the existing graph/process evidence is available. Test annotation-only supervised coordinates with all other dependencies fixed.

Main ridge input: 2057 x 6757; FIT: 1703 x 6757; target: 1703 x 64. Penalty 100000, original FIT normalization and float64 solver. Teacher, student, and proxy receive the same freshly fitted 64 coordinates. Control Family64, predictor, probabilities, shifts, response targets, basis, cell pool, Interaction112, and graph/process topology remain exact baseline values. Existing CORUM process evidence remains active.

Review: no CORUM array is loaded into the ridge design, output scaling is refitted from annotation-only predictions, identifier joins follow GeneCatalog HGNC IDs, and only FIT response coordinates supervise ridge fitting. The CUDA gate compares all other dependency fields recursively, checks all three input paths, canonical proxy similarity, inactive legacy identity poisoning, finite backward gradients, fixed basis, and strict checkpoint reload. The production trainer and same-seed recipe are reused. TUNE selects stopping/checkpoint; HOLD is evaluated afterward. Local scores/checkpoints precede cloud publication.
