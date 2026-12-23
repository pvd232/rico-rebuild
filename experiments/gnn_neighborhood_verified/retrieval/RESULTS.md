# Direct retrieval supervision at seed 123464

The fixed epoch-16 TUNE comparison improved by 0.00018527 in mean Pearson correlation across 82 queries. E won 44 pairs. The median paired change was +0.00003105. The lead changed sign at epochs 13 and 14. The single seed gives limited evidence of reproducibility.

| Metric | U | E |
| --- | ---: | ---: |
| Adjusted Pearson | 0.668988 | 0.669173 |
| Top-16 donors among the 96 target neighbors, summed across queries | 825 | 829 |
| Probability mass on the 96 target neighbors | 59.67% | 59.49% |

For each TUNE query, intersect the two sets of top-16 donors by similarity. Summing the intersection sizes across queries gives 1,278 of 1,312 slots retained, with 52 identical sets and no ties at the cutoff. The mean total variation distance between raw retrieval distributions was 1.95%.

E used all 180 scheduled auxiliary updates. Across these steps the median ratio of the weighted auxiliary gradient norm to the reference gradient norm at the query projection was 7.22%. The region encoder limited the shared coefficient on 82 steps. This is a possible explanation for the small change in donor selection. The experiment cannot isolate the effect of that constraint.

The comparison uses saved TUNE predictions checked against the final epoch and rescored in float64. HOLD remained sealed. The result is exploratory and has no Lean certification.
