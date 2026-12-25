# FIT phenotype reliability diagnostics

Native visual diagnostic: `01MANTVBM2A562GPAG11375XKZ`. Source: verified FIT-only descriptive report `01MANASZY2W4QSMGM0FS8Z2FZ3`, SHA-256 `e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231`. No original TUNE or HOLD outcomes accessed.

Four panels show the empirical distribution of split-half concordance, the median and interquartile range at equal total cell budgets, its association with seed-averaged outer-FIT scores, and descriptive donor support. The split-half calculation averages five random disjoint-half correlations within the available screen; it is not independent biological replication. The best measured donor is a target-informed descriptive quantity, not a predictor or a hard performance ceiling.

| FIT cohort | n | Median split-half correlation | Median outer-FIT Pearson-Δ | Median best measured donor |
|---|---:|---:|---:|---:|
| Published | 733 | 0.538099 | 0.641252 | 0.664299 |
| Additional | 970 | 0.094854 | 0.154617 | 0.210152 |

The 40-cell medians are 0.295955 and 0.034865; eligible cohorts contain 712 and 861 perturbations, respectively. Overall Spearman correlation between split-half concordance and outer-FIT Pearson-Δ is 0.813142.

The published SVG is editable vector artwork. PDF and PNG are the exact native diagnostic outputs; artifact hashes are recorded in [receipt.json](receipt.json). The native stage was rendered using the existing Matplotlib vector backend because Inkscape was not installed on the training CPU host. This figure was visually checked before publication.

The reusable retention-plot routine accepts matched rows from four arms: published-only, randomly selected half, reliability-ranked half, and full FIT. The two half-retention arms must have the same retained fraction but distinct labels. The figure uses inner-FIT selection and outer-FIT scores, and separately displays outer-FIT cohort means. Original TUNE/HOLD stay untouched.
