# Paper figures

The plotting library is `rico.visualization`. It is independent of training,
scoring, checkpoint selection and VIPER artifact resolution. Pass already
verified values (not unverified logs), and render onto existing Matplotlib axes.
This keeps the plot composable with other panels and the data authority in VIPER.

| Function | Use |
|---|---|
| `scores` | TUNE/HOLD model and ablation comparisons, individual replicates and means |
| `paired_effects` | Per-perturbation or per-seed paired deltas, ranked against zero |
| `learning_curve` | Cell/perturbation sample efficiency or solver runtime scaling |
| `agreement` | Reference-vs-candidate values, numerical parity and agreement |
| `heatmap` | Correlation, program similarity, or signed ablation matrices |
| `paper_style` | Scoped paper typography, colors and vector-output defaults |
| `save_figure` | PDF for LaTeX, PNG for preview |

```python
from pathlib import Path

import matplotlib.pyplot as plt
from rico.visualization import paper_style, scores, save_figure

# Each list contains measured replicates from the same scoring convention.
with paper_style():
    fig, ax = plt.subplots(figsize=(5, 3))
    scores(ax, verified_scores)
    save_figure(fig, Path("paper/figures/ablation"))
```

Run the starter figure renderer from the repository root:

```sh
MPLBACKEND=Agg .venv/bin/python paper/render_figures.py
```

The two examples use compact native receipts in
`experiments/rpe1_transfer_evidence/records` and
`experiments/rpe1_nnls_benchmarks/records`. They check that the displayed
values equal the exact retained result JSON. The transfer pilot is one
matched seed; HOLD is pending and explicitly marked. NNLS plots the median
solver times from the three measured repetitions, not end-to-end runtime.

No result is imputed. Paired comparisons fail if IDs differ. Curves show the
observed min–max range, not a confidence interval; include an interval computed
by the evaluation protocol separately when making statistical claims.

The paired `hopfield_transfer_illustration.pdf` adds the verified asymmetric
Hopfield data flow to the three frozen-parent graph OFF/ON comparisons on
optimizer seed 123457. The two dashed ridge references are single matched
pilot fits, not replicated estimates. HOLD has not been scored. Source
query features are frozen, but the shared retrieval encoder is trained on
RPE1 FIT. Donor keys derive from the target dictionary; values are the
original matched RPE1 FIT response means.
