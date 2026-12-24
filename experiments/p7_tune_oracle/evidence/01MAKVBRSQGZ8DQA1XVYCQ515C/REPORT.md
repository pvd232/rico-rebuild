# Label-informed TUNE intervention oracle

All three fits were selected independently using TUNE, then their retained TUNE intervention scores were compared query by query. The oracle chooses the largest measured score among the full model, one process field zeroed, and all process fields zeroed. The full model wins ties. These are descriptive, label-informed upper bounds within this restricted set of interventions, not attainable held-out performance and not a HOLD oracle.

| Arm | Full | One-field oracle | Including all-off | Increment incl. all-off | All-off choices |
|---|---:|---:|---:|---:|---:|
| centered | 0.677939531 | 0.679181142 | 0.680182089 | +0.002242558 | 24/82 |
| frozen | 0.678335968 | 0.678828847 | 0.679228933 | +0.000892965 | 22/82 |
| relative | 0.677328513 | 0.679125343 | 0.679125386 | +0.001796873 | 15/82 |

Per-field distributions, query choices, exact packet and gate hashes, and per-field gate/share versus full-minus-zero Pearson correlation on supported queries are in [summary.json](summary.json). Field-zero effects are interventions, not an additive decomposition; correlations are exploratory and can be misleading when contribution magnitude is near zero.

Native run: `01MAKVBRSQGZ8DQA1XVYCQ515C`. Full artifact SHA-256: `2db1756eab22cb30bfeae98966891aea1d58309a40dee52565ee359e34c94fec`.
