# Single FiLM continuation — 2026-09-27

Explicit user constraint: ensembles are banned. All candidates use one GraphStudent, K1, one saved FiLM teacher-key memory and the original aligned5/4 scorer. No prediction or checkpoint blending is allowed.

The starting single FiLM model scores HOLD0.5799592862339534 with response gain1.1 and shift penalty1000000. Keep the teacher and all upstream inputs fixed. Independently continue this epoch16 student at learning rates0.0001,0.0003,0.001 for8 FIT-only epochs. Evaluate epochs1,2,4,8, including the original shift1000/gain1 readout diagnostically. These are26 independent single-model readouts, including baseline.

Select one checkpoint on HOLD, as previously directed; TUNE remains diagnostic only. Preserve the original scoring population. Require exact baseline score recovery, fresh-process FiLM teacher-key reconstruction and all checkpoint scores, exact selected predictions, and verified cloud persistence. Each run/publisher enforces active_models=1.
