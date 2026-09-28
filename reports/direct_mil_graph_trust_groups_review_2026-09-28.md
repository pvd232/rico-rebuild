# Pre-execution implementation review

- The baseline factory is unchanged; the gated factory moves the existing modules into a wrapper with the same state keys plus one zero-initialized four-vector. The gate adds no RNG consumption. Runtime initialization/prediction parity is required.
- The original student graph-input block initializes to zero. Therefore an initial zero gate gradient would not itself be a bug. A disposable probe activates that block with deterministic small random weights before checking gate gradients. Real training initial states are untouched.
- Gate inputs use only visible seeds/states and observed flags after exclusion. Poison tests cover random and group masks. The complete-graph auxiliary remains a separate, documented training path and is not claimed to have the episodic hidden-donor invariance.
- Group membership uses only FIT-induced PPI topology. Capped BFS can create small leftover groups; save every membership and size. Match exact hidden count, include all queries, and empirically verify edge co-withholding increases.
- Full-FIT and masked-minibatch losses describe different information regimes and are logged separately. Readout ridge/weight and student alignment are identical across arms.
- Cell splitting excludes tiny bags, reports cell-count coverage, and uses the already selected population. Correlated control-estimation errors and fixed preprocessing are not removed by split-half diagnostics; interpret their reliability as a local measure rather than end-to-end generalization.
- Historical result files are opened only after training for reference comparison. Training targets remain actual observed FIT coefficients/responses and same-run teacher keys.
- Exact reconstruction and replay use the calibrated ridge0.01. Checkpoint constructors explicitly support the gated class. Saved analytic readouts remain absent from inference.
