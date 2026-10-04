# Final bounded readout calibration and catalog inference bundle

Use canonical seed123460 at the TUNE-selected16/32 duration from validation
run36554612243. Do not select a seed using TUNE or HOLD, ensemble seeds, retrain
the teacher/student, alter populations or replace the user-frozen baseline.

Predeclare response gains0.8,0.9,1.0,1.1,1.2 crossed with gene-shift ridge
1000,10000,100000: exactly15 combinations. Fit ridge on1427 FIT observed20D
control states and matched/global-control gene shifts, with the original
unstandardized design and unpenalized intercept. Inference uses the unchanged
predicted controls on every split. First require exact reconstruction of the
existing ridge10000 coefficients and all saved shifts. Select maximum canonical
TUNE PD; ties favor gain nearest1 then ridge nearest10000. Freeze selection and
predictions before reading new HOLD results. Do not expand a boundary winner.

Export the selected canonical graph/student as TorchScript, together with W304,
learned biological ratio/temperature, biological176, graph inputs, FIT teacher
keys and donor values, decoder, predicted20D controls, ridge coefficients and
gene/perturbation axes. The standalone runtime requires only PyTorch, NumPy and
the standard library. It recomputes predictions without response labels or
cached predictions. Verify exact FIT/TUNE/HOLD replay in a separate process,
plus every calibration score and input checksum. Publish the verified bundle.

This is inference for the pinned2057-perturbation catalog, with frozen upstream
feature/control outputs and provenance. It does not deploy a service or validate
an arbitrary-new-gene feature pipeline. Exact numerical equivalence is scoped
to the recorded L4/runtime. HOLD remains a development endpoint.
