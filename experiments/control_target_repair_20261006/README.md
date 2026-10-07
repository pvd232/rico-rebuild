# Shared response supervision for control Family64

The separate control Family64 now learns from main Family64's all-treated OT
response target and whitening frame. PPI128, CORUM128, block penalties and the
1.4 output scale remain unchanged. The control MLP and MIL were refitted;
existing cluster targets and decoder were retained. Hopfield was unchanged.

| MIL, seed 123464 | TUNE | HOLD |
|---|---:|---:|
| Previous all-treated OT baseline | 0.6630993783 | 0.6244887105 |
| Shared response target | 0.6628857894 | 0.6243932867 |

The corrected model is the adopted baseline by user decision. TUNE selected
pass 6; training completed 8 passes. HOLD changed by −0.0000954238. These are
single-seed development measurements; no Viper execution or checkpoint replay
was performed.

[Results](results.json), [input comparison](input_comparison.json),
[configuration](sources.json), [training record](records/mil/training.json),
[artifact index](artifact_index.json), [runtime](runtime.json),
[representation comparison](../../docs/CONTROL_FAMILY64.md).

The initial assembly rejected the reused dictionary after removal of an unused
QC array changed the population file hash. Every remaining population array was
compared exactly before rebinding the dictionary's source reference. Its
numerical tensors and the completed control fit were reused. The original
response target difference reached 0.785656 in the whitened frame; the repaired
fit uses the identical `family_target` tensor as main Family64.

Full inputs remain on the L4 persistent disk at
`/home/machina/rico-treated-qc-20261006/experiments/control_target_repair_20261006/`.
Local copies retain the selected checkpoint and predictions. The numerical
source snapshot is `numerical-source.tar.gz`. [Timing scope](timing_scope.json)
distinguishes the resumed invocation from the earlier control fit.
