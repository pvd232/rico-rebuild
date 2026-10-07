# Fresh Hopfield training, 7 October 2026

All three Hopfield seeds trained from fresh encoder weights using the current
prepared all-treated OT inputs. Separate public CLI inference reproduced each
training evaluation's TUNE and HOLD predictions exactly. Public CLI CPU scoring
reproduced every remote HOLD score.

| Seed | TUNE Pearson Δ | HOLD Pearson Δ | Selected update |
| --- | ---: | ---: | ---: |
| 123457 | 0.6510025396828003 | 0.6029312755729538 | 40 |
| 123458 | 0.6483377789314179 | 0.6037712135895118 | 40 |
| 123459 | 0.6527180537429521 | 0.6077985934874782 | 50 |
| Mean | 0.6506861241190568 | 0.6048336942166479 | — |

The three runs and separate prediction/scoring checks took 82.39 seconds on an
NVIDIA L4, excluding provisioning and input transfer. Training and stage
evaluation occupied 16.46 seconds of that interval. The remaining time includes
six separate inference processes and three CPU evaluation processes.

[results.json](results.json) records the measurements, selected retrieval
policies, checkpoint digests and comparison with the frozen scores.
[configuration.json](configuration.json) records the three training settings;
[runtime.json](runtime.json) records source commit, packages and hardware.
[records/local_retention_check.json](records/local_retention_check.json) checks
the copied checkpoint digests, exact inference arrays, scoring and frozen targets.
The [input index](input_index.json), [input checks](input_checks.json), and
[expanded local input checks](records/local_input_checks.json) identify and check
the eight unchanged prepared inputs. All three runs selected the same update and
retrieval policy as their frozen counterparts.

Fresh training differs from the frozen mean HOLD score by −3.01e-8. The freshly
trained weights and predictions differ from the frozen arrays: the largest
absolute HOLD prediction difference is 0.000397956 for seed 123457. Exact
inference equality here compares each new checkpoint with its own training
evaluation. Local Mac CPU rescoring differs from remote CPU scoring by at most
2.22e-16.

The [cloud archive](snapshot_archive.json) retains prepared inputs, all three
checkpoints, selection histories, donor memories, encoded queries, predictions,
scores, execution scripts and source-check reports. Restore it to
`/home/machina/rico-hopfield-run-20261007` to preserve the absolute paths in the
inference indices. Checkpoints and predictions also remain locally under
`artifacts/<seed>/`; binary inputs and outputs are excluded from ordinary Git
additions. The separate [input archive](input_storage.json) preserves the source
files transferred from the original west-region disk.

Capacity shortages required a reserved L4 in `us-west1-a`. Original source-disk
attachments and machine types were restored, and the CPU relay was stopped.
The task's L4 was stopped and its reservation released after saving the run;
[resources.json](resources.json) records the final state.

The [source checks](../../archive/quality/hopfield-training-20261007/REVIEW.md)
passed for active Python. Archived scans retain their previously recorded
findings. This exercise called existing numerical stage owners directly and
used the public `predict` and `evaluate` commands. It reused the current prepared
inputs, teacher reference and loss calibration. Original-source reconstruction,
control-program refitting and Viper independent confirmation remain outside this
check. Frozen model and benchmark pointers retain their existing selections.
