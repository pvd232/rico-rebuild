# Finalize the completed student auxiliary panel

Training run36399465518 (source412742e3ebf723e0ab58612a04fc44108c2f9805) completed all16 trajectories,80 checkpoints, and all per-epoch logs. It stopped during the final control-reproduction gate because the common-reference FIT objective differed by1.1920928955078125e-7, above the blanket1e-7 threshold.

The diagnostic found maximum HOLD difference2.8161608600640875e-9, TUNE difference2.3812698479730443e-9, temperature difference0, teacher-key difference0 for both seeds, and exact initial scalar-loss/backward parity. This supports numerical-scale differences; we have not identified a particular kernel as their cause.

Preserve the completed training and artifacts. The finalizer changes no model weights, optimizer states, predictions, loss logs, or training functions. It validates full panel/log completeness, repeats the diagnostic, and applies separate explicit tolerances:1e-7 to HOLD/TUNE/temperature and1e-6 to the float32 common-reference FIT objective. Both actual errors are retained in anchor_verification.json. Then replay all80 checkpoints and loss logs in a fresh process and publish only after verification. Pin original training source/run separately from finalization source/run.
