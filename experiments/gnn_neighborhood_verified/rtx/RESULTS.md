# G on one RTX PRO 6000 Blackwell

Seed 123465, default G, one fit at a time, December 22, 2026 (New York). The combined run stopped after 14 updates with the 32-epoch schedule unchanged. The control is the identical prefix of the saved 32-epoch run.

| Matched interval | Control | All five enabled | Speedup |
| --- | ---: | ---: | ---: |
| First epoch | 11.982 s | 10.878 s | 1.102× |
| Student updates within it | 11.433 s | 10.315 s | 1.108× |

The epoch took 9.22% less time. The control built the initial teacher in 4.901 s. The combined run restored it from the checked cache. Startup is outside both intervals and restore time was not measured separately. One pair cannot establish full-fit or fleet throughput.

The five changes sample expensive audits, skip redundant static proxies before dynamic imputation, batch logging and reduce synchronization, reuse the activity basis during gradient computation, and cache the initial teacher. The first change alone took 10.838 s for the same 14 student updates. That run stopped after 237 logged updates. Levels 2–4 were included in the combined run without separate timing. The experiment exposes 15 recipe controls and records effective rates and weighted loss contributions.

## Evidence

Run commit 21490cd1570ce5cee508e58922198f90cb950626 used the control from 6a761f0dacf6f024b318b08a4c5855cbb51d00bb. On the staged worker, G_COMMIT identifies the candidate bundle for `env/bin/python -P -m rtx.quick`. The runner checks both bundles and the prior receipt before comparing the saved prefix.

[Cross-run verification](evidence/prefix.json) passed for all 14 step records on the listed fields, the step-one gradient and update probes, initialization, teacher state and history, target, epoch record and byte-identical TUNE predictions (0.64870191). The reference has no epoch-one weight checkpoint. Later epochs and alternate recipes remain unverified. No HOLD scoring or fleet sweep occurred. See [control](evidence/reference.json) and [paired step times and cache receipts](evidence/timings.json).

## Validation and changes

Targeted Ruff and Pyrefly passed. Repository scans still fail on existing findings. Active (406 files) had 1 Ruff and 125 Pyrefly findings. Archive (53 files) had 629 Ruff and 621 Pyrefly findings. Each full scan exited 1. Reports and file lists were retained on the controller.

Through 21490cd1 the branch added 663 runtime lines, 704 harness and validation lines, 286 baseline evidence lines and 3 ignore lines relative to 7a04eb2e. Commit changes (+/−) were 2f833887 +394/0, e0520f51 +1237/83, 6a761f0d +6/4, 2dc9cbbd +108/2 and 21490cd1 +1/1.
