# Confirmed Hopfield models · October 7, 2026

Seeds 123457–123459 passed native Viper independent confirmation and exact
standalone TUNE/HOLD inference. These checkpoints are current in
[the model pointer](../../models/asymmetric_hopfield.json).

[Benchmark summary](../../docs/HOPFIELD_CERTIFICATION.md) gives the official
per-seed scores, scope and storage locations. [results.json](results.json)
contains the measurements; [verification.json](verification.json) records all
three confirmations. [snapshot_archive.json](snapshot_archive.json) identifies
the complete cloud archive. [resources.json](resources.json) records shutdown.

The six prepared training files and separate benchmark split/truth are listed in
[bundle.json](bundle.json). [acquisition.json](acquisition.json) links their
native download run. The completed upstream representation fits are reused.
[execution.py.txt](execution.py.txt) preserves the driver that invoked the
production stages and saved each candidate, confirmation and cloud publication.

Each `records/<seed>/` directory contains independent inference references,
per-seed verification and verified cloud publication. The selected checkpoint,
TUNE predictions, HOLD predictions and selection record live under the producing
native experiment listed in `results.json`. The cloud archive also
retains intermediate tensors, attempts, runtime and Viper store snapshots.
