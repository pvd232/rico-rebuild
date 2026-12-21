# October 10 Hopfield reuse check

The [journal and recorded results](../../../experiments/viper_reuse_hopfield_20261010/JOURNAL.md) compare two versions of VIPER on the same three checkpoints. The runner uses the stage and storage interfaces from that experiment. To reproduce the original paths and environment use the [pinned source tree](https://github.com/pvd232/rico-rebuild/tree/671a72b8/experiments/viper_reuse_hopfield_20261010).

For new predictions use the [model commands](../../../docs/TURNKEY_MODEL_CLI.md). The parity comparison tool reads saved arrays and model states without constructing VIPER stages.
