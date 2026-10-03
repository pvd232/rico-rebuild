# Two-L4 execution amendment — October 3, 2026

The user authorized a second instance and execution speedups at 17:53 Eastern. The numerical training source remains `777440b6441b545e7dcbd89517b764781240a8b8`, with response-only initialization, fixed response basis, no minimum response passes, TUNE plateau patience 3, meaningful PD improvement >0.0001, and a maximum of 32. HOLD remains diagnostic. No numerical precision, learning-rate schedule, objective, teacher training, input hash, or comparison rule changes are introduced by this execution amendment.

## Work allocation

`mantra-rico-l4-regular-2` in `us-east4-a` remains the coordinator. `mantra-rico-l4` in `us-east1-d` runs the fresh `S7_clean` baseline (seed 123462) independently of the choices still being made in steps 4–6. Once those decisions finish, the coordinator trains `S7_combined` while the clean arm runs or publishes remotely. The same paired comparison selects the frozen architecture. Execution order does not use the clean arm's outcomes to choose components.

After the architecture freezes, the coordinator assigns `S8_no_graph` and `S8_neither` to the second L4 and trains `S8_full` and `S8_no_process` locally (all seed 123463). Both hosts serialize their own GPU fits. Each remote assignment is immutable; a GCS generation-precondition lease and a local worker lock prevent duplicate workers/jobs. A failed assignment stops for repair rather than silently launching another copy.

Each remote arm uses the same checkout location, source commit, prepared-input hashes, PyTorch 2.14.0+cu130, NVIDIA L4, and driver 580.126.20. All ten existing full-data CUDA construction/reload/backward/objective checks passed on the second host in 70.177 seconds. Remote candidates use native VIPER publication and verified eviction. A separately verified bundle transports the per-arm receipt, predictions, native run metadata, truth-run metadata, and benchmark specification. Import checks source/configuration, allowed paths, and conflicting local evidence.

During the interval before factorial assignments, the second GPU also runs the independent native VIPER confirmation of S7_clean. Its queue worker is paused only while idle and is resumed in a finally block. A CPU receiver imports the verified confirmation result and cloud reference; postflight reuses that verified receipt. If the confirmation coordinator dies, monitoring must verify that no confirmation fit remains active before resuming the paused queue worker.

## Publication overlap

The previous controller published the accumulated report set at each comparison. The new publisher hashes reports, retains existing verified references, and uploads only changed identities. It copies changes into an immutable staging snapshot inside the repository before starting a CPU publication thread. New GPU work can overlap these report uploads. Native candidate artifacts are already published by VIPER and checked by native eviction; selected reporting copies stay local. All pending report publications are drained and verified before the controller exits and independent postflight begins.

The first asynchronous publication attempt used an out-of-repository temporary directory; VIPER correctly rejected that path. Propagation's completed receipt remained preserved. The staging directory was corrected to a repository-confined runtime directory, a real cloud publication/verification probe passed, and the controller resumed without retraining. Eight orchestration tests cover idempotent assignment, changed-only publication, verification failures, immutable asynchronous snapshots, import confinement and conflicting evidence.

## Storage and remaining work

On the second host, 26 old workspace copies were grouped into six unique SHA256 identities, uploaded and verified in ViperCloud, and only then unlinked. Per-file restore references and a cloud-verified restore index are retained under the old checkout's `storage_parallel_20261003` report. Free space increased from 11 GB to 19 GB after also installing the new checkouts and exact prepared inputs. Active numerical source, input files, and current runs were preserved.

Teacher warm-up/trajectory caching is not enabled in this tranche. Every arm still performs its declared teacher training. Reusing teacher computation would require a separately declared cache input and exact trajectory/replay validation; the current source pin remains intact. The implemented speedups are independent GPU scheduling, incremental publication, and overlapping report publication with GPU work. Architecture/Family confirmations remain required. The graph/process factorial still precedes the Family study.

The original Actions observer follows the coordinator. A separate read-only workflow shows the second worker, arm metrics, GPU state, and retained progress artifacts. The secondary worker exits once its assigned arms have been imported and preserved; instance shutdown must wait for its observer artifacts and cloud evidence.
