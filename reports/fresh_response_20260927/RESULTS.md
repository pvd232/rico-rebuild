# Fresh response-supervised joint screen

Every teacher, student/GNN and shared-metric weight started fresh. No historical predictor weights, keys, outputs or hidden states supplied training targets. Upstream biological/data preprocessing remained fixed.

| Arm | Best step | HOLD | TUNE |
|---|---:|---:|---:|
| raw_align | 20 | 0.567523186897 | 0.343378954818 |
| standard_align | 80 | 0.568865644800 | 0.342161112103 |
| standard_response | 20 | 0.572124083342 | 0.344124258634 |

The0.58 target was not met. The best arm, without teacher/student alignment, reached0.572124 at step20 then declined to0.552690 by step80 while FIT correlation improved. Standardized coefficient loss plus live alignment reached0.568866 at step80. These curves motivate regularization/curriculum changes, not blindly extending all arms.

All12checkpoints replayed exactly (maximum error0.0). The recomputed teacher gradient matched direct full backpropagation exactly for every parameter in all three arms. Student response loss alone produced nonzero teacher/student/metric gradients. FIT self-retrieval weights were exactlyzero.

Source89900266457baf53dc9ea59f6a6d4e674fe6c3f5; [run36367378440](https://github.com/pvd232/rico-rebuild/actions/runs/36367378440). All80cloud files verified; revision956c91602accecf4618a6d564d01af23ff3ba1ac8a24de342c8f8780f6982ddd. Data hashes, checkpoint hashes and all curves are in the adjacent JSON receipts.

Next: [fresh staged response-training protocol](../direct_mil_fresh_staged_protocol_2026-09-27.md). Same adaptively used HOLD population; no independent accuracy claim, no ensemble, original authoritative pointer unchanged.
