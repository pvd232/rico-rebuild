# Teacher coordinate and neighborhood stabilization

The weak observed-response donor KL gives a modest mean/worst HOLD gain, but no variant produces a clean improvement for every teacher/student pairing. The stronger KL is negative. Orthogonal coordinate alignment reduces the teacher-seed gap while increasing the student-seed gap. This panel does not establish robust preservation of0.58.

| Mode | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |
|---|---:|---:|---:|---:|
| control | 0.577257951 | 0.574848931 | 0.579629847 | 0.349052926 |
| rotate | 0.577646791 | 0.575667583 | 0.579872097 | 0.348768327 |
| response_kl01 | 0.577686747 | 0.576760058 | 0.579590558 | 0.349458707 |
| response_kl1 | 0.576111278 | 0.575435245 | 0.578077587 | 0.348515094 |

| Mode | Teacher seed | Student seed | HOLD | TUNE |
|---|---|---|---:|---:|
| control | 123460 | 123460 | 0.579629847 | 0.348403435 |
| control | 123460 | 123461 | 0.578790760 | 0.349469854 |
| control | 123461 | 123460 | 0.575762266 | 0.348221020 |
| control | 123461 | 123461 | 0.574848931 | 0.350117393 |
| rotate | 123460 | 123460 | 0.576940193 | 0.348061614 |
| rotate | 123460 | 123461 | 0.579872097 | 0.349030568 |
| rotate | 123461 | 123460 | 0.575667583 | 0.348670364 |
| rotate | 123461 | 123461 | 0.578107291 | 0.349310761 |
| response_kl01 | 123460 | 123460 | 0.579590558 | 0.349023243 |
| response_kl01 | 123460 | 123461 | 0.577606315 | 0.350199866 |
| response_kl01 | 123461 | 123460 | 0.576760058 | 0.348328671 |
| response_kl01 | 123461 | 123461 | 0.576790059 | 0.350283047 |
| response_kl1 | 123460 | 123460 | 0.578077587 | 0.349050819 |
| response_kl1 | 123460 | 123461 | 0.575435245 | 0.349429024 |
| response_kl1 | 123461 | 123460 | 0.575458122 | 0.347702303 |
| response_kl1 | 123461 | 123461 | 0.575474160 | 0.347878229 |

All supervision is based on observed FIT responses. The KL target uses normalized FIT-standardized210 coefficient vectors, cosine/0.1 softmax, and self exclusion. It is not an old-model probability target. Rotation fits an orthogonal map to a common FIT-response SVD128 representation and preserves the teacher cosine matrix within1e-6.

Teacher neighborhood agreement did not improve under these KL settings: across-seed cosine-kernel correlation fell from0.9125 to0.8840 at weight0.1 and0.8301 at weight1, while top16 overlap fell from0.6518 to0.6248 and0.5640. Therefore the small score improvement under weak KL must not be called proof that it stabilized teacher neighborhoods. Rotation aligned coordinates (paired key cosine about0.861) without changing neighborhood geometry, but the student outcome remained initialization sensitive.

Every control reproduced the earlier seed_cross scores exactly. All48 saved checkpoints replayed in a fresh process with maximum key/prediction/metric error0, and all cloud artifacts were individually verified. Primary comparisons are fixed teacher15/student16; secondary student8 is in results.json. HOLD was previously used for adaptive development; no best-HOLD checkpoint selection within this panel. Original frozen pointer unchanged.

Executed source: 99d04c9b89b3e20638853a477e5faa464d1f8934. [Run36394074348](https://github.com/pvd232/rico-rebuild/actions/runs/36394074348). Cloud revision: 54aa9b4b7a3097eea705727010ad7f8d57d7d53a748a04bfc861470a4622ac0f. [Exact receipt](receipt.json).
