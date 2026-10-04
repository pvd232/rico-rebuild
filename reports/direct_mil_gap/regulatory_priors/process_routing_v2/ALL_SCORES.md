# All FIT scores

No new TUNE/HOLD outcomes were evaluated. FIT W initialization uses direct responses from all FIT identities. These scores are diagnostic fitting/sensitivity measurements.

## All 1,703 FIT identities

| Fixed-readout condition | Initialized | Three integration updates |
|---|---:|---:|
| connected | 0.435786267124 | 0.438020650587 |
| optional_disabled | 0.434158240428 | 0.435946681528 |
| softmax_fixed_readout | 0.435786319502 | 0.438020148809 |
| permuted_fixed_readout | 0.435372062951 | 0.437488769268 |

## Fixed 128 FIT monitor after integration

The same declared monitor is used for every intervention. Values are conditional on the saved integrated W/readout; each control was not separately initialized or trained. Relative influence compares each prediction with the connected sparse model.

| Intervention | FIT Pearson delta | Prediction RMS difference / reference | Maximum query difference / reference |
|---|---:|---:|---:|
| full | 0.434319601795 | 0 | 0 |
| new_field_off | 0.431263030095 | 0.0450666137 | 0.0766187757 |
| softmax_same_beta | 0.434319440699 | 3.37712554e-05 | 0.000306694681 |
| softmax_beta_1 | 0.433596852373 | 0.0115088979 | 0.0484083891 |
| permuted_entmax | 0.433815206011 | 0.0225710701 | 0.0792087466 |
| new_nonprocess_readout_off | 0.433655924700 | 0.0210282821 | 0.0766046047 |
| new_process_readout_off | 0.432226854573 | 0.0354712494 | 0.116989911 |
| relation_off/collision_engagement_unknown | 0.434320490401 | 0.0014909727 | 0.0142202722 |
| relation_off/gocam_activity_translation_unknown | 0.434319579377 | 2.9382187e-07 | 2.95148448e-06 |
| relation_off/gocam_direct_negative | 0.434319600813 | 6.3451111e-08 | 6.05578691e-07 |
| relation_off/gocam_direct_positive | 0.434319599833 | 6.26258498e-07 | 6.42153236e-06 |
| relation_off/gocam_upstream_negative | 0.434319601795 | 0 | 0 |
| relation_off/gocam_upstream_positive | 0.434319602497 | 9.86694602e-08 | 1.05569188e-06 |
| relation_off/gocam_upstream_unknown | 0.434319601795 | 0 | 0 |
| relation_off/mitochondrial_stress_engagement_unknown | 0.434301297932 | 0.00176864455 | 0.0195889845 |
| relation_off/omnipath_signaling_negative | 0.434319407734 | 7.55444171e-06 | 7.80529954e-05 |
| relation_off/omnipath_signaling_positive | 0.434318449297 | 2.03361724e-05 | 0.000129701657 |
| relation_off/product_state_to_activity_unknown | 0.433672419811 | 0.0186619516 | 0.065255262 |
| relation_off/product_to_activator | 0.432843782471 | 0.0280203838 | 0.0860695466 |
| relation_off/product_to_inhibitor | 0.433813703367 | 0.0207037795 | 0.116989911 |

Original parent FIT monitor replay: 0.429765507520. This is a 128-identity score, not the all-FIT population score.

Per-identity scores, attribution magnitudes, coverage masks and full checkpoints are in the pinned Actions artifacts listed in `github_receipt.json`.
