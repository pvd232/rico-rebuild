# Frozen balanced304 catalog inference

Run `python predict.py --split hold --out predictions.npz` on CUDA with NumPy and
the pinned PyTorch runtime. FIT predictions exclude the query donor. TUNE and
HOLD use the same inference path. The runtime computes queries, learned-metric
retrieval and decoded gene shifts; no cached output predictions or response
labels are used for inference. All input checksums are verified on load.

This bundle covers the pinned 2057 perturbations and 5000 genes. It contains
the traced graph/student, learned scorer, FIT teacher keys/donor responses,
biological176, graph tensors, predicted controls, decoder and gene-shift ridge.
Upstream control/biological models are represented by their fixed catalog
outputs and provenance. Arbitrary new perturbations require the upstream feature
service, which is outside this bundle. This is not a newly deployed service.
Canonical exact replay is verified on the recorded L4/runtime; CPU or different
CUDA/library versions are not claimed bitwise equivalent.
