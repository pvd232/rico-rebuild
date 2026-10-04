# Numerical domain

The [MIL package](mil/README.md) owns multiple-instance response prediction.
The [Hopfield package](hopfield/README.md) owns response retrieval through
Hopfield encoders. Their Viper plans and stages are in the sibling
[plans](../plans) and [stages](../stages) directories.

Shared modules provide canonical gene identifiers, atlas and gene panels,
control states, response targets, and graph primitives.
[matched_control_residuals.py](matched_control_residuals.py) defines expression
differences relative to transport-matched controls.
[Archived source](archive) retains superseded implementations.
