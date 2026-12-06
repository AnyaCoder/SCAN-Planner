Source: https://github.com/IST-DASLab/marlin
Revision: 1f25790bdd49fba53106164a24666dade68d7c90
License: Apache-2.0, retained in LICENSE and kernel.cuh.

Local changes add group-32 scale fetches inside larger K tiles, corresponding
register selection and dispatch, and a namespace for TensorRT integration.
Original packed nibbles are reordered without requantization. Scale constants
are converted from FP32 to FP16; the complete-model comparison measures this
rounding together with the other W4A16 computation differences.
