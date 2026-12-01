"""Fast DCT/DST kernels without an FFT (the C++ extension built from cpp/module.cpp).

Written by hand: nanobind's generated stub types the arrays as NumPy arrays,
but orthel passes torch tensors, which the extension also accepts.
test_backend_cpp.py checks the names here against the generated stub.
"""

import torch

def dtt(
    input: torch.Tensor,
    output: torch.Tensor,
    axis: int,
    op: str,
    transpose: bool,
    nthreads: int,
) -> None:
    """Apply transform `op` (or its transpose) along `axis` into `output`."""

def max_direct_size(op: str, length: int) -> int:
    """Largest odd-size direct sum in the plan for `op` on `length` points."""

# Lines per block, which depends on the CPU's vector width.
block_float32: int
block_float64: int
