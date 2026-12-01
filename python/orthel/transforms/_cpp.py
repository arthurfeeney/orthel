"""The ``"cpp"`` backend: orthel's C++ kernels on CPU tensors.

:func:`transform` runs the C++ kernels on a CPU tensor. The ``orthel::dtt``
op in ``_op.py`` calls it, and adds autograd and ``torch.func`` support.
"""

from __future__ import annotations

import torch

try:
    from . import _dtt
except ImportError:  # installed without the extension
    _dtt = None

AVAILABLE = _dtt is not None
DTYPES = (torch.float32, torch.float64)

# Odd lengths left after halving are summed directly in O(m^2). Above this
# size "auto" prefers the torch backend.
AUTO_MAX_DIRECT = 64

# The C++ kernel each transform runs on. dct2 and idct2 split alike, so the
# plan sizes only depend on these four families.
_KERNELS = {
    **dict.fromkeys(("dct1", "idct1"), "dct1"),
    **dict.fromkeys(("dst1", "idst1"), "dst1"),
    **dict.fromkeys(("dct2", "idct2", "dct3", "idct3"), "dct2"),
    **dict.fromkeys(("dst2", "idst2", "dst3", "idst3"), "dct2"),
    **dict.fromkeys(("dct4", "idct4", "dst4", "idst4"), "dct4"),
}


def max_direct_size(op: str, n: int) -> int:
    """Largest direct sum the C++ plan for ``op`` on ``n`` points uses.

    Mirrors the splits in ``cpp/cpu/dtt.hpp`` in plain Python, so that choosing a
    backend does not call into the extension (and ``torch.compile`` can trace
    it).
    """
    kernel = _KERNELS[op]
    if kernel in ("dct2", "dct4"):
        while n >= 2 and n % 2 == 0:
            n //= 2
        return n
    if n < 3 or n % 2 == 0:
        return n
    if kernel == "dct1":  # dct1(2m+1) -> dct1(m+1), idct2(m)
        m = (n - 1) // 2
        return max(max_direct_size("dct1", m + 1), max_direct_size("dct2", m))
    m = (n + 1) // 2  # dst1(2m-1) -> dst1(m-1), idct2(m)
    return max(max_direct_size("dst1", m - 1), max_direct_size("dct2", m))


def supports(x: torch.Tensor) -> bool:
    return x.device.type == "cpu" and x.dtype in DTYPES


def is_fast(op: str, x: torch.Tensor, dim: int) -> bool:
    return max_direct_size(op, x.shape[dim]) <= AUTO_MAX_DIRECT


def transform(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
    """Transform ``op`` (or its transpose) of the CPU tensor ``x`` along ``dim >= 0``.

    ``x`` may have any strides; the output has the same layout when ``x``'s
    is dense (as ``torch.empty_like``), so neither is copied.
    """
    if _dtt is None:
        raise RuntimeError("orthel was installed without its C++ extension")
    out = torch.empty_like(x)
    _dtt.dtt(x, out, dim, op, transpose, torch.get_num_threads())
    return out
