"""The ``"cpp"`` backend: orthel's C++ kernels as a ``torch.library`` op.

The op ``orthel::dtt`` applies a named transform, or its transpose, along one
dimension, and its fake implementation lets ``torch.compile`` trace through it.
:func:`apply_dtt` wraps it for every kind of differentiation and batching.
"""

from __future__ import annotations

from typing import Any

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


if _dtt is not None:
    # Bound once, so type checkers know it is not None inside the functions.
    _extension = _dtt

    @torch.library.custom_op("orthel::dtt", mutates_args=())
    def dtt(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
        """Transform ``op`` (or its transpose) of ``x`` along ``dim >= 0``.

        ``x`` may have any strides; the output has the same layout when
        ``x``'s is dense (as ``torch.empty_like``), so neither is copied.
        """
        out = torch.empty_like(x)
        _extension.dtt(x, out, dim, op, transpose, torch.get_num_threads())
        return out

    @dtt.register_fake
    def _(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
        return torch.empty_like(x)

    # Contexts are typed Any: PyTorch's context type does not declare the
    # attributes saved on it.
    Gradients = tuple[torch.Tensor, None, None, None]

    def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        _, ctx.dim, ctx.op, ctx.transpose = inputs

    def _backward(ctx: Any, grad: torch.Tensor) -> Gradients:
        return dtt(grad, ctx.dim, ctx.op, not ctx.transpose), None, None, None

    dtt.register_autograd(_backward, setup_context=_setup_context)

    class _DttFunction(torch.autograd.Function):
        """``dtt`` under autograd, forward-mode AD and ``torch.func`` transforms.

        Every transform is linear: its tangent is the transform of the input's
        tangent and its gradient the transpose applied to the output's.
        """

        @staticmethod
        def forward(
            x: torch.Tensor, dim: int, op: str, transpose: bool
        ) -> torch.Tensor:
            return dtt(x, dim, op, transpose)

        @staticmethod
        def setup_context(
            ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor
        ) -> None:
            _, ctx.dim, ctx.op, ctx.transpose = inputs

        # PyTorch types these with *args, so any concrete signature is reported
        # as an incompatible override; this is PyTorch's documented pattern.

        @staticmethod
        def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
            ctx: Any, grad: torch.Tensor
        ) -> Gradients:
            grad = _DttFunction.apply(grad, ctx.dim, ctx.op, not ctx.transpose)
            return grad, None, None, None

        @staticmethod
        def jvp(  # pyright: ignore[reportIncompatibleMethodOverride]
            ctx: Any, tangent: torch.Tensor, *_: None
        ) -> torch.Tensor:
            return _DttFunction.apply(tangent, ctx.dim, ctx.op, ctx.transpose)

        @staticmethod
        def vmap(  # pyright: ignore[reportIncompatibleMethodOverride]
            info: Any,
            in_dims: tuple[int | None, ...],
            x: torch.Tensor,
            dim: int,
            op: str,
            transpose: bool,
        ) -> tuple[torch.Tensor, int | None]:
            if in_dims[0] is None:
                return _DttFunction.apply(x, dim, op, transpose), None
            # Put the batch dimension first; the transformed one moves up by one.
            x = x.movedim(in_dims[0], 0)
            return _DttFunction.apply(x, dim + 1, op, transpose), 0

    def apply_dtt(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
        """Differentiable :func:`dtt`, also under ``torch.func`` transforms."""
        return _DttFunction.apply(x, dim, op, transpose)
