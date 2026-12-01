"""``orthel::dtt``: a transform or its transpose along one dimension, as a torch op.

The op runs orthel's C++ kernels on CPU tensors and its Metal kernels on MPS
tensors, and its fake implementation lets ``torch.compile`` trace through it.
:func:`apply_dtt` wraps it in an ``autograd.Function`` for every kind of
differentiation and batching (see .agents/extensions.md).
"""

from __future__ import annotations

from typing import Any

import torch

from . import _cpp, _metal


@torch.library.custom_op("orthel::dtt", mutates_args=())
def dtt(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
    """Transform ``op`` (or its transpose) of ``x`` along ``dim >= 0``.

    ``x`` may have any strides; the output has the same layout when ``x``'s
    is dense (as ``torch.empty_like``), so neither is copied.
    """
    if x.device.type == "mps":
        return _metal.transform(x, dim, op, transpose)
    return _cpp.transform(x, dim, op, transpose)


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
    def forward(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
        return dtt(x, dim, op, transpose)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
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
