"""Named error bounds for numerical tests, each from a standard error model.

References: Higham, Accuracy and Stability of Numerical Algorithms (ch. 7 for
backward error and condition numbers, ch. 24 for FFT rounding error), and
LeVeque, Finite Difference Methods for ODEs and PDEs (truncation error).
"""

import math

import torch
from orthel.eigenvalues import second_difference_eigenvalues

# Small safety factors on the leading-order bounds below.
TRANSFORM_FACTOR = 20
SOLVE_FACTOR = 10
STENCIL_FACTOR = 8


def eps(dtype):
    return torch.finfo(dtype).eps


def transform_tolerance(dtype, n):
    """Relative error of a stable fast transform: O(eps log n) (Higham ch. 24)."""
    return TRANSFORM_FACTOR * eps(dtype) * math.log2(2 * n)


def stencil_tolerance(dtype, spacings, scale):
    """Rounding in a 5-point stencil: a few eps on each term of size scale / h^2."""
    return STENCIL_FACTOR * eps(dtype) * scale * sum(1 / h**2 for h in spacings)


def operator_norm(spacings, coefficients=None, shift=0.0):
    """``‖A‖_∞`` of ``Σ a_i ∂²/∂x_i² + c`` with 3-point stencils."""
    coefficients = coefficients or (1.0,) * len(spacings)
    return sum(4 * a / h**2 for a, h in zip(coefficients, spacings)) + abs(shift)


def backward_tolerance(dtype, norm, u, f):
    """Normwise backward-error bound ``eps (‖A‖‖u‖ + ‖f‖)`` (Higham ch. 7)."""
    return (
        SOLVE_FACTOR * eps(dtype) * (norm * u.abs().max().item() + f.abs().max().item())
    )


def condition_number(
    shape, spacings, boundary_types, grid="cell", coefficients=None, shift=0.0
):
    """``‖A‖ / |λ|_min`` over the operator's nonzero eigenvalues (null mode excluded)."""
    coefficients = coefficients or (1.0,) * len(shape)
    total = torch.full((), shift, dtype=torch.float64)
    for i, (n, h, bc, a) in enumerate(
        zip(shape, spacings, boundary_types, coefficients)
    ):
        view = [1] * len(shape)
        view[i] = -1
        total = total + a * second_difference_eigenvalues(n, h, bc, grid=grid).reshape(
            view
        )
    magnitude = total.abs().flatten()
    nonzero = magnitude[magnitude > 0]
    if nonzero.numel() == 0:
        return 1.0
    return (nonzero.max() / nonzero.min()).item()


def forward_tolerance(dtype, condition, scale):
    """Forward-error bound: condition number times the backward error (Higham ch. 7)."""
    return SOLVE_FACTOR * eps(dtype) * condition * scale


def discretization_bound(k, h):
    """Second-order truncation error ``(k h)²`` for a mode of wavenumber k (LeVeque)."""
    return (k * h) ** 2


def real(device):
    """The most precise float the device has (MPS has no float64)."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64
