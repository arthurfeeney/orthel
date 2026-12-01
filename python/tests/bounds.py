"""Named error bounds for numerical tests, each from a standard error model.

References: Higham, Accuracy and Stability of Numerical Algorithms (ch. 7 for
backward error and condition numbers, ch. 24 for FFT rounding error), and
LeVeque, Finite Difference Methods for ODEs and PDEs (truncation error).
"""

import math

import torch

# Small safety factors on the leading-order bounds below.
TRANSFORM_FACTOR = 20
SOLVE_FACTOR = 10
STENCIL_FACTOR = 8


def eps(dtype):
    return torch.finfo(dtype).eps


def transform_tolerance(dtype, n):
    """Normwise relative error of a fast transform: O(eps log n) (Higham ch. 24).
    A fast transform runs about log2(n) butterfly stages, each adding a few
    eps error, provided its twiddle factors (the cos/sin constants applied between
    stages) are accurate to about eps.
    """
    return TRANSFORM_FACTOR * eps(dtype) * math.log2(2 * n)


def stencil_tolerance(dtype, spacings, scale):
    """Rounding in a 5-point stencil: a few eps on each term of size scale / h^2."""
    return STENCIL_FACTOR * eps(dtype) * scale * sum(1 / h**2 for h in spacings)


def backward_tolerance(dtype, norm, u, f):
    """Normwise backward-error bound ``eps (‖A‖‖u‖ + ‖f‖)`` (Higham ch. 7).

    ``norm`` is ``‖A‖``, such as ``solver.norm()``.
    """
    return (
        SOLVE_FACTOR * eps(dtype) * (norm * u.abs().max().item() + f.abs().max().item())
    )


def forward_tolerance(dtype, condition, scale):
    """Forward-error bound: condition number times the backward error (Higham ch. 7).

    ``condition`` is the operator's condition number, such as
    ``solver.condition_number()``.
    """
    return SOLVE_FACTOR * eps(dtype) * condition * scale


def discretization_bound(k, h):
    """Second-order truncation error ``(k h)²`` for a mode of wavenumber k (LeVeque)."""
    return (k * h) ** 2


def pollution_bound(k, h, length):
    """Helmholtz error ``k (k h)² L``: the phase error of a second-order scheme
    accumulates over ``k L`` wavelengths (Ihlenburg and Babuška, Comput. Math.
    Appl. 1995), so ``(k h)²`` alone does not bound it at high wavenumbers.
    """
    return k * (k * h) ** 2 * length


def real(device):
    """The most precise float the device has (MPS has no float64)."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64
