"""UniformGridSolver on hard Helmholtz problems, ``∇²u + k² u = f`` (shift c = k² > 0).

At high wavenumbers c lies among many eigenvalues of the Laplacian: the operator
is indefinite, its condition number is set by the nearest eigenvalue, and the
discretization error grows with the number of wavelengths (pollution).
"""

import math

import pytest
import torch
from bounds import SOLVE_FACTOR, eps, forward_tolerance, pollution_bound
from orthel.boundary import Dirichlet, Neumann, Periodic
from orthel.uniform_grid_solver import UniformGridSolver
from test_uniform_grid_solver import (
    apply_operator,
    assert_scale_invariant,
    backward_error,
    exact_bc,
    laplacian_eigenvalues,
    randn,
    random_bc,
)

pytestmark = pytest.mark.backends


def shift_in_widest_gap(shape, lengths, bc, k):
    """``c ≈ k²`` midway across the widest spectral gap within 10% of ``k²``.

    The operator is then indefinite but kept away from singular.
    """
    spectrum = laplacian_eigenvalues(UniformGridSolver(shape, lengths, bc))
    window = spectrum[(spectrum > 0.9 * k**2) & (spectrum < 1.1 * k**2)]
    i = (window[1:] - window[:-1]).argmax()
    return ((window[i] + window[i + 1]) / 2).item()


def _bc_id(bc):
    return "-".join(
        "/".join(s.kind for s in b) if isinstance(b, tuple) else b.kind for b in bc
    )


def plane_wave(kx, ky):
    """``cos(kx x + 0.3) sin(ky y + 1.1)``, which solves ``∇²u + (kx² + ky²) u = 0``."""

    def solution(x, y):
        return torch.cos(kx * x + 0.3) * torch.sin(ky * y + 1.1)

    def gradient(x, y):
        return (
            -kx * torch.sin(kx * x + 0.3) * torch.sin(ky * y + 1.1),
            ky * torch.cos(kx * x + 0.3) * torch.cos(ky * y + 1.1),
        )

    return solution, gradient


@pytest.mark.float64
@pytest.mark.parametrize(
    "bc",
    [(Dirichlet(), Dirichlet()), (Neumann(), (Dirichlet(), Neumann()))],
    ids=_bc_id,
)
def test_plane_wave_converges_at_second_order(bc, device):
    # About 8.5 wavelengths across x. The error is second order once k³h² is
    # small, and bounded by the pollution error rather than by (kh)².
    kx, ky = 41.0, 33.0
    k, lengths = math.hypot(kx, ky), (1.0, 0.75)
    solution, gradient = plane_wave(kx, ky)
    errors = []
    for n in (256, 512, 1024):
        solver = UniformGridSolver((n, 3 * n // 4), lengths, bc, shift=k**2)
        coords = solver.coords(dtype=torch.float64, device=device)
        x, y = torch.meshgrid(*coords, indexing="ij")
        u = solver(torch.zeros_like(x), exact_bc(solver, solution, gradient, device))
        errors.append((u - solution(x, y)).abs().max().item())

    rates = [math.log2(a / b) for a, b in zip(errors, errors[1:])]
    assert min(rates) > 1.9, f"rates {rates}"
    assert errors[-1] <= pollution_bound(k, solver.spacings[0], lengths[0])


INDEFINITE_BCS = [
    (Periodic(), Periodic()),
    (Dirichlet(), Dirichlet()),
    (Neumann(), Neumann()),
    (Periodic(), (Neumann(), Dirichlet())),
]


@pytest.mark.parametrize("bc", INDEFINITE_BCS, ids=_bc_id)
def test_indefinite_backward_and_forward_error(bc, dtype, device):
    # k h = 0.5: about 15 wavelengths across x, with c above hundreds of
    # eigenvalues. The solve is backward stable whatever the conditioning,
    # and its forward error is bounded by the condition number.
    shape, lengths = (192, 144), (1.0, 0.75)
    shift = shift_in_widest_gap(shape, lengths, bc, k=0.5 * shape[0] / lengths[0])
    solver = UniformGridSolver(shape, lengths, bc, shift=shift)
    spectrum = laplacian_eigenvalues(solver)
    assert spectrum[0] < shift < spectrum[-1], "the operator should be indefinite"
    generator = torch.Generator().manual_seed(30)
    expected = randn(shape, dtype, generator, device)
    values = random_bc(solver, (), dtype, generator, device)
    f = apply_operator(solver, expected, values)

    u = solver(f, values)

    eta = backward_error(solver, u, f, values)
    assert eta <= SOLVE_FACTOR * eps(dtype), f"backward error {eta:.2e}"
    tolerance = forward_tolerance(
        dtype, solver.condition_number(), expected.abs().max().item()
    )
    assert (u - expected).abs().max() <= tolerance


@pytest.mark.parametrize("power", [-40, -20, 20, 40])
@pytest.mark.parametrize(
    "bc", [(Dirichlet(), Neumann()), (Periodic(), (Neumann(), Dirichlet()))], ids=_bc_id
)
def test_scale_invariance(bc, power, dtype, device):
    # From nanometre-sized to continent-sized domains, in float32 as well.
    shape, lengths = (64, 48), (1.0, 0.75)
    shift = shift_in_widest_gap(shape, lengths, bc, k=20.0)
    assert_scale_invariant(shape, lengths, bc, shift, power, dtype, device)


@pytest.mark.parametrize(
    "bc",
    [(Periodic(), Dirichlet(), (Neumann(), Dirichlet())), (Neumann(),) * 3],
    ids=_bc_id,
)
def test_large_3d_backward_error(bc, device):
    # 128³ in float32 with k h = 0.3, where rounding error accumulates most.
    shape, lengths = (128, 128, 128), (1.0, 0.8, 1.2)
    shift = shift_in_widest_gap(shape, lengths, bc, k=0.3 * shape[0] / lengths[0])
    solver = UniformGridSolver(shape, lengths, bc, shift=shift)
    generator = torch.Generator().manual_seed(31)
    f = randn(shape, torch.float32, generator, device)
    values = random_bc(solver, (), torch.float32, generator, device)

    u = solver(f, values)

    eta = backward_error(solver, u, f, values)
    assert eta <= SOLVE_FACTOR * eps(torch.float32), f"backward error {eta:.2e}"
