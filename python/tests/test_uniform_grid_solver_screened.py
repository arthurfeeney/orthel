"""UniformGridSolver on hard screened Poisson problems, ``∇²u + c u = f`` with c < 0.

Strong screening (|c| far above ‖∇²‖) makes the operator nearly a multiple of
the identity; weak screening on a grid without Dirichlet walls makes it nearly
singular, with a huge constant mode next to an order-one remainder.
"""

import math

import pytest
import torch
from bounds import SOLVE_FACTOR, eps, forward_tolerance, transform_tolerance
from orthel.boundary import Dirichlet, Neumann, Periodic
from orthel.uniform_grid_solver import UniformGridSolver
from test_uniform_grid_solver import (
    assert_scale_invariant,
    backward_error,
    laplacian_eigenvalues,
    randn,
    random_bc,
)

pytestmark = pytest.mark.backends


def _bc_id(bc):
    return "-".join(
        "/".join(s.kind for s in b) if isinstance(b, tuple) else b.kind for b in bc
    )


@pytest.mark.parametrize("ratio", [1e2, 1e6, 1e12])
@pytest.mark.parametrize(
    "bc", [(Dirichlet(), Neumann()), (Periodic(), (Neumann(), Dirichlet()))], ids=_bc_id
)
def test_strong_screening_approaches_source_over_shift(bc, ratio, dtype, device):
    # With zero boundary values, (L + c) u = f gives u - f/c = -L u / c exactly,
    # so ‖u - f/c‖ ≤ ‖L‖ ‖u‖ / |c|, on top of rounding.
    shape, lengths, coefficients = (64, 48), (1.0, 0.75), (1.0, 2.0)
    laplacian = UniformGridSolver(shape, lengths, bc, coefficients=coefficients)
    shift = -ratio * laplacian.norm()
    solver = UniformGridSolver(
        shape, lengths, bc, coefficients=coefficients, shift=shift
    )
    f = randn(shape, dtype, torch.Generator().manual_seed(40), device)

    u = solver(f)

    assert backward_error(solver, u, f) <= SOLVE_FACTOR * eps(dtype)
    scale = u.abs().max().item()
    tolerance = laplacian.norm() * scale / abs(shift) + forward_tolerance(
        dtype, solver.condition_number(), scale
    )
    assert (u - f / shift).abs().max() <= tolerance


@pytest.mark.parametrize(
    "bc",
    [(Neumann(), Neumann()), (Periodic(), Periodic()), (Periodic(), Neumann())],
    ids=_bc_id,
)
def test_weak_screening_splits_into_constant_and_poisson(bc, dtype, device):
    # Without Dirichlet walls, c = -sqrt(eps) λ₁ (λ₁ the smallest nonzero
    # eigenvalue) makes the operator nearly singular. The constant mode
    # decouples, mean(u) = mean(f) / c, and is huge; the rest is the Poisson
    # solution to relative O(|c| / λ₁), but rounding against the constant
    # costs about eps |mean(u)| everywhere.
    shape, lengths = (64, 48), (1.0, 0.75)
    poisson = UniformGridSolver(shape, lengths, bc)
    spectrum = laplacian_eigenvalues(poisson)
    ratio = math.sqrt(eps(dtype))
    shift = -ratio * spectrum[spectrum > 0][0].item()
    solver = UniformGridSolver(shape, lengths, bc, shift=shift)
    f = randn(shape, dtype, torch.Generator().manual_seed(41), device) + 0.5

    u = solver(f)
    u0 = poisson(f)

    mean = u.mean().item()
    expected_mean = f.cpu().double().mean().item() / shift
    rounding = transform_tolerance(dtype, f.numel()) * abs(expected_mean)
    assert abs(mean) > 1e3 * u0.abs().max().item(), "the constant mode should dominate"
    assert abs(mean - expected_mean) <= rounding

    tolerance = (
        ratio / (1 - ratio) * torch.linalg.vector_norm(u0).item()
        + rounding
        + forward_tolerance(dtype, poisson.condition_number(), u0.abs().max().item())
    )
    assert (u - mean - u0).abs().max() <= tolerance


@pytest.mark.parametrize("power", [-40, -20, 20, 40])
@pytest.mark.parametrize(
    "bc", [(Dirichlet(), Neumann()), (Periodic(), (Neumann(), Dirichlet()))], ids=_bc_id
)
def test_scale_invariance(bc, power, dtype, device):
    # From nanometre-sized to continent-sized domains, in float32 as well.
    assert_scale_invariant((64, 48), (1.0, 0.75), bc, -50.0, power, dtype, device)


@pytest.mark.parametrize(
    "bc",
    [(Periodic(), Dirichlet(), (Neumann(), Dirichlet())), (Neumann(),) * 3],
    ids=_bc_id,
)
@pytest.mark.parametrize("shift", [-1.0, -1e4])
def test_large_3d_backward_error(bc, shift, device):
    # 128³ in float32, where rounding error accumulates most, from weak to
    # strong screening (‖∇²‖ ≈ 2e5 here).
    shape, lengths = (128, 128, 128), (1.0, 0.8, 1.2)
    solver = UniformGridSolver(shape, lengths, bc, shift=shift)
    generator = torch.Generator().manual_seed(42)
    f = randn(shape, torch.float32, generator, device)
    values = random_bc(solver, (), torch.float32, generator, device)

    u = solver(f, values)

    eta = backward_error(solver, u, f, values)
    assert eta <= SOLVE_FACTOR * eps(torch.float32), f"backward error {eta:.2e}"
