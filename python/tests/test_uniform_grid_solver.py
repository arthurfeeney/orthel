import itertools
import math

import pytest
import torch
from bounds import (
    SOLVE_FACTOR,
    backward_tolerance,
    discretization_bound,
    eps,
    forward_tolerance,
    real,
)
from orthel.boundary import Dirichlet, Neumann, Periodic, parse_bc
from orthel.eigenvalues import second_difference_eigenvalues
from orthel.uniform_grid_solver import UniformGridSolver, face_grid

pytestmark = pytest.mark.backends

AXIS_TYPES = [
    Periodic(),
    Neumann(),
    Dirichlet(),
    (Neumann(), Dirichlet()),
    (Dirichlet(), Neumann()),
]

CASES = (
    [((257,), (1.0,), (bc,)) for bc in AXIS_TYPES]
    + [((48, 37), (1.0, 1.5), bc) for bc in itertools.product(AXIS_TYPES, repeat=2)]
    + [
        ((16, 12, 20), (1.0, 1.5, 2.0), bc)
        for bc in [
            (Periodic(), (Neumann(), Dirichlet()), Dirichlet()),
            (Neumann(), Neumann(), Neumann()),
            ((Dirichlet(), Neumann()), Periodic(), Neumann()),
            (Periodic(), Periodic(), Periodic()),
        ]
    ]
)

DTYPES = [torch.float64, torch.float32]


def randn(shape, dtype, generator, device, requires_grad=False):
    """Seeded on the CPU, so every device gets the same values."""
    x = torch.randn(shape, dtype=dtype, generator=generator)
    return x.to(device).requires_grad_(requires_grad)


def _case_id(case):
    shape, _, bc = case
    axes = ["/".join(s.kind for s in b) if isinstance(b, tuple) else b.kind for b in bc]
    return f"{len(shape)}d-" + "-".join(axes)


def apply_operator(solver, u, bc=None):
    """Apply ``Σ_i a_i ∂²/∂x_i² + c`` with 3-point stencils and ghost cells.

    This is independent of the transforms used by the solver, so it serves as
    an oracle: ``f - apply_operator(u, bc)`` is the residual of
    ``A u = f - b``, where ``b`` holds the wall-value contributions.
    """
    ndim = len(solver.shape)
    pairs = solver.bc if bc is None else parse_bc(bc, ndim)
    out = solver.shift * u
    for axis in range(ndim):
        dim, n, h = u.ndim - ndim + axis, solver.shape[axis], solver.spacings[axis]
        edges = (u.narrow(dim, 0, 1), u.narrow(dim, n - 1, 1))
        ghosts = []
        for side, edge in enumerate(edges):
            kind = solver.boundary_types[axis][side]
            if kind == "periodic":
                ghosts.append(edges[1 - side])
                continue
            g = torch.as_tensor(pairs[axis][side].value, dtype=u.dtype, device=u.device)
            g = torch.broadcast_to(g, edge.squeeze(dim).shape).unsqueeze(dim)
            ghosts.append(2 * g - edge if kind == "dirichlet" else edge + h * g)
        padded = torch.cat([ghosts[0], u, ghosts[1]], dim=dim)
        a = solver.coefficients[axis]
        out = (
            out
            + a * (padded.narrow(dim, 0, n) - 2 * u + padded.narrow(dim, 2, n)) / h**2
        )
    return out


def backward_error(solver, u, f, bc=None):
    """Normwise backward error ``‖(f - b) - A u‖ / (‖A‖ ‖u‖ + ‖f - b‖)`` in the ∞-norm."""
    residual = f - apply_operator(solver, u, bc)
    if solver.shift == 0 and not any("dirichlet" in bc for bc in solver.boundary_types):
        # Without Dirichlet sides or a shift, the solver discards the mean as a uniform source.
        spatial = tuple(range(-len(solver.shape), 0))
        residual = residual - residual.mean(dim=spatial, keepdim=True)
    b = -apply_operator(solver, torch.zeros_like(u), bc)
    norm_a = sum(4 * a / h**2 for a, h in zip(solver.coefficients, solver.spacings))
    norm_a += abs(solver.shift)
    return (
        residual.abs().max() / (norm_a * u.abs().max() + (f - b).abs().max())
    ).item()


def laplacian_eigenvalues(solver):
    """Eigenvalues of ``-Σ_i a_i ∂²/∂x_i²`` (no shift), all ≥ 0, sorted."""
    ndim = len(solver.shape)
    total = torch.zeros((), dtype=torch.float64)
    for i, (n, h, a, kinds) in enumerate(
        zip(solver.shape, solver.spacings, solver.coefficients, solver.boundary_types)
    ):
        view = [1] * ndim
        view[i] = -1
        total = total + a * second_difference_eigenvalues(n, h, kinds).reshape(view)
    return (-total).flatten().sort().values


def assert_scale_invariant(shape, lengths, bc, shift, power, dtype, device):
    """Scaling lengths by ``s = 2^power``, the shift and source by ``1 / s²`` and
    Neumann values by ``1 / s`` leaves ``u`` unchanged. Powers of two scale
    every floating-point operation exactly, so ``u`` must match bitwise.
    """
    s = 2.0**power
    solver = UniformGridSolver(shape, lengths, bc, shift=shift)
    scaled = UniformGridSolver(
        shape, [s * length for length in lengths], bc, shift=shift / s**2
    )
    generator = torch.Generator().manual_seed(20)
    f = randn(shape, dtype, generator, device)
    values = random_bc(solver, (), dtype, generator, device)
    scaled_values = [
        pair
        if isinstance(pair, Periodic)
        else tuple(
            Dirichlet(side.value)
            if side.kind == "dirichlet"
            else Neumann(side.value / s)
            for side in pair
        )
        for pair in values
    ]

    u = solver(f, values)
    u_scaled = scaled(f / s**2, scaled_values)

    assert torch.isfinite(u).all()
    assert torch.equal(u_scaled, u)


def exact_bc(solver, solution, gradient, device="cpu"):
    """The solver's boundaries with the values of a 2D solution."""
    xs = solver.coords(dtype=torch.float64, device=device)
    bc = []
    for axis, sides in enumerate(solver.boundary_types):
        if sides[0] == "periodic":
            bc.append(Periodic())
            continue
        pair = []
        for side, kind in enumerate(sides):
            face = list(xs)
            face[axis] = torch.tensor(
                [0.0 if side == 0 else solver.lengths[axis]],
                dtype=torch.float64,
                device=device,
            )
            x, y = torch.meshgrid(*face, indexing="ij")
            if kind == "dirichlet":
                pair.append(Dirichlet(solution(x, y).squeeze(axis)))
            else:
                normal = (1 if side == 1 else -1) * gradient(x, y)[axis]
                pair.append(Neumann(normal.squeeze(axis)))
        bc.append(tuple(pair))
    return bc


def random_bc(solver, batch, dtype, generator, device="cpu"):
    """The solver's boundary types with random wall values."""
    types = {"dirichlet": Dirichlet, "neumann": Neumann}
    bc = []
    for axis, kinds in enumerate(solver.boundary_types):
        if kinds[0] == "periodic":
            bc.append(Periodic())
            continue
        face = solver.field_shape[:axis] + solver.field_shape[axis + 1 :]
        bc.append(
            tuple(
                types[kind](randn((*batch, *face), dtype, generator, device))
                for kind in kinds
            )
        )
    return bc


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_solve_backward_error(case, dtype, device):
    shape, lengths, bc = case
    solver = UniformGridSolver(shape, lengths, bc)
    generator = torch.Generator().manual_seed(0)
    f = randn((2, *shape), dtype, generator, device)
    boundaries = random_bc(solver, (2,), dtype, generator, device)

    u = solver(f, boundaries)

    assert u.shape == f.shape and u.dtype == dtype
    eta = backward_error(solver, u, f, boundaries)
    tolerance = 10 * torch.finfo(dtype).eps
    assert eta <= tolerance, f"backward error {eta:.2e}"


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_homogeneous_solve_backward_error(case, dtype, device):
    shape, lengths, bc = case
    solver = UniformGridSolver(shape, lengths, bc)
    f = randn(shape, dtype, torch.Generator().manual_seed(1), device)

    u = solver(f)

    eta = backward_error(solver, u, f)
    tolerance = 10 * torch.finfo(dtype).eps
    assert eta <= tolerance, f"backward error {eta:.2e}"


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_gradient_backward_error(case, dtype, device):
    # The gradient λ = ∂⟨g, u⟩/∂f should solve A λ = g with homogeneous walls.
    shape, lengths, bc = case
    solver = UniformGridSolver(shape, lengths, bc)
    generator = torch.Generator().manual_seed(2)
    f = randn((2, *shape), dtype, generator, device, requires_grad=True)
    boundaries = random_bc(solver, (2,), dtype, generator, device)
    g = randn((2, *shape), dtype, generator, device)

    (lam,) = torch.autograd.grad(solver(f, boundaries), f, g)

    eta = backward_error(solver, lam, g)
    tolerance = 10 * torch.finfo(dtype).eps
    assert eta <= tolerance, f"backward error {eta:.2e}"


def test_backward_error_detects_perturbed_solution(device):
    # Guards against a vacuous check: a small perturbation must exceed the tolerance.
    solver = UniformGridSolver(
        (48, 37), (1.0, 1.5), (Periodic(), (Dirichlet(), Neumann()))
    )
    generator = torch.Generator().manual_seed(3)
    f = randn((48, 37), real(device), generator, device)
    boundaries = random_bc(solver, (), real(device), generator, device)
    u = solver(f, boundaries)

    # A perturbation far above the tolerance, which the check must catch.
    perturbation = 1e4 * torch.finfo(real(device)).eps
    u_bad = u + perturbation * u.abs().max() * randn(
        u.shape, u.dtype, generator, device
    )

    tolerance = 10 * torch.finfo(real(device)).eps
    assert backward_error(solver, u_bad, f, boundaries) > tolerance


# (coefficients, shift) per spatial dimension count: anisotropic Poisson,
# screened Poisson and a non-resonant Helmholtz shift.
OPERATORS = {
    1: [((0.3,), 0.0), ((2.0,), -5.0), ((1.0,), 7.0)],
    2: [((0.3, 4.0), 0.0), ((2.0, 0.5), -5.0), ((1.0, 1.5), 7.0)],
    3: [((0.3, 4.0, 1.0), 0.0), ((2.0, 0.5, 1.0), -5.0), ((1.0, 1.5, 0.7), 7.0)],
}
OPERATOR_CASES = [
    (case, coefficients, shift)
    for case in CASES
    for coefficients, shift in OPERATORS[len(case[0])]
]


def _operator_case_id(operator_case):
    case, coefficients, shift = operator_case
    return f"{_case_id(case)}-a{'_'.join(map(str, coefficients))}-c{shift}"


@pytest.mark.parametrize("operator_case", OPERATOR_CASES, ids=_operator_case_id)
def test_constant_coefficient_backward_error(operator_case, dtype, device):
    (shape, lengths, bc), coefficients, shift = operator_case
    solver = UniformGridSolver(
        shape, lengths, bc, coefficients=coefficients, shift=shift
    )
    generator = torch.Generator().manual_seed(4)
    f = randn((2, *shape), dtype, generator, device, requires_grad=True)
    boundaries = random_bc(solver, (2,), dtype, generator, device)
    g = randn((2, *shape), dtype, generator, device)

    u = solver(f, boundaries)
    (lam,) = torch.autograd.grad(u, f, g)

    tolerance = 10 * torch.finfo(dtype).eps
    eta = backward_error(solver, u.detach(), f.detach(), boundaries)
    assert eta <= tolerance, f"solve backward error {eta:.2e}"
    eta = backward_error(solver, lam, g)
    assert eta <= tolerance, f"gradient backward error {eta:.2e}"


def test_negative_shift_removes_null_space(device):
    # All-Neumann with c < 0 is non-singular, so the mean of f must not be discarded.
    solver = UniformGridSolver((16, 12), 1.0, Neumann(), shift=-3.0)
    f = torch.full((16, 12), 2.0, dtype=real(device), device=device)

    u = solver(f)

    torch.testing.assert_close(u, torch.full_like(f, -2.0 / 3.0))


def test_resonant_shift_raises():
    # c equal to minus an eigenvalue makes the operator singular.
    shape, length = (8,), 1.0
    h = length / shape[0]
    shift = (2 / h * math.sin(math.pi / 8)) ** 2  # periodic mode 1
    with pytest.raises(ValueError, match="singular"):
        UniformGridSolver(shape, length, Periodic(), shift=shift)


@pytest.mark.parametrize(
    "coefficients",
    [0.0, -1.0, (1.0, 0.0), (1.0,), float("inf"), (1.0, float("nan"))],
)
def test_invalid_coefficients_raise(coefficients):
    with pytest.raises(ValueError, match="coefficients"):
        UniformGridSolver((4, 4), 1.0, Neumann(), coefficients=coefficients)


@pytest.mark.parametrize("shift", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("grid", ["cell", "node"])
def test_non_finite_shift_raises(shift, grid):
    # NaN would otherwise slip past the singularity check (every comparison
    # with NaN is False) and give an all-NaN solution.
    with pytest.raises(ValueError, match="shift must be finite"):
        UniformGridSolver((4, 4), 1.0, Neumann(), shift=shift, grid=grid)


@pytest.mark.parametrize(
    "lengths", [0.0, -1.0, (1.0, 0.0), (1.0, -2.0), float("inf"), float("nan")]
)
def test_invalid_lengths_raise(lengths):
    with pytest.raises(ValueError, match="lengths must be positive"):
        UniformGridSolver((4, 4), lengths, Neumann())


# Gradients: gradcheck and gradgradcheck compare with finite differences, which
# need float64.

SMALL_CASES = [((6,), (1.0,), (bc,)) for bc in AXIS_TYPES] + [
    ((4, 5), (1.0, 1.5), bc) for bc in itertools.product(AXIS_TYPES, repeat=2)
]
WALL_TYPES = {"dirichlet": Dirichlet, "neumann": Neumann}


SMALL_OPERATOR_CASES = [
    (case, coefficients, shift)
    for case in SMALL_CASES
    for coefficients, shift in OPERATORS[len(case[0])]
]


@pytest.mark.parametrize("operator_case", SMALL_OPERATOR_CASES, ids=_operator_case_id)
def test_norm_and_condition_number_match_dense_operator(operator_case):
    # The dense operator comes from the stencil oracle applied to the identity.
    (shape, lengths, bc), coefficients, shift = operator_case
    solver = UniformGridSolver(
        shape, lengths, bc, coefficients=coefficients, shift=shift
    )
    size = math.prod(shape)
    identity = torch.eye(size, dtype=torch.float64).reshape(size, *shape)
    zero_bc = [tuple(type(side)() for side in pair) for pair in solver.bc]
    matrix = apply_operator(solver, identity, zero_bc).reshape(size, size).T

    row_sums = matrix.abs().sum(dim=1).max().item()
    assert solver.norm() >= row_sums * (1 - 1e-12)
    if shift <= 0:
        assert solver.norm() == pytest.approx(row_sums, rel=1e-12)

    singular = torch.linalg.svdvals(matrix)
    if shift == 0 and not any("dirichlet" in b for b in solver.boundary_types):
        singular = singular[:-1]  # the null mode the solver discards
    expected = (singular[0] / singular[-1]).item()
    assert solver.condition_number() == pytest.approx(expected, rel=1e-9)


def _solve_with_values(solver):
    """The solve as a function of the source and each wall's boundary values."""

    def solve(f, *values):
        values = iter(values)
        bc = [
            Periodic()
            if kinds[0] == "periodic"
            else tuple(WALL_TYPES[kind](next(values)) for kind in kinds)
            for kinds in solver.boundary_types
        ]
        return solver(f, bc)

    return solve


@pytest.mark.float64
@pytest.mark.parametrize("case", SMALL_CASES, ids=_case_id)
def test_gradcheck(case, device):
    shape, lengths, bc = case
    solver = UniformGridSolver(shape, lengths, bc)
    generator = torch.Generator().manual_seed(9)
    f = randn((2, *shape), torch.float64, generator, device, requires_grad=True)
    values = [
        randn(
            (2, *shape[:axis], *shape[axis + 1 :]),
            torch.float64,
            generator,
            device,
            requires_grad=True,
        )
        for axis, kinds in enumerate(solver.boundary_types)
        if kinds[0] != "periodic"
        for _ in kinds
    ]
    solve = _solve_with_values(solver)

    assert torch.autograd.gradcheck(solve, (f, *values))
    assert torch.autograd.gradgradcheck(solve, (f, *values))


# Non-finite values propagate (numerics.md): never an exception or a silently
# finite result, and other batch entries are unaffected.


def _has_wall(case):
    return any(not isinstance(b, Periodic) for b in case[2])


# A boundary value can only be non-finite where there is a wall.
NON_FINITE_CASES = [
    pytest.param(case, where, id=f"{_case_id(case)}-{where}")
    for case in [c for c in CASES if len(c[0]) == 2][::4]
    for where in ("source", "boundary")
    if where == "source" or _has_wall(case)
]


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize(("case", "where"), NON_FINITE_CASES)
def test_non_finite_values_propagate(case, where, value, device):
    shape, lengths, bc = case
    solver = UniformGridSolver(shape, lengths, bc)
    generator = torch.Generator().manual_seed(10)
    f = randn((2, *shape), torch.float32, generator, device)
    boundaries = random_bc(solver, (2,), torch.float32, generator, device)
    if where == "source":
        f[0, shape[0] // 2, shape[1] // 2] = value
    else:
        walls = [b for b in boundaries if not isinstance(b, Periodic)]
        walls[0][0].value[0, 0] = value

    u = solver(f, boundaries)

    assert not torch.isfinite(u[0]).all()
    assert torch.isfinite(u[1]).all()


# Adversarial inputs (numerics.md). A backward-stable solve keeps the backward
# error near eps even where the forward error is large (Higham, Accuracy and
# Stability of Numerical Algorithms, ch. 7).


def _near_resonant(shape, lengths):
    # A Helmholtz shift 1e-6 (relative) away from minus an eigenvalue: the
    # operator is nearly singular, with condition number ~1e6.
    h = lengths[0] / shape[0]
    eigenvalue = second_difference_eigenvalues(shape[0], h, ("periodic",) * 2)[1]
    return {"bc": Periodic(), "shift": -eigenvalue.item() * (1 - 1e-6)}


ADVERSARIAL = {
    "near-resonant": _near_resonant,
    # Strong anisotropy: coefficients and spacings differing by orders of
    # magnitude.
    "anisotropic": lambda shape, lengths: {
        "bc": (Dirichlet(), Neumann()),
        "coefficients": (1e-3, 1e3),
        "lengths": (lengths[0], 100 * lengths[1]),
    },
    "nyquist-source": lambda shape, lengths: {"bc": Neumann(), "source": "nyquist"},
    "delta-source": lambda shape, lengths: {"bc": Dirichlet(), "source": "delta"},
    "step-source": lambda shape, lengths: {
        "bc": (Periodic(), Dirichlet()),
        "source": "step",
    },
    # Large boundary values next to an order-1 source: cancellation when they
    # are lifted into the right-hand side.
    "scaled-boundary": lambda shape, lengths: {
        "bc": (Dirichlet(), Neumann()),
        "boundary_scale": 1e8,
    },
}


def _source(kind, shape, dtype, generator, device):
    if kind == "nyquist":  # (-1)^(i+j): the highest-frequency mode
        i = torch.arange(shape[0])[:, None] + torch.arange(shape[1])[None, :]
        return (1.0 - 2.0 * (i % 2)).to(dtype=dtype, device=device)
    if kind == "delta":
        f = torch.zeros(shape, dtype=dtype, device=device)
        f[shape[0] // 3, shape[1] // 2] = 1.0
        return f
    if kind == "step":  # a discontinuity across the domain
        f = torch.ones(shape, dtype=dtype)
        f[:, : shape[1] // 2] = -1.0
        return f.to(device)
    return randn(shape, dtype, generator, device)


@pytest.mark.parametrize("name", ADVERSARIAL)
def test_adversarial_backward_error(name, dtype, device):
    shape, lengths = (48, 37), (1.0, 1.5)
    spec = ADVERSARIAL[name](shape, lengths)
    solver = UniformGridSolver(
        shape,
        spec.get("lengths", lengths),
        spec["bc"],
        coefficients=spec.get("coefficients", 1.0),
        shift=spec.get("shift", 0.0),
    )
    generator = torch.Generator().manual_seed(11)
    f = _source(spec.get("source"), shape, dtype, generator, device)
    boundaries = random_bc(solver, (), dtype, generator, device)
    scale = spec.get("boundary_scale", 1.0)
    boundaries = [
        b if isinstance(b, Periodic) else tuple(type(s)(scale * s.value) for s in b)
        for b in boundaries
    ]

    u = solver(f, boundaries)

    eta = backward_error(solver, u, f, boundaries)
    tolerance = 10 * torch.finfo(dtype).eps
    assert eta <= tolerance, f"backward error {eta:.2e}"


@pytest.mark.parametrize(
    "bc", [Neumann(), (Dirichlet(), Periodic())], ids=["neumann", "dirichlet-periodic"]
)
def test_float32_backward_error_on_a_large_grid(bc, device):
    # float32 on a large grid, where rounding error accumulates most.
    solver = UniformGridSolver((512, 384), (1.0, 0.75), bc)
    generator = torch.Generator().manual_seed(12)
    f = randn((512, 384), torch.float32, generator, device)

    u = solver(f)

    eta = backward_error(solver, u, f)
    tolerance = 10 * torch.finfo(torch.float32).eps
    assert eta <= tolerance, f"backward error {eta:.2e}"


# Node grids (grid="node"): unknowns at cell corners.

# (shape, lengths, bc, coefficients, shift). Covers every (low, high) wall pair,
# periodic axes, 1D and 3D, unequal coefficients and a screening shift.
NODE_CASES = {
    "dd_dd": ((6, 7), (1.2, 1.5), (Dirichlet(1.0), Dirichlet(-0.5)), 1.0, 0.0),
    "nn_nn": ((6, 7), (1.2, 1.5), (Neumann(), Neumann()), 1.0, 0.0),
    "nd_dn": (
        (6, 7),
        (1.2, 1.5),
        ((Neumann(0.5), Dirichlet(2.0)), (Dirichlet(-1.0), Neumann(0.25))),
        (1.0, 2.5),
        0.0,
    ),
    "periodic_nn": ((6, 8), (1.2, 1.5), (Periodic(), Neumann(0.75)), 1.0, -3.0),
    "periodic": ((6, 8), (1.2, 1.5), Periodic(), 1.0, 0.0),
    "1d_dn": ((9,), 2.0, ((Dirichlet(1.5), Neumann(-2.0)),), 1.0, 0.0),
    "3d_mixed": (
        (3, 4, 5),
        (1.0, 1.1, 1.3),
        (Neumann(), Periodic(), (Dirichlet(0.5), Neumann())),
        (1.0, 0.5, 2.0),
        0.0,
    ),
}


def _random(shape, dtype, seed=0, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(shape, dtype=torch.float64, generator=generator)
        .to(dtype)
        .to(device)
    )


def _make(name, **kwargs):
    shape, lengths, bc, coefficients, shift = NODE_CASES[name]
    return UniformGridSolver(
        shape,
        lengths,
        bc,
        coefficients=coefficients,
        shift=shift,
        grid="node",
        **kwargs,
    )


def node_residual(solver, u, f):
    """Independent node stencil: ``A u - f`` on the unknown nodes.

    Also returns the largest error in the Dirichlet wall nodes, skipping
    corners, which take the later axis's value. Neumann wall nodes use the
    ghost ``u_1 + 2 h q`` (outward ``q``); periodic axes wrap. Boundary values
    broadcast to the face as in the solver.
    """
    ndim = len(solver.shape)
    dims = [u.ndim - ndim + i for i in range(ndim)]
    au = solver.shift * u
    keep = [slice(None)] * u.ndim
    wall_error = torch.zeros((), dtype=u.dtype, device=u.device)
    for axis, dim in enumerate(dims):
        h, a = solver.spacings[axis], solver.coefficients[axis]
        n = u.shape[dim]
        low, high = solver.bc[axis]
        if low.kind == "periodic":
            au = au + a * (u.roll(1, dim) - 2 * u + u.roll(-1, dim)) / h**2
            continue
        face = u.shape[:dim] + u.shape[dim + 1 :]
        ghosts = []
        for side, boundary in ((0, low), (1, high)):
            value = torch.as_tensor(boundary.value, dtype=u.dtype, device=u.device)
            value = torch.broadcast_to(value, face).unsqueeze(dim)
            edge = u.narrow(dim, 0 if side == 0 else n - 1, 1)
            if boundary.kind == "neumann":
                ghosts.append(
                    u.narrow(dim, 1 if side == 0 else n - 2, 1) + 2 * h * value
                )
                continue
            ghosts.append(torch.zeros_like(edge))  # not an unknown
            index = [slice(None)] * u.ndim
            for later in range(axis + 1, ndim):
                lo, hi = solver.bc[later]
                index[dims[later]] = slice(
                    1 if lo.kind == "dirichlet" else 0,
                    -1 if hi.kind == "dirichlet" else None,
                )
            error = (edge - value)[tuple(index)]
            if error.numel():
                wall_error = torch.maximum(wall_error, error.abs().max())
        lower = torch.cat([ghosts[0], u.narrow(dim, 0, n - 1)], dim)
        upper = torch.cat([u.narrow(dim, 1, n - 1), ghosts[1]], dim)
        au = au + a * (lower - 2 * u + upper) / h**2
        keep[dim] = slice(
            1 if low.kind == "dirichlet" else 0,
            n - 1 if high.kind == "dirichlet" else n,
        )
    return (au - f)[tuple(keep)], wall_error


def _singular(solver):
    return solver.shift == 0 and not any(
        "dirichlet" in b for b in solver.boundary_types
    )


@pytest.mark.parametrize("name", NODE_CASES)
def test_solution_satisfies_node_stencil(name, dtype, device):
    solver = _make(name)
    f = _random((2, *solver.field_shape), dtype, device=device)
    if _singular(solver):
        # Pure Neumann/periodic: use a compatible f = A u (every node is unknown).
        f = node_residual(
            solver, _random(f.shape, dtype, 1, device=device), torch.zeros_like(f)
        )[0]

    u = solver(f)

    residual, wall_error = node_residual(solver, u, f)
    assert u.shape == f.shape and u.dtype == dtype
    norm = solver.norm()
    assert residual.abs().max() <= backward_tolerance(dtype, norm, u, f)
    assert wall_error <= 10 * torch.finfo(dtype).eps


def test_tensor_boundary_values_and_batch(device):
    # Values vary along the wall and, for q, across the batch.
    g = torch.linspace(
        -1.0, 1.0, 8, dtype=real(device), device=device
    )  # along the x nodes
    q = _random((2, 6), real(device), 3, device=device)  # (batch, y nodes)
    bc = ((Dirichlet(g), Dirichlet(0.5)), (Neumann(q), Neumann()))
    solver = UniformGridSolver((5, 7), (1.0, 1.4), bc, grid="node")
    f = _random((2, 6, 8), real(device), device=device)

    u = solver(f)

    residual, wall_error = node_residual(solver, u, f)
    norm = solver.norm()
    assert residual.abs().max() <= backward_tolerance(real(device), norm, u, f)
    assert wall_error == 0
    torch.testing.assert_close(u[:, 0], g.expand(2, -1))


@pytest.mark.parametrize("name", ["nn_nn", "periodic"])
def test_null_space_gives_solution_up_to_constant(name, device):
    solver = _make(name)
    u = _random((2, *solver.field_shape), real(device), device=device)
    f = node_residual(solver, u, torch.zeros_like(u))[0]  # A u

    recovered = solver(f)

    offset = recovered - u
    offset = offset - offset.mean(dim=(-2, -1), keepdim=True)
    tolerance = forward_tolerance(
        real(device), solver.condition_number(), u.abs().max().item()
    )
    assert offset.abs().max() <= tolerance


@pytest.mark.float64
@pytest.mark.parametrize(
    "bc",
    [
        (Dirichlet(), Dirichlet()),
        (Neumann(), Dirichlet()),
        ((Dirichlet(), Neumann()), Periodic()),
    ],
    ids=["dd", "nd", "dn_periodic"],
)
def test_analytic_solution_is_second_order(bc, device):
    # u = cos(a y + p) cos(b x + r) with exact boundary values at the nodes.
    ly, lx = 1.0, 1.5
    a, b, p, r = 1.3 * math.pi, 2 * math.pi / lx, 0.4, 0.3

    def exact(y, x):
        return torch.cos(a * y + p) * torch.cos(b * x + r)

    errors = []
    for n in (16, 32, 64):
        solver = UniformGridSolver((n, n), (ly, lx), bc, grid="node")
        y, x = solver.coords(dtype=torch.float64, device=device)
        u = exact(y[:, None], x[None, :])
        f = -(a**2 + b**2) * u

        def wall(axis, side):
            boundary = solver.bc[axis][side]
            if boundary.kind == "periodic":
                return boundary
            coord = (ly, lx)[axis] * side
            if axis == 0:
                yy, xx = torch.tensor(coord, dtype=torch.float64, device=device), x
                normal = -a * torch.sin(a * yy + p) * torch.cos(b * xx + r)
            else:
                yy, xx = y, torch.tensor(coord, dtype=torch.float64, device=device)
                normal = -b * torch.cos(a * yy + p) * torch.sin(b * xx + r)
            if boundary.kind == "dirichlet":
                return Dirichlet(exact(yy, xx))
            return Neumann(normal if side == 1 else -normal)

        exact_bc = tuple((wall(i, 0), wall(i, 1)) for i in range(2))
        errors.append((solver(f, exact_bc) - u).abs().max().item())

    rates = [math.log2(e0 / e1) for e0, e1 in zip(errors, errors[1:])]
    assert min(rates) > 1.9, errors
    assert errors[-1] <= discretization_bound(max(a, b), max(ly, lx) / 64)


@pytest.mark.float64
@pytest.mark.parametrize("name", ["dd_dd", "nd_dn", "periodic_nn", "1d_dn"])
def test_node_gradcheck(name, device):
    solver = _make(name)
    f = _random((2, *solver.field_shape), torch.float64, device=device).requires_grad_()

    assert torch.autograd.gradcheck(solver, (f,))
    assert torch.autograd.gradgradcheck(solver, (f,))


@pytest.mark.float64
def test_node_gradcheck_boundary_value(device):
    solver = UniformGridSolver((4, 5), 1.0, (Dirichlet(), Neumann()), grid="node")
    f = _random(solver.field_shape, torch.float64, device=device)
    g = _random((6,), torch.float64, device=device).requires_grad_()
    q = _random((5,), torch.float64, device=device).requires_grad_()

    def solve(g, q):
        return solver(f, ((Dirichlet(g), Dirichlet()), (Neumann(q), Neumann())))

    assert torch.autograd.gradcheck(solve, (g, q))
    assert torch.autograd.gradgradcheck(solve, (g, q))


def test_single_cell_dirichlet_axis_has_no_unknowns(device):
    solver = UniformGridSolver((1, 4), 1.0, (Dirichlet(2.0), Periodic()), grid="node")
    u = solver(torch.randn(2, 4, dtype=real(device), device=device))

    torch.testing.assert_close(u, torch.full_like(u, 2.0))


def test_field_shape_and_coords(device):
    solver = UniformGridSolver(
        (4, 6), (2.0, 3.0), (Dirichlet(), Periodic()), grid="node"
    )

    assert solver.field_shape == (5, 6)
    y, x = solver.coords(device=device)
    torch.testing.assert_close(
        y, torch.arange(5, device=device) * 0.5, check_dtype=False
    )
    torch.testing.assert_close(
        x, torch.arange(6, device=device) * 0.5, check_dtype=False
    )
    with pytest.raises(ValueError, match=r"\(\*batch, \*\(5, 6\)\)"):
        solver(torch.zeros(4, 6, device=device))


def test_node_grid_rejects_unsupported_options(device):
    with pytest.raises(ValueError, match="grid"):
        UniformGridSolver((4,), 1.0, Dirichlet(), grid="edge")


SMALL_AXES = {
    "nn": (Neumann(-0.4), Neumann(0.3)),
    "dd": (Dirichlet(0.7), Dirichlet(-1.2)),
    "nd": (Neumann(-0.4), Dirichlet(-1.2)),
    "dn": (Dirichlet(0.7), Neumann(0.3)),
    "p": Periodic(),
}
SMALL_GRIDS = [((n,), (a,)) for n in (1, 2, 3) for a in SMALL_AXES] + [
    ((ny, nx), (a, b))
    for ny in (1, 2, 3)
    for nx in (1, 2, 3)
    for a in SMALL_AXES
    for b in SMALL_AXES
]


@pytest.mark.parametrize("shift", [0.0, -1.5])
@pytest.mark.parametrize(
    "shape, axes", SMALL_GRIDS, ids=lambda v: "x".join(map(str, v)) if v else ""
)
def test_small_grids_satisfy_node_stencil(shape, axes, shift, device):
    # One-cell axes are the edge case: with a Neumann and a Dirichlet side the
    # Neumann ghost reflects onto the Dirichlet wall node itself.
    bc = tuple(SMALL_AXES[a] for a in axes)
    solver = UniformGridSolver(shape, 1.3, bc, shift=shift, grid="node")
    f = _random((2, *solver.field_shape), real(device), 20, device=device)
    if _singular(solver):
        # Pure Neumann/periodic: use a compatible f = A u (every node is unknown).
        f = node_residual(
            solver, _random(f.shape, real(device), 21, device=device), 0 * f
        )[0]

    u = solver(f)

    residual, wall_error = node_residual(solver, u, f)
    error = residual.abs().max().item() if residual.numel() else 0.0
    norm = solver.norm()
    assert error <= backward_tolerance(real(device), norm, u, f)
    assert wall_error <= SOLVE_FACTOR * eps(real(device)) * max(1.0, u.abs().max())


# Per-axis grids: cell centres along some axes and nodes along others.


def test_face_grid():
    assert face_grid(0, 2) == ("node", "cell")
    assert face_grid(-1, 3) == ("cell", "cell", "node")
    with pytest.raises(ValueError, match="out of range"):
        face_grid(2, 2)


def test_face_grid_shape_and_coords(device):
    # x-faces: nodes along x (both walls included), cell centres along y.
    solver = UniformGridSolver(
        (4, 6), (2.0, 3.0), (Dirichlet(), Neumann()), grid=face_grid(0, 2)
    )

    assert solver.grid == ("node", "cell")
    assert solver.field_shape == (5, 6)
    x, y = solver.coords(device=device)
    torch.testing.assert_close(
        x, torch.arange(5, device=device) * 0.5, check_dtype=False
    )
    torch.testing.assert_close(
        y, (torch.arange(6, device=device) + 0.5) * 0.5, check_dtype=False
    )


def test_per_axis_grid_rejects_bad_options(device):
    with pytest.raises(ValueError, match="expected 2 grids"):
        UniformGridSolver((4, 6), 1.0, Dirichlet(), grid=("node",))
    with pytest.raises(ValueError, match="grid"):
        UniformGridSolver((4, 6), 1.0, Dirichlet(), grid=("node", "edge"))


def _bc_id(bc):
    return "-".join(
        "/".join(s.kind for s in b) if isinstance(b, tuple) else b.kind for b in bc
    )


FACE_BCS = [
    (Dirichlet(), Neumann()),
    ((Neumann(), Dirichlet()), Dirichlet()),
    (Neumann(), (Dirichlet(), Neumann())),
]


@pytest.mark.float64
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("bc", FACE_BCS, ids=_bc_id)
def test_face_grid_solution_is_second_order(bc, axis, device):
    # A manufactured solution with exact wall values: Dirichlet values and
    # Neumann derivatives at wall nodes along the node axis, and at the walls
    # between ghost and edge cells along the cell axis.
    kx, ky, shift, lengths = 2.3, 1.7, -3.0, (1.0, 1.5)

    def solution(x, y):
        return torch.sin(kx * x + 0.4) * torch.cos(ky * y + 0.2)

    def gradient(x, y):
        return (
            kx * torch.cos(kx * x + 0.4) * torch.cos(ky * y + 0.2),
            -ky * torch.sin(kx * x + 0.4) * torch.sin(ky * y + 0.2),
        )

    errors = []
    for n in (32, 64, 128):
        solver = UniformGridSolver(
            (n, 3 * n // 2), lengths, bc, shift=shift, grid=face_grid(axis, 2)
        )
        coords = solver.coords(dtype=torch.float64, device=device)
        x, y = torch.meshgrid(*coords, indexing="ij")
        expected = solution(x, y)
        f = (shift - kx**2 - ky**2) * expected
        u = solver(f, exact_bc(solver, solution, gradient, device))
        errors.append((u - expected).abs().max().item())

    rates = [math.log2(a / b) for a, b in zip(errors, errors[1:])]
    assert min(rates) > 1.9, f"rates {rates}"
    h = max(solver.spacings)
    assert errors[-1] <= discretization_bound(math.hypot(kx, ky), h)
