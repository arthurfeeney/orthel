import pytest
import torch
from bounds import eps, operator_norm, real, transform_tolerance
from orthel.eigenvalues import second_difference_eigenvalues
from orthel.transforms.dtt import idct1, idct2, idct3, idct4, idst1, idst2, idst3, idst4

pytestmark = pytest.mark.backends

# (low, high) wall types -> inverse transform, whose columns applied to the
# identity are the eigenvectors in the order the eigenvalues are returned.
WALL_INVERSES = {
    ("neumann", "neumann"): idct2,
    ("dirichlet", "dirichlet"): idst2,
    ("neumann", "dirichlet"): idct4,
    ("dirichlet", "neumann"): idst4,
}
SIZES = [1, 2, 5, 8, 17]


def second_difference_matrix(n, h, bc):
    """Dense cell-centred 3-point second difference with ghost cells."""
    a = -2 * torch.eye(n, dtype=torch.float64)
    a += torch.diag(torch.ones(n - 1, dtype=torch.float64), 1)
    a += torch.diag(torch.ones(n - 1, dtype=torch.float64), -1)
    if bc == ("periodic", "periodic"):
        a[0, -1] += 1
        a[-1, 0] += 1
    else:
        a[0, 0] += 1 if bc[0] == "neumann" else -1
        a[-1, -1] += 1 if bc[1] == "neumann" else -1
    return a / h**2


def assert_eigenpairs(matrix, vectors, lam, h, dtype):
    """``A v = λ v`` on the CPU in float64, within the eigenvectors' rounding.

    The vectors come from a fast transform in ``dtype`` (error O(eps log n)),
    amplified by at most ``‖A‖``.
    """
    vectors, lam = vectors.cpu().to(matrix.dtype), lam.cpu().to(matrix.dtype)
    n = vectors.shape[0]
    tol = transform_tolerance(dtype, n) * operator_norm((h,)) * vectors.abs().max()
    torch.testing.assert_close(matrix @ vectors, vectors * lam, rtol=0, atol=tol)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("bc", list(WALL_INVERSES), ids="/".join)
def test_wall_eigenpairs_match_transform(bc, n, device):
    h, dtype = 0.3, real(device)
    lam = second_difference_eigenvalues(n, h, bc, dtype=dtype, device=device)
    vectors = WALL_INVERSES[bc](torch.eye(n, dtype=dtype, device=device), dim=0)

    assert_eigenpairs(second_difference_matrix(n, h, bc), vectors, lam, h, dtype)


@pytest.mark.parametrize("n", SIZES)
def test_periodic_eigenpairs_match_fft(n, device):
    h, dtype = 0.3, real(device)
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    bc = ("periodic", "periodic")
    lam = second_difference_eigenvalues(n, h, bc, dtype=dtype, device=device)
    vectors = torch.fft.ifft(torch.eye(n, dtype=complex_dtype, device=device), dim=0)

    matrix = second_difference_matrix(n, h, bc).to(torch.complex128)
    assert_eigenpairs(matrix, vectors, lam, h, dtype)


@pytest.mark.parametrize("n", SIZES)
def test_half_spectrum_matches_rfft_layout(n, device):
    bc = ("periodic", "periodic")
    full = second_difference_eigenvalues(n, 0.3, bc, device=device, dtype=real(device))
    half = second_difference_eigenvalues(
        n, 0.3, bc, half_spectrum=True, device=device, dtype=real(device)
    )

    assert half.shape == (n // 2 + 1,)
    assert torch.equal(half, full[: n // 2 + 1])


@pytest.mark.parametrize("bc", [("periodic", "periodic"), *WALL_INVERSES], ids="/".join)
def test_eigenvalues_are_spectrum_of_matrix(bc, device):
    n, h, dtype = 9, 0.25, real(device)
    lam = second_difference_eigenvalues(n, h, bc, dtype=dtype, device=device)
    expected = torch.linalg.eigvalsh(second_difference_matrix(n, h, bc))

    # Each eigenvalue is a few operations on numbers up to ‖A‖.
    tol = 10 * eps(dtype) * operator_norm((h,))
    torch.testing.assert_close(
        lam.cpu().double().sort().values, expected.sort().values, rtol=0, atol=tol
    )


def test_dtype_and_device(device):
    lam = second_difference_eigenvalues(
        6, 0.5, ("neumann", "neumann"), dtype=torch.float32, device=device
    )

    assert lam.dtype == torch.float32 and lam.device.type == device


def test_half_spectrum_rejected_for_walls():
    with pytest.raises(ValueError, match="periodic"):
        second_difference_eigenvalues(
            6, 0.5, ("neumann", "dirichlet"), half_spectrum=True
        )


@pytest.mark.parametrize("bc", [("periodic", "neumann"), ("robin", "robin")])
def test_unsupported_boundary_types_rejected(bc):
    with pytest.raises(ValueError, match="unsupported"):
        second_difference_eigenvalues(6, 0.5, bc)


# Node grids: inverse transforms whose columns are the eigenvectors on the
# unknown nodes (Dirichlet wall nodes are known and excluded).
NODE_INVERSES = {
    ("neumann", "neumann"): idct1,
    ("dirichlet", "dirichlet"): idst1,
    ("neumann", "dirichlet"): idct3,
    ("dirichlet", "neumann"): idst3,
}


def node_second_difference_matrix(n, h, bc):
    """Dense 3-point second difference on the unknown nodes of ``n`` cells.

    Neumann wall nodes use the mirrored ghost ``u_{-1} = u_1``.
    """
    m = n - 1 + bc.count("neumann")
    a = -2 * torch.eye(m, dtype=torch.float64)
    a += torch.diag(torch.ones(m - 1, dtype=torch.float64), 1)
    a += torch.diag(torch.ones(m - 1, dtype=torch.float64), -1)
    if bc[0] == "neumann" and m > 1:
        a[0, 1] = 2
    if bc[1] == "neumann" and m > 1:
        a[-1, -2] = 2
    return a / h**2


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("bc", list(NODE_INVERSES), ids="/".join)
def test_node_eigenpairs_match_transform(bc, n, device):
    h, dtype = 0.3, real(device)
    m = n - 1 + bc.count("neumann")
    lam = second_difference_eigenvalues(
        n, h, bc, grid="node", dtype=dtype, device=device
    )
    assert lam.shape == (m,)
    if m == 0:  # n = 1 with two Dirichlet walls: both nodes are known
        return
    vectors = NODE_INVERSES[bc](torch.eye(m, dtype=dtype, device=device), dim=0)

    assert_eigenpairs(node_second_difference_matrix(n, h, bc), vectors, lam, h, dtype)


@pytest.mark.parametrize("n", SIZES)
def test_periodic_node_eigenvalues_match_cells(n, device):
    bc = ("periodic", "periodic")
    dtype = real(device)
    assert torch.equal(
        second_difference_eigenvalues(
            n, 0.3, bc, grid="node", dtype=dtype, device=device
        ),
        second_difference_eigenvalues(n, 0.3, bc, dtype=dtype, device=device),
    )


def test_invalid_grid_raises():
    with pytest.raises(ValueError, match="grid"):
        second_difference_eigenvalues(4, 0.3, ("neumann", "neumann"), grid="edge")
