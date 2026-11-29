"""Every (device, backend) pair beyond the CPU, against the CPU results.

The CPU backends are checked against SciPy and the transforms' definitions
in test_transforms.py; here each other device's backends must agree with
them. Devices without float64 (such as MPS) are tested in float32 only.
"""

import math

import orthel.transforms.dtt as D
import pytest
import torch
from orthel.backend import available_backends
from orthel.transforms.dtt import KINDS, dct, dtt, idtt

OPS = [op for kind in KINDS for op in (kind, f"i{kind}")]


def _devices():
    devices = []
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


PAIRS = [(d, b) for d in _devices() for b in available_backends(d)]
pytestmark = pytest.mark.skipif(not PAIRS, reason="no device besides the CPU")


def _dtypes(device):
    return [torch.float32] if device == "mps" else [torch.float32, torch.float64]


CASES = [
    pytest.param(device, backend, dtype, id=f"{device}-{backend}-{str(dtype)[6:]}")
    for device, backend in PAIRS
    for dtype in _dtypes(device)
]


@pytest.fixture
def backend():
    """Overrides conftest's: these tests pass ``backend`` to each call."""
    return None


def random(shape, seed=0):
    return torch.randn(
        shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
    )


def assert_matches_cpu(actual, expected, dtype, device):
    """``actual`` (on ``device``) against a float64 CPU result."""
    assert actual.device.type == device and actual.dtype == dtype
    eps = torch.finfo(dtype).eps
    n = max(expected.shape)
    tol = 20 * eps * math.log2(2 * n) * expected.abs().max().clamp_min(1.0)
    err = (actual.cpu().double() - expected).abs().max()
    assert err <= tol, f"max error {err:.2e} exceeds {tol:.2e}"


def valid(op, n):
    return n >= 2 or not op.endswith("ct1")


@pytest.mark.parametrize("n", [1, 2, 7, 64, 100, 1025])
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("device, backend, dtype", CASES)
def test_matches_cpu(device, backend, dtype, op, n):
    if not valid(op, n):
        pytest.skip("DCT-I needs at least 2 points")
    x = random((3, n))
    fn = getattr(D, op)

    actual = fn(x.to(device, dtype), backend=backend)

    assert_matches_cpu(actual, fn(x, backend="torch"), dtype, device)


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize(
    "kinds, dim", [(("dct1", "dst2"), (0, 1)), (("dst1", "dct3", "dst4"), None)]
)
@pytest.mark.parametrize("device, backend, dtype", CASES)
def test_nd_matches_cpu(device, backend, dtype, kinds, dim, norm):
    x = random((9, 16, 17))
    y = x.to(device, dtype)

    forward = dtt(y, kinds, dim, norm=norm, backend=backend)
    inverse = idtt(y, kinds, dim, norm=norm, backend=backend)

    assert_matches_cpu(forward, dtt(x, kinds, dim, norm=norm), dtype, device)
    assert_matches_cpu(inverse, idtt(x, kinds, dim, norm=norm), dtype, device)


@pytest.mark.parametrize("device, backend, dtype", CASES)
def test_gradients_match_cpu(device, backend, dtype):
    x = random((4, 6, 5))
    weights = random((4, 6, 5), seed=1)

    def loss(t, w, backend):
        y = dtt(t, ("dct1", "dst2"), (0, 2), norm="ortho", backend=backend)
        return (idtt(y.sin(), ("dct3", "dst4"), (1, 2), backend=backend) * w).sum()

    t = x.to(device, dtype).requires_grad_()
    loss(t, weights.to(device, dtype), backend).backward()
    expected = x.clone().requires_grad_()
    loss(expected, weights, "torch").backward()

    assert_matches_cpu(t.grad, expected.grad, dtype, device)


@pytest.mark.parametrize("device, backend, dtype", CASES)
def test_empty_dim(device, backend, dtype):
    x = torch.zeros(3, 0, device=device, dtype=dtype)
    assert dct(x, 2, backend=backend).shape == (3, 0)
