import math

import pytest
import scipy.fft
import torch
from bounds import real, transform_tolerance
from orthel.transforms.dtt import (
    KINDS,
    dct,
    dct1,
    dct2,
    dct3,
    dct4,
    dst,
    dst1,
    dst2,
    dst3,
    dst4,
    dtt,
    idct,
    idct1,
    idct2,
    idct3,
    idct4,
    idst,
    idst1,
    idst2,
    idst3,
    idst4,
    idtt,
)

# (forward, inverse, scipy forward, scipy inverse, scipy type). The default
# scaling is SciPy's unnormalised ("backward") one.
TRANSFORMS = {
    "dct1": (dct1, idct1, scipy.fft.dct, scipy.fft.idct, 1),
    "dst1": (dst1, idst1, scipy.fft.dst, scipy.fft.idst, 1),
    "dct2": (dct2, idct2, scipy.fft.dct, scipy.fft.idct, 2),
    "dst2": (dst2, idst2, scipy.fft.dst, scipy.fft.idst, 2),
    "dct3": (dct3, idct3, scipy.fft.dct, scipy.fft.idct, 3),
    "dst3": (dst3, idst3, scipy.fft.dst, scipy.fft.idst, 3),
    "dct4": (dct4, idct4, scipy.fft.dct, scipy.fft.idct, 4),
    "dst4": (dst4, idst4, scipy.fft.dst, scipy.fft.idst, 4),
}
# Includes powers of two, node-grid sizes 2^k +- 1, composite and prime sizes.
# 16 is the largest codelet, 20 takes a radix-4 step with an odd quarter and 32
# is the first all-radix-4 size.
SIZES = [1, 2, 3, 8, 16, 17, 20, 32, 64, 96, 100, 257, 1023, 1024, 1025, 1031, 4096]
DTYPES = [torch.float64, torch.float32]

pytestmark = pytest.mark.backends


def defined(names, sizes):
    """(name, n) pairs the transform is defined for: DCT-I needs n >= 2."""
    return [(name, n) for name in names for n in sizes if name != "dct1" or n >= 2]


def assert_close_to(actual, expected):
    """Assert agreement to a few ulps of ``max|expected|``, allowing O(log N) FFT error."""
    actual, expected = actual.cpu(), expected.cpu()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    n = actual.shape[-1]
    tol = transform_tolerance(actual.dtype, n) * expected.abs().max().clamp_min(1.0)
    err = (actual - expected).abs().max()
    assert err <= tol, f"max error {err:.2e} exceeds {tol:.2e}"


def random(shape, dtype, seed=0, device="cpu", requires_grad=False):
    x = torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))
    return x.to(device).requires_grad_(requires_grad)


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, SIZES))
def test_forward_matches_scipy(name, n, dtype, device):
    forward, _, scipy_fn, _, kind = TRANSFORMS[name]
    x = random((3, n), dtype, device=device)

    expected = torch.from_numpy(
        scipy_fn(x.cpu().double().numpy(), type=kind, axis=-1)
    ).to(dtype)

    assert_close_to(forward(x), expected)


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, SIZES))
def test_inverse_matches_scipy(name, n, dtype, device):
    _, inverse, _, scipy_inverse, kind = TRANSFORMS[name]
    x = random((3, n), dtype, device=device)

    expected = torch.from_numpy(
        scipy_inverse(x.cpu().double().numpy(), type=kind, axis=-1)
    ).to(dtype)

    assert_close_to(inverse(x), expected)


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, SIZES))
def test_inverse_round_trip(name, n, dtype, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((3, n), dtype, device=device)

    assert_close_to(inverse(forward(x)), x)
    assert_close_to(forward(inverse(x)), x)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_float32_ignores_default_dtype(name, device):
    # Constants built inside a transform must follow the input, not the global
    # default dtype (which MPS cannot hold as float64).
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((3, 8), torch.float32, device=device)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        outputs = forward(x), inverse(x)
    finally:
        torch.set_default_dtype(default)

    assert all(y.dtype == torch.float32 for y in outputs)


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, [1, 5, 16]))
def test_matches_definition(name, n, device):
    # Independent of SciPy: build the transform matrix from its definition, up
    # to the factor of 2 in SciPy's unnormalised convention.
    forward, *_ = TRANSFORMS[name]
    k = torch.arange(n, dtype=real(device), device=device)[:, None]
    j = torch.arange(n, dtype=real(device), device=device)[None, :]
    matrices = {
        "dct1": torch.cos(math.pi * k * j / max(n - 1, 1))
        * torch.where((j == 0) | (j == n - 1), 0.5, 1.0),
        "dst1": torch.sin(math.pi * (k + 1) * (j + 1) / (n + 1)),
        "dct2": torch.cos(math.pi * k * (2 * j + 1) / (2 * n)),
        "dst2": torch.sin(math.pi * (k + 1) * (2 * j + 1) / (2 * n)),
        "dct3": torch.cos(math.pi * j * (2 * k + 1) / (2 * n))
        * torch.where(j == 0, 0.5, 1.0),
        "dst3": torch.sin(math.pi * (2 * k + 1) * (j + 1) / (2 * n))
        * torch.where(j == n - 1, 0.5, 1.0),
        "dct4": torch.cos(math.pi * (2 * k + 1) * (2 * j + 1) / (4 * n)),
        "dst4": torch.sin(math.pi * (2 * k + 1) * (2 * j + 1) / (4 * n)),
    }
    x = random((4, n), real(device), device=device)

    assert_close_to(forward(x), x @ (2 * matrices[name]).T)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_acts_on_last_dim_with_batch(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((2, 3, 4, 9), real(device), device=device)

    y = forward(x)

    assert y.shape == x.shape
    assert_close_to(y[1, 2], forward(x[1, 2]))
    assert_close_to(forward(x[0, 1, 3]), y[0, 1, 3])
    assert_close_to(inverse(y), x)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_linear(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x, y = (
        random((3, 12), real(device), seed=1, device=device),
        random((3, 12), real(device), seed=2, device=device),
    )

    for fn in (forward, inverse):
        assert_close_to(fn(2.5 * x - y), 2.5 * fn(x) - fn(y))


@pytest.mark.float64
@pytest.mark.parametrize("name", TRANSFORMS)
def test_gradcheck(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((2, 7), torch.float64, requires_grad=True, device=device)

    assert torch.autograd.gradcheck(forward, (x,))
    assert torch.autograd.gradcheck(inverse, (x,))


@pytest.mark.float64
@pytest.mark.parametrize("name", TRANSFORMS)
def test_forward_ad_and_batched_gradcheck(name, device):
    # Forward-mode AD (jvp) and vmap over the gradients, for the transforms
    # and their N-D form, in both orders of differentiation.
    forward, inverse, *_ = TRANSFORMS[name]
    family, type = name[:3], int(name[3])
    x = random((4, 5), torch.float64, requires_grad=True, device=device)
    checks = dict(
        check_forward_ad=True, check_batched_grad=True, check_batched_forward_grad=True
    )

    for fn in (forward, inverse, lambda v: dtt(v, [name, name], dim=(0, 1))):
        assert torch.autograd.gradcheck(fn, (x,), **checks)
        assert torch.autograd.gradgradcheck(
            fn, (x,), check_fwd_over_rev=True, check_batched_grad=True
        )
    nd = dct if family == "dct" else dst
    assert torch.autograd.gradcheck(lambda v: nd(v, type, dim=(0, 1)), (x,), **checks)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_jacfwd_and_jacrev_are_the_transform_matrix(name, dtype, device):
    forward, inverse, *_ = TRANSFORMS[name]
    n = 6
    x = random((n,), dtype, device=device)
    for fn in (forward, inverse):
        # Column j of the Jacobian is the transform of the unit vector e_j.
        matrix = fn(torch.eye(n, dtype=dtype, device=device)).T
        tol = transform_tolerance(dtype, n) * matrix.abs().max().item()
        for jacobian in (torch.func.jacfwd(fn)(x), torch.func.jacrev(fn)(x)):
            torch.testing.assert_close(jacobian, matrix, rtol=0, atol=tol)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_vmap_matches_batched_call(name, dtype, device):
    forward, *_ = TRANSFORMS[name]
    x = random((4, 3, 9), dtype, device=device)

    # One vmap over a middle dimension, and two nested over the leading ones.
    single = torch.func.vmap(forward, in_dims=1)(x)
    nested = torch.func.vmap(torch.func.vmap(forward))(x)
    nd = torch.func.vmap(lambda v: dtt(v, [name, name], dim=(0, 1)), in_dims=2)(x)

    assert_close_to(single, forward(x.movedim(1, 0)))
    assert_close_to(nested, forward(x))
    assert_close_to(nd, dtt(x.movedim(2, 0), [name, name], dim=(1, 2)))


@pytest.mark.parametrize("name", TRANSFORMS)
def test_does_not_modify_input(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((3, 10), real(device), device=device)
    original = x.clone()

    forward(x)
    inverse(x)

    assert torch.equal(x, original)


@pytest.mark.parametrize("dim", [0, 1, 2, -1, -2, -3])
@pytest.mark.parametrize("name", TRANSFORMS)
def test_dim_matches_scipy_axis(name, dim, device):
    forward, inverse, scipy_fn, scipy_inverse, kind = TRANSFORMS[name]
    x = random((5, 6, 7), real(device), device=device)

    expected = torch.from_numpy(scipy_fn(x.cpu().numpy(), type=kind, axis=dim))
    expected_inverse = torch.from_numpy(
        scipy_inverse(x.cpu().numpy(), type=kind, axis=dim)
    )

    assert_close_to(forward(x, dim=dim).movedim(dim, -1), expected.movedim(dim, -1))
    assert_close_to(
        inverse(x, dim=dim).movedim(dim, -1), expected_inverse.movedim(dim, -1)
    )
    assert_close_to(inverse(forward(x, dim), dim), x)


@pytest.mark.float64
@pytest.mark.parametrize("dim", [0, 1, -2])
@pytest.mark.parametrize("name", TRANSFORMS)
def test_dim_gradcheck(name, dim, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((4, 3, 5), torch.float64, requires_grad=True, device=device)

    assert torch.autograd.gradcheck(lambda t: forward(t, dim), (x,))
    assert torch.autograd.gradcheck(lambda t: inverse(t, dim), (x,))


@pytest.mark.parametrize("dim", [3, -4])
@pytest.mark.parametrize("name", TRANSFORMS)
def test_dim_out_of_range(name, dim, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((2, 3, 4), real(device), device=device)

    for fn in (forward, inverse):
        with pytest.raises(IndexError, match="out of range"):
            fn(x, dim)


def test_dct1_rejects_single_point(device):
    with pytest.raises(ValueError, match="at least 2"):
        dct1(torch.zeros(3, 1, device=device))


@pytest.mark.parametrize("n", [1, 4, 9])
@pytest.mark.parametrize("pair", [("dct2", "dct3"), ("dst2", "dst3")])
def test_type3_is_transpose_of_type2(pair, n, device):
    # DCT-III/DST-III differ from the transposed type-II matrices only in the
    # half weight on one input; check against the type-II transforms directly.
    type2, type3 = (TRANSFORMS[name][0] for name in pair)
    eye = torch.eye(n, dtype=real(device), device=device)
    weight = torch.ones(n, dtype=real(device), device=device)
    weight[0 if pair[0] == "dct2" else -1] = 0.5

    assert_close_to(type3(eye, dim=0), type2(eye, dim=0).T * weight)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_non_contiguous_input(name, device):
    forward, inverse, scipy_fn, scipy_inverse, kind = TRANSFORMS[name]
    base = random((12, 20), real(device), device=device)
    for x in (base.t(), base[:, ::2], base[1:, 3:].t()):
        expected = torch.from_numpy(scipy_fn(x.cpu().numpy(), type=kind, axis=0))
        assert_close_to(forward(x, 0).movedim(0, -1), expected.movedim(0, -1))
        assert_close_to(inverse(forward(x, 0), 0), x)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_empty_batch(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = torch.zeros(0, 6, dtype=real(device), device=device)
    assert forward(x).shape == inverse(x).shape == (0, 6)


@pytest.mark.parametrize(
    "name, n",
    [(name, 65536) for name in ("dct2", "dst2", "dct3", "dct4", "dst4")]
    + [("dct1", 65537), ("dst1", 65535)],
)
def test_float32_error_stays_near_eps_at_large_sizes(name, n, device):
    forward, inverse, scipy_fn, scipy_inverse, kind = TRANSFORMS[name]
    x = random((2, n), real(device), device=device)
    expected = scipy_fn(x.cpu().numpy(), type=kind, axis=-1)
    expected_inverse = scipy_inverse(x.cpu().numpy(), type=kind, axis=-1)

    for fn, reference in ((forward, expected), (inverse, expected_inverse)):
        reference = torch.from_numpy(reference)
        actual = fn(x.float()).cpu().double()
        relative = (actual - reference).norm() / reference.norm()
        assert relative < 4 * torch.finfo(torch.float32).eps


@pytest.mark.parametrize("name", ["dct2", "dst1", "dct4"])
def test_thread_count_does_not_change_results(name, device):
    forward, *_ = TRANSFORMS[name]
    x = random((64, 4095 if name == "dst1" else 4096), real(device), device=device)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = forward(x)
        torch.set_num_threads(4)
        four = forward(x)
    finally:
        torch.set_num_threads(previous)
    assert torch.equal(one, four)


@pytest.mark.float64
@pytest.mark.parametrize("name", TRANSFORMS)
def test_gradgradcheck(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((3, 6, 5), torch.float64, requires_grad=True, device=device)

    assert torch.autograd.gradgradcheck(lambda t: forward(t, 1), (x,))
    assert torch.autograd.gradgradcheck(lambda t: inverse(t, 1), (x,))


def test_compiles_without_graph_breaks(device):
    def fn(x):
        y = dct2(x, 0)
        return idst1(y.sin(), 1) * 2

    x = random((8, 9), real(device), device=device)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    assert_close_to(compiled(x), fn(x))


# dct, idct, dst and idst: the type as an argument, along any dimensions.

FAMILIES = {
    "dct": (dct, idct, scipy.fft.dctn, scipy.fft.idctn),
    "dst": (dst, idst, scipy.fft.dstn, scipy.fft.idstn),
}
TYPES = [1, 2, 3, 4]


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_typed_matches_numbered_on_one_dim(family, type, dim, device):
    forward, inverse, *_ = FAMILIES[family]
    numbered, numbered_inverse, *_ = TRANSFORMS[f"{family}{type}"]
    x = random((5, 6, 7), real(device), device=device)

    assert torch.equal(forward(x, type, dim), numbered(x, dim))
    assert torch.equal(inverse(x, type, dim), numbered_inverse(x, dim))


@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_typed_defaults_to_last_dim(family, type, device):
    forward, *_ = FAMILIES[family]
    numbered, *_ = TRANSFORMS[f"{family}{type}"]
    x = random((5, 6), real(device), device=device)

    assert torch.equal(forward(x, type), numbered(x, -1))


def test_typed_defaults_to_type_2(device):
    x = random((5, 6), real(device), device=device)
    assert torch.equal(dct(x), dct2(x))
    assert torch.equal(idst(x), idst2(x))


@pytest.mark.parametrize("dim", [(0, 2), (-1, 1), (0, 1, 2), None])
@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_nd_matches_scipy(family, type, dim, dtype, device):
    forward, inverse, scipy_forward, scipy_inverse = FAMILIES[family]
    x = random((9, 16, 17), dtype, device=device)
    axes = None if dim is None else list(dim)
    ref = x.cpu().double().numpy()

    expected = scipy_forward(ref, type=type, axes=axes)
    expected_inverse = scipy_inverse(ref, type=type, axes=axes)

    assert_close_to(forward(x, type, dim), torch.from_numpy(expected).to(dtype))
    assert_close_to(inverse(x, type, dim), torch.from_numpy(expected_inverse).to(dtype))


@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_nd_inverse_round_trip(family, type, device):
    forward, inverse, *_ = FAMILIES[family]
    x = random((6, 8, 9), real(device), device=device)

    assert_close_to(inverse(forward(x, type, None), type, None), x)
    assert_close_to(forward(inverse(x, type, (0, 2)), type, (0, 2)), x)


@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_nd_does_not_depend_on_dim_order(family, type, device):
    forward, *_ = FAMILIES[family]
    x = random((6, 8, 9), real(device), device=device)

    assert_close_to(forward(x, type, (2, 0)), forward(x, type, (0, 2)))


def test_nd_equals_numbered_in_turn(device):
    x = random((6, 8, 9), real(device), device=device)
    assert torch.equal(dst(x, 1, (0, 2)), dst1(dst1(x, 0), 2))


@pytest.mark.float64
@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_nd_gradcheck(family, type, device):
    forward, inverse, *_ = FAMILIES[family]
    x = random((3, 4, 5), torch.float64, requires_grad=True, device=device)

    assert torch.autograd.gradcheck(lambda t: forward(t, type, (0, 2)), (x,))
    assert torch.autograd.gradcheck(lambda t: inverse(t, type, None), (x,))


@pytest.mark.parametrize("dim", [(), []])
def test_nd_with_no_dims_returns_a_copy(dim, device):
    x = random((4, 5), real(device), device=device)
    y = dct(x, 2, dim)
    assert torch.equal(y, x) and y.data_ptr() != x.data_ptr()


def test_nd_on_zero_dim_tensor_with_all_dims_is_a_copy(device):
    x = torch.tensor(3.0, dtype=real(device), device=device)
    assert torch.equal(dct(x, 2, None), x)


@pytest.mark.parametrize("type", [0, 5, -1, 2.0, True, "2", None])
def test_invalid_type_raises(type, device):
    x = random((4, 5), real(device), device=device)
    for fn in (dct, idct, dst, idst):
        with pytest.raises(ValueError, match="type must be 1, 2, 3 or 4"):
            fn(x, type)


@pytest.mark.parametrize("dim", [(1, 1), (0, -3), (2, 0, 2)])
def test_repeated_dims_raise(dim, device):
    with pytest.raises(ValueError, match="repeats a dimension"):
        dct(random((4, 5, 6), real(device), device=device), 2, dim)


@pytest.mark.parametrize("dim", [3, (0, 3), (-4,)])
def test_nd_dim_out_of_range(dim, device):
    with pytest.raises(IndexError, match="out of range"):
        dst(random((4, 5, 6), real(device), device=device), 2, dim)


def test_nd_dct1_rejects_single_point_on_any_dim(device):
    with pytest.raises(ValueError, match="at least 2"):
        dct(torch.zeros(4, 1, 5, dtype=real(device), device=device), 1, None)
    # The single-point dimension is fine when it is not transformed.
    dct(torch.zeros(4, 1, 5, dtype=real(device), device=device), 1, (0, 2))


def test_nd_compiles_without_graph_breaks(device):
    def fn(x):
        return idst(dct(x, 2, (0, 1)).sin(), 1, None)

    x = random((8, 9, 5), real(device), device=device)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    assert_close_to(compiled(x), fn(x))


# dtt and idtt: the discrete trigonometric transform, one kind per dimension.

SCIPY_BY_FAMILY = {
    "dct": (scipy.fft.dct, scipy.fft.idct),
    "dst": (scipy.fft.dst, scipy.fft.idst),
}


def scipy_dtt(x, kinds, dims, inverse=False, norm="backward"):
    """SciPy reference: the 1D SciPy transforms applied axis by axis."""
    out = x.cpu().double().numpy()
    for kind, d in zip(kinds, dims):
        forward, backward = SCIPY_BY_FAMILY[kind[:3]]
        fn = backward if inverse else forward
        out = fn(out, type=int(kind[3]), axis=d, norm=norm)
    return torch.from_numpy(out).to(x.dtype)


def test_kinds_are_the_forward_transforms(device):
    assert set(KINDS) == set(TRANSFORMS)


@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("kind", KINDS)
def test_dtt_matches_numbered_on_one_dim(kind, dim, device):
    forward, inverse, *_ = TRANSFORMS[kind]
    x = random((5, 6, 7), real(device), device=device)

    assert torch.equal(dtt(x, kind, dim), forward(x, dim))
    assert torch.equal(idtt(x, kind, dim), inverse(x, dim))
    assert torch.equal(dtt(x, [kind], dim), forward(x, dim))


@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_dtt_with_one_kind_matches_typed(family, type, device):
    forward, inverse, *_ = FAMILIES[family]
    x = random((5, 6, 7), real(device), device=device)

    assert torch.equal(dtt(x, f"{family}{type}", None), forward(x, type, None))
    assert torch.equal(idtt(x, f"{family}{type}", (0, 2)), inverse(x, type, (0, 2)))


MIXED = [
    (("dct1", "dst2"), (0, 1)),
    (("dst1", "dct2", "dst4"), (2, 0, 1)),
    (("dct3", "dst3"), (-1, 0)),
    (("dct4", "dst1", "dct2"), None),
]


@pytest.mark.parametrize("kinds, dim", MIXED)
def test_mixed_dtt_matches_scipy(kinds, dim, dtype, device):
    x = random((9, 16, 17), dtype, device=device)
    dims = range(x.ndim) if dim is None else dim

    assert_close_to(dtt(x, kinds, dim), scipy_dtt(x, kinds, dims))
    assert_close_to(idtt(x, kinds, dim), scipy_dtt(x, kinds, dims, inverse=True))


@pytest.mark.parametrize("kinds, dim", MIXED)
def test_mixed_dtt_round_trip(kinds, dim, device):
    x = random((6, 8, 9), real(device), device=device)

    assert_close_to(idtt(dtt(x, kinds, dim), kinds, dim), x)
    assert_close_to(dtt(idtt(x, kinds, dim), kinds, dim), x)


def test_mixed_dtt_pairs_kinds_with_dims_in_order(device):
    x = random((6, 8, 9), real(device), device=device)
    assert torch.equal(dtt(x, ("dct1", "dst2"), (2, 0)), dst2(dct1(x, 2), 0))


@pytest.mark.float64
@pytest.mark.parametrize("kinds, dim", MIXED)
def test_mixed_dtt_gradcheck(kinds, dim, device):
    x = random((3, 4, 5), torch.float64, requires_grad=True, device=device)

    assert torch.autograd.gradcheck(lambda t: dtt(t, kinds, dim), (x,))
    assert torch.autograd.gradcheck(lambda t: idtt(t, kinds, dim), (x,))


@pytest.mark.parametrize(
    "kind", ["dct5", "idct2", "DCT2", "dht", "", ("dct2", "fft"), 2, None]
)
def test_dtt_invalid_kind_raises(kind, device):
    x = random((4, 5), real(device), device=device)
    for fn in (dtt, idtt):
        with pytest.raises((ValueError, TypeError)):
            fn(x, kind, None if isinstance(kind, tuple) else -1)


def test_dtt_invalid_kind_message(device):
    with pytest.raises(ValueError, match="kind must be one of dct1, .*dst4"):
        dtt(random((4, 5), real(device), device=device), "idct2")


@pytest.mark.parametrize(
    "kinds, dim",
    [(("dct2", "dst2"), 0), (("dct2",), (0, 1)), (("dct2", "dst2", "dct1"), None)],
)
def test_dtt_kinds_must_match_dims(kinds, dim, device):
    x = random((4, 5), real(device), device=device)
    for fn in (dtt, idtt):
        with pytest.raises(ValueError, match="transforms for"):
            fn(x, kinds, dim)


def test_dtt_with_no_dims_returns_a_copy(device):
    x = random((4, 5), real(device), device=device)
    y = dtt(x, (), ())
    assert torch.equal(y, x) and y.data_ptr() != x.data_ptr()


def test_dtt_dct1_rejects_single_point_only_where_used(device):
    x = torch.zeros(4, 1, 5, dtype=real(device), device=device)
    with pytest.raises(ValueError, match="at least 2"):
        dtt(x, ("dst2", "dct1"), (0, 1))
    dtt(x, ("dct1", "dst2"), (0, 1))


def test_dtt_compiles_without_graph_breaks(device):
    def fn(x):
        return idtt(dtt(x, ("dct1", "dst2"), (0, 1)).sin(), ("dst1", "dct4"), (2, 0))

    x = random((8, 9, 5), real(device), device=device)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    assert_close_to(compiled(x), fn(x))


# norm: SciPy's three scalings.

NORMS = ["backward", "ortho", "forward"]


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize(("kind", "n"), defined(KINDS, [1, 2, 3, 8, 17, 64, 100]))
def test_norm_matches_scipy(kind, n, norm, device):
    x = random((3, n), real(device), device=device)

    assert_close_to(dtt(x, kind, norm=norm), scipy_dtt(x, [kind], [1], norm=norm))
    assert_close_to(
        idtt(x, kind, norm=norm), scipy_dtt(x, [kind], [1], inverse=True, norm=norm)
    )


@pytest.mark.parametrize("norm", ["ortho", "forward"])
@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_nd_norm_matches_scipy(family, type, norm, dtype, device):
    forward, inverse, scipy_forward, scipy_inverse = FAMILIES[family]
    x = random((9, 16, 17), dtype, device=device)
    ref = x.cpu().double().numpy()

    expected = scipy_forward(ref, type=type, axes=[0, 2], norm=norm)
    expected_inverse = scipy_inverse(ref, type=type, axes=[0, 2], norm=norm)

    assert_close_to(
        forward(x, type, (0, 2), norm=norm), torch.from_numpy(expected).to(dtype)
    )
    assert_close_to(
        inverse(x, type, (0, 2), norm=norm),
        torch.from_numpy(expected_inverse).to(dtype),
    )


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("kinds, dim", MIXED)
def test_mixed_norm_matches_scipy(kinds, dim, norm, device):
    x = random((9, 16, 17), real(device), device=device)
    dims = range(x.ndim) if dim is None else dim

    assert_close_to(dtt(x, kinds, dim, norm=norm), scipy_dtt(x, kinds, dims, norm=norm))
    assert_close_to(
        idtt(x, kinds, dim, norm=norm),
        scipy_dtt(x, kinds, dims, inverse=True, norm=norm),
    )


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("kinds, dim", MIXED)
def test_norm_round_trip(kinds, dim, norm, device):
    x = random((6, 8, 9), real(device), device=device)

    assert_close_to(idtt(dtt(x, kinds, dim, norm=norm), kinds, dim, norm=norm), x)


@pytest.mark.parametrize("n", [2, 3, 8, 17])
@pytest.mark.parametrize("kind", KINDS)
def test_ortho_is_orthonormal(kind, n, device):
    eye = torch.eye(n, dtype=real(device), device=device)
    matrix = dtt(eye, kind, 0, norm="ortho")

    assert_close_to(matrix @ matrix.T, eye)
    assert_close_to(idtt(eye, kind, 0, norm="ortho"), matrix.T)


@pytest.mark.float64
@pytest.mark.parametrize("norm", ["ortho", "forward"])
@pytest.mark.parametrize("kinds, dim", MIXED)
def test_norm_gradcheck(kinds, dim, norm, device):
    x = random((3, 4, 5), torch.float64, requires_grad=True, device=device)

    assert torch.autograd.gradcheck(lambda t: dtt(t, kinds, dim, norm=norm), (x,))
    assert torch.autograd.gradcheck(lambda t: idtt(t, kinds, dim, norm=norm), (x,))


def test_norm_none_is_backward(device):
    x = random((5, 6), real(device), device=device)
    assert torch.equal(dtt(x, "dct2", norm=None), dtt(x, "dct2"))
    assert torch.equal(dct(x, norm=None), dct2(x))


@pytest.mark.parametrize("norm", ["ORTHO", "orthonormal", "", 1])
def test_invalid_norm_raises(norm, device):
    x = random((4, 5), real(device), device=device)
    for fn in (dct, idct, dst, idst):
        with pytest.raises(ValueError, match="norm must be one of"):
            fn(x, 2, norm=norm)
    for fn in (dtt, idtt):
        with pytest.raises(ValueError, match="norm must be one of"):
            fn(x, "dct2", norm=norm)


@pytest.mark.parametrize("name", [n for n in TRANSFORMS if n != "dct1"])
def test_empty_transform_dim(name, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = torch.zeros(3, 0, dtype=real(device), device=device)
    assert forward(x).shape == (3, 0) and inverse(x).shape == (3, 0)


@pytest.mark.parametrize("norm", NORMS)
def test_norm_on_empty_dim(norm, device):
    x = torch.zeros(3, 0, dtype=real(device), device=device)
    assert dtt(x, "dct2", norm=norm).shape == (3, 0)
    assert idtt(x, "dst1", norm=norm).shape == (3, 0)


def test_norm_compiles_without_graph_breaks(device):
    def fn(x):
        y = dtt(x, ("dct1", "dst2"), (0, 1), norm="ortho")
        return idtt(y.sin(), ("dct3", "dst4"), (0, 2), norm="forward")

    x = random((8, 9, 5), real(device), device=device)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    assert_close_to(compiled(x), fn(x))


# Strided inputs: every layout, along every dimension.


def _layouts(device="cpu"):
    base = random((10, 12, 9), real(device), seed=3, device=device)
    return {
        "transposed": base.transpose(0, 2),
        "permuted": base.permute(1, 2, 0),
        "step-slice": base[:, ::2, 1::2],
        "offset-slice": base[2:, 3:, 1:],
        "broadcast": random((1, 12, 1), real(device), device=device).expand(10, 12, 9),
    }


@pytest.mark.parametrize("layout", list(_layouts()))
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("name", TRANSFORMS)
def test_strided_input_matches_scipy(name, dim, layout, device):
    forward, inverse, scipy_fn, scipy_inverse, kind = TRANSFORMS[name]
    x = _layouts(device)[layout]
    ref = x.contiguous().cpu().numpy()

    expected = torch.from_numpy(scipy_fn(ref, type=kind, axis=dim))
    expected_inverse = torch.from_numpy(scipy_inverse(ref, type=kind, axis=dim))

    assert_close_to(forward(x, dim).movedim(dim, -1), expected.movedim(dim, -1))
    assert_close_to(inverse(x, dim).movedim(dim, -1), expected_inverse.movedim(dim, -1))


@pytest.mark.float64
@pytest.mark.parametrize("layout", ["transposed", "step-slice"])
def test_strided_input_gradcheck(layout, device):
    x = _layouts(device)[layout].detach().requires_grad_()

    assert torch.autograd.gradcheck(lambda t: dct2(t, 1), (x,))
    assert torch.autograd.gradcheck(lambda t: dtt(t, ("dst1", "dct4"), (0, 2)), (x,))


@pytest.mark.float64
def test_broadcast_input_gradcheck(device):
    # gradcheck cannot perturb a stride-0 input, so expand inside the function.
    small = random((1, 12, 1), torch.float64, device=device).requires_grad_()

    def fn(t):
        return dtt(t.expand(10, 12, 9), ("dct2", "dst1"), (0, 2))

    assert torch.autograd.gradcheck(fn, (small,))


def test_gradients_match_float64_cpu(dtype, device):
    # gradcheck needs float64, which MPS lacks, so compare with a float64 CPU
    # reference instead.
    x = random((4, 6, 5), torch.float64)
    weights = random((4, 6, 5), torch.float64, seed=1)

    def loss(t, w):
        y = dtt(t, ("dct1", "dst2"), (0, 2), norm="ortho")
        return (idtt(y.sin(), ("dct3", "dst4"), (1, 2)) * w).sum()

    t = x.to(device, dtype, copy=True).requires_grad_()
    loss(t, weights.to(device, dtype)).backward()
    expected = x.clone().requires_grad_()
    loss(expected, weights).backward()

    assert_close_to(t.grad, expected.grad.to(dtype))


# Non-finite values propagate (numerics.md): never an exception or a silently
# finite result, and other lines are unaffected.

PATH_SIZES = [5, 16, 20, 64, 100, 1025]


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("n", PATH_SIZES)
@pytest.mark.parametrize("name", TRANSFORMS)
def test_non_finite_values_propagate(name, n, value, device):
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((11, n), real(device), device=device)
    x[4, n // 3] = value
    others = [i for i in range(11) if i != 4]

    for fn in (forward, inverse):
        y = fn(x)
        assert not torch.isfinite(y[4]).all()
        assert torch.isfinite(y[others]).all()


# Adversarial inputs (numerics.md), against SciPy in float64.


def _structured(kind, n):
    j = torch.arange(n, dtype=torch.float64)
    if kind == "alternating":  # the Nyquist mode: maximal cancellation
        return 1.0 - 2.0 * (j % 2)
    if kind == "constant":  # everything lands in coefficient 0
        return torch.ones(n, dtype=torch.float64)
    x = torch.zeros(n, dtype=torch.float64)  # impulses exercise end weights and flips
    x[0 if kind == "impulse-first" else n - 1] = 1.0
    return x


@pytest.mark.parametrize(
    "kind", ["alternating", "constant", "impulse-first", "impulse-last"]
)
@pytest.mark.parametrize(
    ("name", "n"), defined(TRANSFORMS, [2, 16, 17, 64, 1023, 1024, 1025])
)
def test_structured_inputs_match_scipy(name, n, kind, dtype, device):
    forward, inverse, scipy_fn, scipy_inverse, scipy_type = TRANSFORMS[name]
    x = _structured(kind, n)
    expected = torch.from_numpy(scipy_fn(x.numpy(), type=scipy_type)).to(dtype)
    expected_inverse = torch.from_numpy(scipy_inverse(x.numpy(), type=scipy_type))

    assert_close_to(forward(x.to(device, dtype)), expected)
    assert_close_to(inverse(x.to(device, dtype)), expected_inverse.to(dtype))


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, [16, 17, 100, 1024, 1025]))
def test_sparse_coefficients_come_back_sparse(name, n, dtype, device):
    # x is the inverse transform of a few coefficients, so its transform must
    # be those coefficients with every other one at the rounding level.
    forward, _, _, scipy_inverse, scipy_type = TRANSFORMS[name]
    coefficients = torch.zeros(n, dtype=torch.float64)
    coefficients[[1, n // 2, n - 2]] = torch.tensor(
        [1.0, -2.0, 0.5], dtype=torch.float64
    )
    x = torch.from_numpy(scipy_inverse(coefficients.numpy(), type=scipy_type))

    assert_close_to(forward(x.to(device, dtype)), coefficients.to(dtype))


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, [17, 64, 1025]))
def test_huge_dynamic_range(name, n, dtype, device):
    # Magnitudes spread over half the exponent range, so small entries are
    # lost against large ones unless every step is stable.
    forward, inverse, scipy_fn, scipy_inverse, scipy_type = TRANSFORMS[name]
    span = math.log2(torch.finfo(dtype).max) / 4
    generator = torch.Generator().manual_seed(13)
    exponents = (torch.rand(n, generator=generator, dtype=torch.float64) * 2 - 1) * span
    x = (random((n,), torch.float64, seed=14) * 2.0**exponents).to(dtype).double()

    expected = torch.from_numpy(scipy_fn(x.numpy(), type=scipy_type))
    expected_inverse = torch.from_numpy(scipy_inverse(x.numpy(), type=scipy_type))
    assert_close_to(forward(x.to(device, dtype)), expected.to(dtype))
    assert_close_to(inverse(x.to(device, dtype)), expected_inverse.to(dtype))


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, [17, 64, 1025]))
def test_near_overflow_inputs(name, n, dtype, device):
    # Entries near finfo.max / (4 n): the outputs are finite but large. The
    # reference is computed on x scaled down by an exact power of two.
    forward, _, scipy_fn, _, scipy_type = TRANSFORMS[name]
    scale = 2.0 ** math.floor(math.log2(torch.finfo(dtype).max / (4 * n)))
    unit = random((n,), torch.float64, seed=15).clamp(-1, 1)
    expected = torch.from_numpy(scipy_fn(unit.numpy(), type=scipy_type)) * scale

    actual = forward((unit * scale).to(device, dtype))

    assert torch.isfinite(actual).all()
    assert_close_to(actual, expected.to(dtype))


@pytest.mark.parametrize(("name", "n"), defined(TRANSFORMS, [17, 64, 1025]))
def test_subnormal_inputs_stay_finite_and_bounded(name, n, dtype, device):
    # Subnormal entries (some devices flush them to zero): the result must be
    # finite and no larger than the transform's 1-norm bound allows.
    forward, inverse, *_ = TRANSFORMS[name]
    x = random((n,), torch.float64, seed=16).clamp(-1, 1) * torch.finfo(dtype).tiny / 4
    x = x.to(device, dtype)
    # Every DCT/DST entry is at most 2 in magnitude, so |X_k| <= 2 sum |x_j|.
    bound = 2 * x.abs().sum().item() + torch.finfo(dtype).tiny

    for fn in (forward, inverse):
        y = fn(x)
        assert torch.isfinite(y).all()
        assert y.abs().max().item() <= bound
