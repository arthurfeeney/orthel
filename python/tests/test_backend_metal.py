"""The Metal backend: dispatch, agreement with a float64 reference, layouts and the op.

The generic transform and solver tests already run on the mps-metal pair; these
cover what is specific to the Metal kernels: every code path (threadgroup and
device memory, tabled and computed direct sums), strided inputs, and choosing
the backend.
"""

import math

import orthel.transforms.dtt as D
import pytest
import torch
from bounds import transform_tolerance
from orthel.backend import available_backends, set_backend, use_backend
from orthel.transforms import _cpp, _metal, _op, _torch

needs_metal = pytest.mark.skipif(not _metal.available(), reason="no Metal backend")

OPS = [op for op in D.__all__ if op[-1].isdigit()]


def random(shape, seed=0):
    return torch.randn(
        shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
    )


def defined(ops, sizes):
    """(op, n) pairs the transform is defined for: DCT-I needs n >= 2."""
    return [(op, n) for op in ops for n in sizes if n >= 2 or not op.endswith("ct1")]


def tolerance(op, n):
    # O(eps log n) for the recursion, O(sqrt(m) eps) for a direct sum over m.
    direct = max(1.0, _cpp.max_direct_size(op, n) ** 0.5 / math.log2(2 * n))
    return transform_tolerance(torch.float32, n) * direct


@pytest.fixture(autouse=True)
def reset_backends():
    """These tests set backends themselves: start each from the default."""
    yield
    set_backend("auto")


# Every codelet length (2 to 32) and team-kernel length (64 to 1024), odd
# direct sums tabled (<= 256) and computed (> 256), and step-kernel lengths in
# threadgroup memory (<= 2048) and in device memory (> 2048).
SIZES = [1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 100, 128, 256, 257, 512, 1024, 1025]
SIZES += [2048, 2049, 4096]


@needs_metal
@pytest.mark.parametrize(("op", "n"), defined(OPS, SIZES))
def test_metal_matches_float64_reference(op, n):
    x = random((3, n))
    expected = getattr(_torch, op)(x, 1)

    actual = getattr(D, op)(x.float().to("mps"), backend="metal")

    assert actual.device.type == "mps" and actual.dtype == torch.float32
    error = (actual.cpu().double() - expected).abs().max()
    assert error <= tolerance(op, n) * expected.abs().max().clamp_min(1.0)


@needs_metal
@pytest.mark.parametrize(("op", "n"), defined(OPS, [1, 2, 3, 4, 7, 8, 16, 100]))
def test_metal_transpose_is_matrix_transpose(op, n):
    eye = torch.eye(n, dtype=torch.float64)
    matrix = getattr(_torch, op)(eye, 0)

    transposed = _op.dtt(eye.float().to("mps"), 0, op, True).cpu().double()

    tol = tolerance(op, n) * matrix.abs().max().item()
    assert (transposed - matrix.T).abs().max() <= tol


# Views of a (lines, points) or (points, lines) tensor that keep the number of
# points, so the codelet case stays a codelet: they change only how lines and
# points are laid out.
LAYOUTS = {
    "transposed": lambda x, dim: x.t().contiguous().t(),
    "sliced": lambda x, dim: x.narrow(1 - dim, 1, x.shape[1 - dim] - 1),
    "every-other-line": lambda x, dim: x.index_select(
        1 - dim, torch.arange(0, x.shape[1 - dim], 2, device=x.device)
    ),
    "strided-points": lambda x, dim: torch.repeat_interleave(x, 2, dim=dim).narrow(
        dim, 0, 2 * x.shape[dim]
    )[(slice(None, None, 2),) if dim == 0 else (slice(None), slice(None, None, 2))],
    "broadcast": lambda x, dim: x.narrow(1 - dim, 0, 1).expand_as(x),
}


@needs_metal
@pytest.mark.parametrize("op", ["dst2", "dct3", "dst4"])  # roots dct2, idct2, dct4
@pytest.mark.parametrize(
    "length", [40, 32, 64, 1024], ids=["steps", "codelet", "team-64", "team-1024"]
)
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_metal_reads_any_layout(layout, dim, length, op):
    # 70 lines: a full codelet threadgroup of 64 and a partial one; for the team
    # kernels a full threadgroup (64 lines of 64 points, 4 of 1024) and a
    # partial one.
    shape = (70, length) if dim == 1 else (length, 70)
    data = LAYOUTS[layout](random(shape).float().to("mps"), dim)
    assert data.shape[dim] == length
    expected = getattr(_torch, op)(data.cpu().double(), dim)

    actual = getattr(D, op)(data, dim, backend="metal")

    error = (actual.cpu().double() - expected).abs().max()
    assert error <= tolerance(op, length) * expected.abs().max()


@needs_metal
@pytest.mark.parametrize("op", ["dct1", "dst2", "idct3", "dst4"])
def test_metal_op_passes_opcheck(op):
    x = random((4, 9)).float().to("mps")
    torch.library.opcheck(_op.dtt, (x, 1, op, False))
    torch.library.opcheck(_op.dtt, (x, 0, op, True))


@needs_metal
def test_metal_output_keeps_a_dense_input_layout():
    x = random((6, 9)).float().to("mps").t()

    out = _op.dtt(x, 0, "dct2", False)

    assert out.stride() == x.stride()


@needs_metal
@pytest.mark.parametrize(
    ("shape", "dtype", "expected"),
    [
        ((4, 64), torch.float32, "metal"),
        ((4, 1031), torch.float32, "torch"),  # a large prime: one big direct sum
    ],
)
def test_auto_picks_metal_only_when_supported_and_fast(
    monkeypatch, shape, dtype, expected
):
    monkeypatch.setattr(_metal, "AUTO", True)
    seen = []
    run = _metal.transform
    monkeypatch.setattr(_metal, "transform", lambda *a: seen.append("metal") or run(*a))

    D.dct2(torch.zeros(shape, dtype=dtype, device="mps"))

    assert ("metal" in seen) == (expected == "metal")


def test_metal_supports_only_float32_mps_tensors():
    # Not float16: torch.fft has no float16 on MPS either.
    assert not _metal.supports(torch.zeros(2))
    if torch.backends.mps.is_available():
        assert _metal.supports(torch.zeros(2, device="mps"))
        assert not _metal.supports(torch.zeros(2, dtype=torch.float16, device="mps"))


@needs_metal
def test_explicit_metal_rejects_cpu_and_float16_tensors():
    with pytest.raises(TypeError, match="float32 MPS tensor"):
        D.dct2(torch.zeros(4, 8), backend="metal")
    with pytest.raises(TypeError, match="float32 MPS tensor"):
        D.dct2(torch.zeros(4, 8, dtype=torch.float16, device="mps"), backend="metal")


@needs_metal
@pytest.mark.parametrize(
    ("op", "n", "expected"),
    [
        ("dst4", 16, True),  # a codelet
        ("dct2", 64, True),  # a team kernel
        ("idct3", 512, True),
        ("dst4", 1024, True),
        ("dct2", 100, False),  # step kernels
        ("dct1", 17, False),
    ],
)
def test_auto_takes_only_kernels_faster_than_torch(monkeypatch, op, n, expected):
    # The codelets and the team kernels beat the torch backend; the step
    # kernels do not yet.
    seen = []
    run = _metal.transform
    monkeypatch.setattr(_metal, "transform", lambda *a: seen.append("metal") or run(*a))

    getattr(D, op)(torch.zeros(4, n, device="mps"))

    assert bool(seen) == expected


def test_metal_runs_only_on_mps():
    assert "metal" not in available_backends("cpu")
    assert "metal" not in available_backends("cuda")


def test_metal_unavailable_raises(monkeypatch):
    monkeypatch.setattr(_metal, "available", lambda: False)
    assert "metal" not in available_backends("mps")
    with pytest.raises(RuntimeError, match="not available"):
        set_backend("metal")
    with pytest.raises(RuntimeError, match="not available"), use_backend("metal"):
        pass


def _written(phase, kind, offset, size, index):
    """The points an item writes, as in apply_item in cpp/mps/dtt.metal."""
    half = size // 2
    if phase == "copy":
        return [offset]
    if phase == "leaf":
        return [offset + index]
    if phase == "pre" and kind in ("dct2", "idct2", "dct4"):
        return [offset + index, offset + half + index]
    if (phase, kind) == ("post", "dct2"):
        return [offset + 2 * index, offset + 2 * index + 1]
    if (phase, kind) == ("post", "idct2"):
        return [offset + index, offset + size - 1 - index]
    if (phase, kind) == ("post", "dct4"):
        if index == 0:
            return [offset, offset + size - 1]
        return [offset + 2 * index, offset + size - 1 - 2 * index]
    if kind == "dct1":
        middle = (size - 1) // 2
        if phase == "pre":
            if index < middle:
                return [offset + index, offset + middle + 1 + index]
            return [offset + middle]
        return [offset + 2 * index] + (
            [offset + 2 * index + 1] if index < middle else []
        )
    middle = (size + 1) // 2  # dst1
    if phase == "pre":
        return [offset + index] + (
            [offset + middle + index] if index < middle - 1 else []
        )
    return [offset + 2 * index] + (
        [offset + 2 * index + 1] if index < middle - 1 else []
    )


def _step_items(plan, step):
    """(phase, kind, offset, length, index) of each item, as group_item in dtt.metal."""
    phases = {value: key for key, value in _metal._PHASES.items()}
    kinds = {value: key for key, value in _metal._KINDS.items()}
    fields = _metal.GROUP_FIELDS
    start = 0
    for g in range(plan.group_ends[step], plan.group_ends[step + 1]):
        phase, length, first, stride, nodes, per_node, item_end, kinds_at = plan.groups[
            g * fields : g * fields + 8
        ]
        for item in range(start, item_end):
            node, index = divmod(item - start, per_node)
            kind = (
                None if phases[phase] == "copy" else kinds[plan.kinds[kinds_at + node]]
            )
            yield phases[phase], kind, first + node * stride, length, index
        start = item_end


@pytest.mark.parametrize(
    ("kernel", "length"),
    [
        ("dct2", 1024),
        ("idct2", 96),
        ("dct4", 40),
        ("dct1", 1025),
        ("dst1", 1023),
        ("dct2", 1031),
    ],
)
def test_plan_writes_every_point_once_per_step(kernel, length):
    # The kernels swap buffers after each step, so a point no item writes
    # would keep a stale value.
    plan = _metal._plan(kernel, length)
    for step in range(len(plan.group_ends) - 1):
        written = [p for item in _step_items(plan, step) for p in _written(*item)]
        assert sorted(written) == list(range(length))
