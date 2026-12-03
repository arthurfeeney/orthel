"""Which backend each transform call reaches, and the C++ backend's internals.

The backend settings themselves are tested in test_backend.py.

How each backend's transforms behave is tested in test_transforms_dtt.py, which
runs once per backend (see conftest.py).
"""

import ast
import math
import multiprocessing
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orthel.backend
import orthel.transforms.dtt as D
import pytest
import torch
from bounds import transform_tolerance
from orthel.backend import (
    available_backends,
    get_backend,
    set_backend,
    use_backend,
)
from orthel.transforms import _cpp, _metal, _op, _torch

needs_cpp = pytest.mark.skipif(not _cpp.AVAILABLE, reason="C++ backend not built")

# The numbered transforms, which each reach one backend call.
OPS = [op for op in D.__all__ if op[-1].isdigit()]


def random(shape, dtype=torch.float64, seed=0, **kwargs):
    return torch.randn(
        shape, dtype=dtype, generator=torch.Generator().manual_seed(seed), **kwargs
    )


def valid(op, n):
    return n >= 2 or not op.endswith("ct1")


def valid_cases(ops, sizes):
    """(op, n) pairs the transform is defined for: DCT-I needs n >= 2."""
    return [(op, n) for op in ops for n in sizes if valid(op, n)]


needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS device"
)


@pytest.fixture(autouse=True)
def reset_backends():
    """These tests set backends themselves: start each from the default."""
    yield
    set_backend("auto")


@pytest.fixture
def calls(monkeypatch):
    """Record which backend each transform call reaches."""
    seen = []
    for name, module in (("cpp", _cpp), ("metal", _metal)):
        run = module.transform
        monkeypatch.setattr(
            module, "transform", lambda *a, n=name, r=run: seen.append(n) or r(*a)
        )
    for op in OPS:
        impl = getattr(_torch, op)
        monkeypatch.setattr(
            _torch, op, lambda *a, impl=impl: seen.append("torch") or impl(*a)
        )
    return seen


# Backends per device.


@needs_mps
def test_auto_never_uses_cpp_on_mps(calls):
    D.dct2(random((2, 8)).float().to("mps"))
    assert "cpp" not in calls


@needs_mps
@needs_cpp
def test_cpp_setting_does_not_affect_mps(calls):
    with use_backend("cpp"):
        D.dct2(random((2, 8)).float().to("mps"))
    assert "cpp" not in calls


@needs_mps
@needs_cpp
def test_explicit_cpp_rejects_mps_tensor():
    x = random((2, 8)).float().to("mps")
    with pytest.raises(TypeError, match="float32 or float64 CPU tensor"):
        D.dct2(x, backend="cpp")


@pytest.mark.parametrize("name", ["fft", "CPP", ""])
def test_unknown_backend_raises(name):
    x = random((2, 8))
    with pytest.raises(ValueError, match="backend must be one of"):
        set_backend(name)
    with pytest.raises(ValueError, match="backend must be one of"):
        with use_backend(name):
            pass
    with pytest.raises(ValueError, match="backend must be one of"):
        D.dct2(x, backend=name)
    assert get_backend() == "auto"


def test_cpp_unavailable_raises(monkeypatch):
    monkeypatch.setattr(_cpp, "AVAILABLE", False)
    monkeypatch.setattr(orthel.backend, "_extension_available", lambda: False)
    assert "cpp" not in available_backends()
    with pytest.raises(RuntimeError, match="not available"):
        set_backend("cpp")
    with pytest.raises(RuntimeError, match="not available"):
        D.dct2(random((2, 8)), backend="cpp")
    # auto quietly uses torch.
    assert torch.equal(D.dct2(random((2, 8))), _torch.dct2(random((2, 8)), -1))


def test_torch_backend_never_calls_cpp(calls):
    with use_backend("torch"):
        D.dct2(random((2, 8)))
    assert calls == ["torch"]


@needs_cpp
def test_per_call_backend_overrides_global(calls):
    x = random((2, 8))
    with use_backend("torch"):
        D.dct2(x, backend="cpp")
    with use_backend("cpp"):
        D.dct2(x, backend="torch")
    assert calls == ["cpp", "torch"]


def test_nd_transform_passes_backend_to_each_dim(calls):
    D.dct(random((4, 5, 6)), 2, (0, 2), backend="torch")
    assert calls == ["torch", "torch"]


def test_dtt_with_torch_backend_never_calls_cpp(calls):
    D.idtt(random((4, 5, 6)), ("dct1", "dst4"), (2, 0), backend="torch")
    # Some torch transforms are built on others, so count backends, not calls.
    assert set(calls) == {"torch"}


@needs_cpp
def test_dtt_passes_backend_to_each_dim(calls):
    D.idtt(random((4, 5, 6)), ("dct1", "dst4"), (2, 0), backend="cpp")
    assert calls == ["cpp", "cpp"]


def test_nd_transform_checks_backend_with_no_dims():
    with pytest.raises(ValueError, match="backend must be one of"):
        D.dct(random((4, 5)), 2, (), backend="fft")


@needs_cpp
@pytest.mark.parametrize(
    "shape, dtype, expected",
    [
        ((3, 64), torch.float64, "cpp"),
        ((3, 96), torch.float32, "cpp"),  # 96 = 32 * 3
        ((3, 1031), torch.float64, "torch"),  # prime: one 1031-point direct sum
        ((3, 8), torch.float16, "torch"),
    ],
)
def test_auto_picks_cpp_only_when_supported_and_fast(calls, shape, dtype, expected):
    x = random(shape).to(dtype)
    if dtype == torch.float16:
        # The torch backend may not support half on the CPU; only the choice
        # of backend matters here.
        try:
            D.dct2(x)
        except RuntimeError:
            pass
    else:
        D.dct2(x)
    assert calls == [expected]


@needs_cpp
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64])
def test_cpp_rejects_unsupported_dtypes(dtype):
    x = torch.ones(2, 8, dtype=dtype)
    with pytest.raises(TypeError, match="float32 or float64 CPU tensor"):
        D.dct2(x, backend="cpp")


@needs_cpp
def test_cpp_rejects_complex():
    x = torch.ones(2, 8, dtype=torch.complex128)
    with pytest.raises(TypeError, match="float32 or float64 CPU tensor"):
        D.dct2(x, backend="cpp")


@needs_cpp
def test_dct1_single_point_raises_on_cpp():
    with pytest.raises(ValueError, match="at least 2"):
        D.dct1(torch.zeros(3, 1), backend="cpp")
    with pytest.raises(ValueError, match="at least 2"):
        D.idct1(torch.zeros(3, 1), backend="cpp")


def test_max_direct_size_is_odd_part_for_type_2_and_4():
    assert _cpp.max_direct_size("dct2", 96) == 3
    assert _cpp.max_direct_size("dct4", 1024) == 1
    assert _cpp.max_direct_size("idst2", 1031) == 1031
    # Node grids: n + 1 points for DCT-I and n - 1 for DST-I.
    assert _cpp.max_direct_size("dct1", 1025) == 2
    assert _cpp.max_direct_size("dst1", 1023) == 1


@needs_cpp
@pytest.mark.parametrize("n", [0, -1, -(2**40)])
def test_cpp_max_direct_size_rejects_non_positive_sizes(n):
    with pytest.raises(ValueError, match="length must be positive"):
        _cpp._dtt.max_direct_size("dct2", n)


@needs_cpp
def test_max_direct_size_matches_cpp_plans():
    for op in OPS:
        for n in range(2 if op.endswith("ct1") else 1, 300):
            assert _cpp.max_direct_size(op, n) == _cpp._dtt.max_direct_size(op, n)


# The C++ backend against the torch backend, including slow odd sizes.


@needs_cpp
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize(
    "n", [2, 5, 6, 12, 96, 100, 127, 129, 255, 1001, 1031, 2048, 4095, 4097]
)
@pytest.mark.parametrize("op", OPS)
def test_cpp_matches_torch(op, n, dtype):
    x = random((3, n))
    expected = getattr(D, op)(x, backend="torch")

    actual = getattr(D, op)(x.to(dtype), backend="cpp")

    assert actual.dtype == dtype
    scale = expected.abs().max().clamp_min(1.0)
    # Recursion steps add O(eps) each (O(eps log n) overall), but a direct sum
    # over m points adds O(sqrt(m) eps): allow for that on the large odd sizes
    # "auto" avoids.
    direct = max(1.0, _cpp.max_direct_size(op, n) ** 0.5 / math.log2(2 * n))
    tol = transform_tolerance(dtype, n) * direct
    assert (actual.double() - expected).abs().max() <= tol * scale


# The C++ op: transposes for autograd, and torch.library's checks.


@needs_cpp
@pytest.mark.parametrize(("op", "n"), valid_cases(OPS, [1, 2, 3, 4, 7, 8, 16]))
def test_cpp_transpose_is_matrix_transpose(op, n):
    eye = torch.eye(n, dtype=torch.float64)
    matrix = getattr(D, op)(eye, 0, backend="torch")
    tol = transform_tolerance(torch.float64, n) * matrix.abs().max().item()
    assert torch.allclose(_op.dtt(eye, 0, op, True), matrix.T, rtol=0, atol=tol)


@needs_cpp
@pytest.mark.parametrize("op", ["dct1", "dst2", "idct3", "dst4"])
def test_cpp_op_passes_opcheck(op):
    x = random((3, 8), requires_grad=True)
    torch.library.opcheck(_op.dtt, (x, 1, op, False))
    torch.library.opcheck(_op.dtt, (x, 0, op, True))


# The C++ thread pool, through the transforms.


@needs_cpp
def test_concurrent_python_threads_get_correct_results():
    # The bindings release the GIL, so these share the C++ thread pool.
    inputs = [random((64, 1024), seed=s) for s in range(16)]
    expected = [D.dct2(x, backend="torch") for x in inputs]
    with ThreadPoolExecutor(8) as executor:
        results = list(executor.map(lambda x: D.dct2(x, backend="cpp"), inputs))
    for actual, want in zip(results, expected):
        tol = transform_tolerance(torch.float64, want.shape[-1])
        assert (actual - want).abs().max() <= tol * want.abs().max()


# More than one, so the pool has workers on any machine.
POOL_THREADS = 4


def _cpp_dct2(x, threads):
    out = torch.empty_like(x)
    _cpp._dtt.dtt(x, out, x.dim() - 1, "dct2", False, threads)
    return out


def _cpp_dct2_in_forked_child(x):
    # torch's own threads are not fork-safe on Linux, where they are GNU
    # OpenMP's: a forked child that uses them, even to send back its result,
    # hangs (GCC bug 58378). So torch runs serially here, as in PyTorch's
    # DataLoader workers, and only orthel's pool runs threads.
    torch.set_num_threads(1)
    return _cpp_dct2(x, POOL_THREADS)


@needs_cpp
@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="no fork on this platform",
)
def test_forked_child_can_use_the_thread_pool():
    x = random((64, 4096))
    expected = _cpp_dct2(x, POOL_THREADS)  # starts the pool's workers here
    with multiprocessing.get_context("fork").Pool(1) as pool:
        actual = pool.apply_async(_cpp_dct2_in_forked_child, (x,)).get(timeout=60)
    assert torch.equal(actual, expected)


# Strided tensors in the C++ op and its binding.


@needs_cpp
def test_cpp_output_keeps_a_dense_input_layout():
    x = random((6, 7, 8)).permute(2, 0, 1)
    out = _op.dtt(x, 1, "dct2", False)
    assert out.stride() == x.stride()  # neither side was copied
    assert torch.allclose(out, D.dct2(x.contiguous(), 1, backend="torch"))


@needs_cpp
def test_cpp_binding_writes_through_output_strides():
    x = random((6, 8))
    out = torch.full((8, 6), float("nan"), dtype=torch.float64).t()
    _cpp._dtt.dtt(x, out, 1, "dst2", False, 1)
    assert torch.allclose(out, D.dst2(x, 1, backend="torch"))


@needs_cpp
def test_cpp_binding_rejects_overlapping_output():
    x = random((4, 8))
    out = torch.empty(8, dtype=torch.float64).expand(4, 8)
    with pytest.raises(ValueError, match="must not share memory"):
        _cpp._dtt.dtt(x, out, 1, "dct2", False, 1)


@needs_cpp
def test_cpp_binding_rejects_mismatched_output():
    x = random((4, 8))
    with pytest.raises(ValueError, match="same shape"):
        _cpp._dtt.dtt(x, torch.empty(4, 9, dtype=torch.float64), 1, "dct2", False, 1)
    with pytest.raises(ValueError, match="same dtype"):
        _cpp._dtt.dtt(x, torch.empty(4, 8, dtype=torch.float32), 1, "dct2", False, 1)


@needs_cpp
@pytest.mark.parametrize("op", ["dct1", "dst2", "idct3", "dst4"])
def test_cpp_op_passes_opcheck_on_strided_inputs(op):
    base = random((8, 5, 6))
    for x in (base.permute(2, 0, 1), base[::2, :, 1:]):
        x = x.detach().requires_grad_()
        torch.library.opcheck(_op.dtt, (x, 1, op, False))
        torch.library.opcheck(_op.dtt, (x, 0, op, True))


@needs_cpp
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize(("op", "n"), valid_cases(OPS, [8, 13, 16, 24, 100, 1024]))
def test_cpp_matches_torch_on_full_blocks(op, n, dtype):
    # 19 lines: two full blocks of 8 (tiled gather and scatter where the lines
    # are contiguous, for float32 on NEON) and 3 left over; n not a multiple of 8 leaves a partial
    # tile. Also along the first dimension, where lines are strided.
    x = random((19, n))
    tol = transform_tolerance(dtype, n)
    for dim, data in ((1, x), (0, x.t().contiguous())):
        expected = getattr(D, op)(data, dim, backend="torch")
        actual = getattr(D, op)(data.to(dtype), dim, backend="cpp").double()
        assert (actual - expected).abs().max() <= tol * expected.abs().max()


def _stub_names(path):
    """Each top-level function's parameter names, and the other top-level names."""
    names = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.FunctionDef):
            names[node.name] = [arg.arg for arg in node.args.args]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] = None
    return names


@needs_cpp
def test_stub_matches_the_extension(tmp_path):
    # _dtt.pyi is written by hand (it types arrays as torch tensors); its
    # names must match the stub nanobind generates from the extension.
    generated = tmp_path / "_dtt.pyi"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nanobind.stubgen",
            "-m",
            "orthel.transforms._dtt",
            "-q",
            "-o",
            str(generated),
        ],
        check=True,
    )
    written = Path(_cpp.__file__).with_name("_dtt.pyi")

    assert _stub_names(written) == _stub_names(generated)
