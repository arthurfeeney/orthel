"""Backend settings per device, and dispatch among an operation's backends.

Uses a made-up operation, so it does not depend on any of orthel's own.
"""

import warnings

import orthel.backend
import pytest
import torch
import torch._dynamo.utils
from conftest import available_devices
from orthel.backend import (
    Implementation,
    available_backends,
    dispatch,
    get_backend,
    set_backend,
    use_backend,
)

needs_cpp = pytest.mark.skipif(
    "cpp" not in available_backends(), reason="C++ backend not built"
)


@pytest.fixture(autouse=True)
def reset_backends():
    """These tests set backends themselves: start each from the default."""
    yield
    set_backend("auto")


# Selecting a backend.


def test_default_backend_is_auto():
    assert get_backend() == "auto"


def test_torch_is_always_available():
    assert "torch" in available_backends()


def test_set_backend_changes_default():
    try:
        set_backend("torch")
        assert get_backend() == "torch"
    finally:
        set_backend("auto")
    assert get_backend() == "auto"


# Backends per device.


def test_available_backends_per_device():
    assert set(available_backends("cpu")) <= set(available_backends())
    assert available_backends(torch.device("cpu")) == available_backends("cpu")
    # "metal" runs on MPS only; only "torch" runs on other devices.
    assert set(available_backends("mps")) <= {"torch", "metal"}
    assert "metal" not in available_backends("cpu")
    assert available_backends("cuda") == ("torch",)


def test_default_backend_is_auto_on_every_device():
    for device in ("cpu", "mps", torch.device("cuda")):
        assert get_backend(device) == "auto"


@needs_cpp
def test_set_backend_cpp_only_sets_cpu():
    set_backend("cpp")
    assert get_backend("cpu") == "cpp"
    assert get_backend("mps") == "auto"


def test_set_backend_for_one_device():
    set_backend("torch", device="mps")
    assert get_backend("mps") == "torch"
    assert get_backend(torch.device("mps")) == "torch"
    assert get_backend("cpu") == "auto"


@needs_cpp
def test_backend_for_every_device_replaces_per_device_settings():
    set_backend("cpp")
    set_backend("torch", device="mps")
    set_backend("torch")
    assert get_backend("cpu") == get_backend("mps") == "torch"
    set_backend("auto")
    assert get_backend("cpu") == get_backend("mps") == "auto"


@needs_cpp
def test_set_backend_rejects_device_it_does_not_run_on():
    with pytest.raises(ValueError, match="does not run on mps"):
        set_backend("cpp", device="mps")
    with pytest.raises(ValueError, match="does not run on cuda"):
        with use_backend("cpp", device=torch.device("cuda:1")):
            pass
    assert get_backend("mps") == get_backend("cuda") == "auto"


@needs_cpp
def test_use_backend_restores_every_device():
    set_backend("torch", device="mps")
    with use_backend("cpp"):
        with use_backend("torch"):
            assert get_backend("cpu") == get_backend("mps") == "torch"
        assert get_backend("cpu") == "cpp"
        assert get_backend("mps") == "torch"
    assert get_backend("cpu") == "auto"
    assert get_backend("mps") == "torch"


def test_use_backend_restores_previous_on_error():
    with pytest.raises(RuntimeError, match="boom"):
        with use_backend("torch"):
            assert get_backend() == "torch"
            raise RuntimeError("boom")
    assert get_backend() == "auto"


# dispatch, on a made-up operation: x * scale, tagged with the backend.

OP = (
    Implementation(
        backend="cpp",
        needs="a float64 CPU tensor",
        apply=lambda x, scale: ("cpp", x * scale),
        supports=lambda x, scale: x.dtype == torch.float64,
        is_fast=lambda x, scale: x.numel() >= 4,
    ),
    Implementation(
        backend="torch",
        needs="any tensor",
        apply=lambda x, scale: ("torch", x * scale),
    ),
)


@needs_cpp
@pytest.mark.parametrize(
    "x, expected",
    [
        (torch.ones(4, dtype=torch.float64), "cpp"),
        (torch.ones(2, dtype=torch.float64), "torch"),  # not fast
        (torch.ones(4, dtype=torch.float32), "torch"),  # not supported
    ],
)
def test_auto_takes_first_supported_fast_implementation(x, expected):
    name, y = dispatch(OP, x, 3.0)
    assert name == expected and torch.equal(y, 3 * x)


def test_auto_skips_unavailable_backends(monkeypatch):
    monkeypatch.setattr(orthel.backend, "_extension_available", lambda: False)
    assert dispatch(OP, torch.ones(4, dtype=torch.float64), 1.0)[0] == "torch"


# an implementation for every backend, so "auto" asks each backend that runs on
# the device whether it is available
EVERY_BACKEND = tuple(
    Implementation(backend=name, needs="any tensor", apply=lambda x: x + 1)
    for name in ("metal", "cpp", "torch")
)


@pytest.mark.parametrize("device", available_devices())
def test_auto_compiles_without_tracing_the_availability_checks(device, monkeypatch):
    # dynamo warns about each cached function once per process, so a fresh record
    # of its warnings lets this test see any, whatever ran before it
    monkeypatch.setattr(torch._dynamo.utils, "warn_once_cache", set())
    x = torch.ones(4, device=device)
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: dispatch(EVERY_BACKEND, t), fullgraph=True, backend="eager"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert torch.equal(compiled(x), x + 1)
    assert [str(w.message) for w in caught if "lru_cache" in str(w.message)] == []


@needs_cpp
def test_explicit_backend_skips_is_fast():
    x = torch.ones(2, dtype=torch.float64)
    assert dispatch(OP, x, 1.0, backend="cpp")[0] == "cpp"


@needs_cpp
def test_setting_is_used_for_the_tensors_device():
    x = torch.ones(2, dtype=torch.float64)
    with use_backend("cpp"):
        assert dispatch(OP, x, 1.0)[0] == "cpp"
    with use_backend("torch", device="mps"):
        assert dispatch(OP, x, 1.0)[0] == "torch"  # x is on the CPU: auto


@needs_cpp
def test_explicit_backend_that_does_not_support_input_raises():
    with pytest.raises(TypeError, match="cpp backend needs a float64 CPU tensor"):
        dispatch(OP, torch.ones(4, dtype=torch.float32), 1.0, backend="cpp")


@needs_cpp
def test_backend_without_an_implementation_raises():
    torch_only = OP[1:]
    with pytest.raises(NotImplementedError, match="cpp backend does not implement"):
        dispatch(torch_only, torch.ones(4), 1.0, backend="cpp")
    assert dispatch(torch_only, torch.ones(4), 1.0)[0] == "torch"


def test_auto_without_a_fallback_raises():
    cpp_only = OP[:1]
    with pytest.raises(NotImplementedError, match="no backend supports"):
        dispatch(cpp_only, torch.ones(4, dtype=torch.float32), 1.0)


def test_unknown_backend_raises_in_dispatch():
    with pytest.raises(ValueError, match="backend must be one of"):
        dispatch(OP, torch.ones(4), 1.0, backend="fft")
