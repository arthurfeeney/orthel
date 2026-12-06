"""Choosing the backend that runs an operation, per device.

A backend is a family of implementations, each running on some devices (the
tensor's ``device.type``):

* ``"torch"`` is built from PyTorch operations and runs on any device.
* ``"cpp"`` is orthel's C++ extension, on the CPU.
* ``"metal"`` is orthel's Metal kernels, on Apple GPUs (MPS).

The backend is set per device: globally with :func:`set_backend`, for a
block with :func:`use_backend`, or for one call with an operation's
``backend`` argument, which takes precedence. The global setting is shared
by all threads.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

import torch

Backend = Literal["auto", "torch", "cpp", "metal"]

_NAMES = get_args(Backend)


# torch.compile calls the availability checks while tracing and keeps their answers,
# rather than tracing through the caches behind them.
@torch.compiler.assume_constant_result
def _extension_available() -> bool:
    """Whether orthel was installed with its C++ extension."""
    from .transforms import _cpp

    return _cpp.AVAILABLE


@torch.compiler.assume_constant_result
def _metal_available() -> bool:
    """Whether orthel's Metal kernels can run: an MPS device and the shader."""
    from .transforms import _metal

    return _metal.available()


@dataclass(frozen=True)
class _BackendInfo:
    # Device types it runs on; None for any.
    devices: frozenset[str] | None
    available: Callable[[], bool]

    def runs_on(self, device: str) -> bool:
        return self.devices is None or device in self.devices


# Look the availability up at call time, so tests can patch it.
_BACKENDS = {
    "cpp": _BackendInfo(frozenset({"cpu"}), lambda: _extension_available()),
    "metal": _BackendInfo(frozenset({"mps"}), lambda: _metal_available()),
    "torch": _BackendInfo(None, lambda: True),
}

# The backend for each device type set explicitly, and for every other one.
_default: Backend = "auto"
_per_device: dict[str, Backend] = {}


def _device_type(device: str | torch.device) -> str:
    return torch.device(device).type


def available_backends(device: str | torch.device | None = None) -> tuple[str, ...]:
    """The backends available for current ``device``.

    Args:
        device: A device or device type, such as ``"cpu"`` or ``"mps"``.
            ``None`` lists the backends available for any device.

    Returns:
        The names of the available backends, ``"torch"`` first.
    """
    names = [name for name, info in _BACKENDS.items() if info.available()]
    if device is not None:
        device = _device_type(device)
        names = [name for name in names if _BACKENDS[name].runs_on(device)]
    return tuple(sorted(names, key=lambda name: name != "torch"))


def get_backend(device: str | torch.device = "cpu") -> Backend:
    """The backend used on ``device`` when an operation gets no ``backend``.

    Args:
        device: A device or device type.

    Returns:
        The backend's name, or ``"auto"``.
    """
    return _per_device.get(_device_type(device), _default)


def set_backend(name: Backend, device: str | torch.device | None = None) -> None:
    """Use ``name`` for every operation called without ``backend``.

    Args:
        name: The backend, or ``"auto"``.
        device: The device or device type to set it for. ``None`` sets it for
            every device ``name`` runs on: all of them for ``"auto"`` and
            ``"torch"``, the CPU for ``"cpp"`` and MPS for ``"metal"``.

    Raises:
        ValueError: If ``name`` is not a backend, or does not run on
            ``device``.
        RuntimeError: If ``name`` is not available here.
    """
    global _default
    check_backend(name)
    info = _BACKENDS.get(name)
    if device is not None:
        device = _device_type(device)
        if info is not None and not info.runs_on(device):
            raise ValueError(f"the {name} backend does not run on {device}")
        _per_device[device] = name
    elif info is None or info.devices is None:
        _default = name
        _per_device.clear()
    else:
        for device in info.devices:
            _per_device[device] = name


@contextlib.contextmanager
def use_backend(
    name: Backend, device: str | torch.device | None = None
) -> Iterator[None]:
    """Use ``name`` inside a ``with`` block, then restore the previous backends.

    Args:
        name: The backend, or ``"auto"``.
        device: As for :func:`set_backend`.

    Yields:
        Nothing; the backend applies inside the block.
    """
    global _default
    previous = _default, dict(_per_device)
    set_backend(name, device)
    try:
        yield
    finally:
        _default = previous[0]
        _per_device.clear()
        _per_device.update(previous[1])


def check_backend(name: str) -> Backend:
    """Check that ``name`` is a backend that can run here.

    Args:
        name: The backend's name.

    Returns:
        ``name``, as a :data:`Backend`.

    Raises:
        ValueError: If ``name`` is not a backend.
        RuntimeError: If ``name`` is not available, such as ``"cpp"`` when
            the extension is not built.
    """
    if name not in _NAMES:
        raise ValueError(f"backend must be one of {_NAMES}, got {name!r}")
    if name != "auto" and not _BACKENDS[name].available():
        raise RuntimeError(
            f"the {name} backend is not available: orthel was installed "
            "without its C++ extension"
        )
    return cast(Backend, name)


@dataclass(frozen=True)
class Implementation:
    """One backend's implementation of an operation.

    ``supports``, ``is_fast`` and ``apply`` take the operation's input tensor
    followed by its other arguments, as passed to :func:`dispatch`.

    Attributes:
        backend: The backend it belongs to.
        needs: What it needs of the input, for error messages.
        apply: Runs the operation.
        supports: Whether it can run on the input (dtype, layout).
        is_fast: Whether ``"auto"`` should choose it for the input.
    """

    backend: str
    needs: str
    apply: Callable[..., Any]
    supports: Callable[..., bool] = lambda *args: True
    is_fast: Callable[..., bool] = lambda *args: True


def dispatch(
    implementations: Sequence[Implementation],
    x: torch.Tensor,
    *args: Any,
    backend: Backend | None = None,
) -> Any:
    """Run an operation on the backend chosen for ``x``.

    Args:
        implementations: The operation's implementations, in ``"auto"``'s
            order of preference, ending with one that always applies.
        x: The input tensor, whose device selects the backend setting.
        *args: The operation's other arguments.
        backend: The backend for this call, or ``None`` for ``x``'s device's.

    Returns:
        What the chosen implementation returns.

    Raises:
        ValueError: If ``backend`` is not a backend.
        RuntimeError: If ``backend`` is not available here.
        NotImplementedError: If the operation has no implementation for the
            chosen backend.
        TypeError: If the chosen backend does not support ``x``.
    """
    device = x.device.type
    name = get_backend(device) if backend is None else check_backend(backend)
    if name == "auto":
        for impl in implementations:
            info = _BACKENDS[impl.backend]
            if (
                info.runs_on(device)
                and info.available()
                and impl.supports(x, *args)
                and impl.is_fast(x, *args)
            ):
                return impl.apply(x, *args)
        raise NotImplementedError(f"no backend supports {x.dtype} on {x.device}")
    impl = next((i for i in implementations if i.backend == name), None)
    if impl is None:
        raise NotImplementedError(f"the {name} backend does not implement this")
    if not (_BACKENDS[name].runs_on(device) and impl.supports(x, *args)):
        raise TypeError(
            f"the {name} backend needs {impl.needs}, got {x.dtype} on {x.device}"
        )
    return impl.apply(x, *args)
