"""Running numerical tests on every supported device, backend and dtype.

Mark a test (or a module, with ``pytestmark``) with ``@pytest.mark.backends``
to run it once per available (device, backend) pair, such as cpu-torch,
cpu-cpp and mps-torch. The test gets the pair from the ``device`` and
``backend`` fixtures, with that backend selected for that device. A marked
test that takes a ``dtype`` argument is parametrized over (device, backend,
dtype) triples instead: float64 and float32 by default, narrowed with
``@pytest.mark.backends(dtypes=[...])``. ``@pytest.mark.backends(devices=[...])``
limits the devices, and ``@pytest.mark.float64`` limits a test without a
``dtype`` argument to devices that have float64.

Only supported combinations are generated: there is no MPS float64 case to
skip.
"""

from typing import NamedTuple

import pytest
import torch
from orthel.backend import available_backends, use_backend

DTYPES = (torch.float64, torch.float32)
NO_FLOAT64 = {"mps"}


def available_devices():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def supports(device, dtype):
    return not (device in NO_FLOAT64 and dtype == torch.float64)


class Target(NamedTuple):
    device: str
    backend: str


def targets(devices=None):
    return [
        Target(device, backend)
        for device in available_devices()
        if devices is None or device in devices
        for backend in available_backends(device)
    ]


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "backends(devices=None, dtypes=None): run once per supported (device, "
        "backend[, dtype])",
    )
    config.addinivalue_line(
        "markers", "float64: needs float64; only devices with float64 are used"
    )


def pytest_generate_tests(metafunc):
    marker = metafunc.definition.get_closest_marker("backends")
    if marker is None:
        return
    pairs = targets(marker.kwargs.get("devices"))
    if "dtype" in metafunc.fixturenames:
        for param in metafunc.definition.iter_markers("parametrize"):
            names = param.args[0]
            names = names.split(",") if isinstance(names, str) else names
            if "dtype" in (n.strip() for n in names):
                pytest.fail(
                    f"{metafunc.definition.nodeid}: a @pytest.mark.backends test "
                    "gets dtype from conftest; use backends(dtypes=[...]) instead "
                    "of parametrizing dtype",
                    pytrace=False,
                )
        dtypes = marker.kwargs.get("dtypes", DTYPES)
        cases = [(t, d) for t in pairs for d in dtypes if supports(t.device, d)]
        metafunc.parametrize(
            ("target", "dtype"),
            cases,
            indirect=["target"],
            ids=[f"{t.device}-{t.backend}-{str(d)[6:]}" for t, d in cases],
        )
        return
    if metafunc.definition.get_closest_marker("float64"):
        pairs = [t for t in pairs if supports(t.device, torch.float64)]
    metafunc.parametrize(
        "target", pairs, indirect=True, ids=[f"{t.device}-{t.backend}" for t in pairs]
    )


@pytest.fixture(autouse=True)
def target(request):
    """The (device, backend) pair of a marked test, selected while it runs."""
    if not hasattr(request, "param"):
        yield None
        return
    with use_backend(request.param.backend, device=request.param.device):
        yield request.param


@pytest.fixture
def device(target):
    return target.device if target else "cpu"


@pytest.fixture
def backend(target):
    return target.backend if target else None
