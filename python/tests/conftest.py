import pytest
from orthel.backend import available_backends, use_backend


@pytest.fixture(autouse=True, params=available_backends("cpu"))
def backend(request):
    """Run every test once per transform backend available on the CPU.

    The tests build CPU tensors; test_transform_devices.py covers other
    devices. A module whose tests choose backends themselves overrides this
    fixture.
    """
    with use_backend(request.param, device="cpu"):
        yield request.param
