# AGENTS.md

## Project goals

`orthel` is a PyTorch utility library for constant-coefficient elliptic PDE solvers
and orthogonal transforms. 

Code should remain easy to use in machine learning workflows, preserve
PyTorch autograd support, and work with `torch.compile` where practical.

## Repository layout

- `python/orthel/`: importable `orthel` package.
- `python/orthel/backend.py`: backend selection for any operation: which
  devices each backend (`"torch"`, `"cpp"`, `"metal"`) runs on, the
  per-device settings and `dispatch` among an operation's implementations.
- `python/orthel/transforms/`: orthogonal transforms. `dtt.py` is the public
  API; it lists its implementations, `"torch"` (`_torch.py`, built on
  `torch.fft`, any device), `"cpp"` (`_cpp.py`, CPU) and `"metal"`
  (`_metal.py`, MPS), and dispatches to one. The C++ and Metal kernels run
  through one torch op, `orthel::dtt` in `_op.py`, which adds autograd,
  forward-mode AD and `torch.func` support.
- `cpp/`: the C++ backend, built by `CMakeLists.txt` into
  `orthel.transforms._dtt`. `module.cpp` holds the nanobind bindings;
  `cpp/cpu/` holds CPU-only code: the DCT/DST kernels (`dtt.hpp`, no FFT),
  their fixed-size codelets (`dtt_codelets.hpp`), both written with Highway
  (fetched by CMake), and the thread pool they run on (`thread_pool.hpp`). The
  C++ is C++20: use `<numbers>` for constants such as pi rather than
  hard-coding them. `cpp/config.hpp` detects the compiler, OS and hardware as
  `ORTHEL_*` macros; check those instead of raw compiler macros.
  `cpp/mps/dtt.metal` holds the Metal kernels for Apple GPUs. It is
  installed next to `_metal.py` by CMake and compiled at run time with
  `torch.mps.compile_shader`.
- `python/tests/`: unit tests collected by pytest.
- `python/tests/integration/`: grid-convergence studies not collected by pytest.
- `benchmarks/`: timing scripts, not collected by pytest.
  `benchmarks/transforms.py` times every transform on every backend of a
  device (`--device`, default `cpu`) as a multiple of a memory copy on that
  device, the performance target. `benchmarks/timers.py` holds the timing
  functions, one per device type, since each needs its own method: a wall
  clock on the CPU, and synchronised `torch.mps.Event`s on MPS. They do not
  use `torch.utils.benchmark`.
- `pyproject.toml`: build (scikit-build-core + nanobind) and pytest
  configuration.
- `.github/workflows/tests.yml`: CI test workflow.

The package source root is `python/`; `python/orthel` is the `orthel` module.

## Development

Use uv for environment management, dependency installation, builds, and commands:

```sh
uv sync --locked --group dev
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv build
```

`uv sync` and `uv run` rebuild the C++ extension when files in `cpp/`,
`CMakeLists.txt` or `pyproject.toml` change; a C++ compiler and CMake are
needed. New C++ transforms must match the `"torch"` backend.

The C++ is formatted with clang-format (`.clang-format`) and linted with
clang-tidy (`.clang-tidy`, warnings are errors), both pinned in the dev group:

```sh
git ls-files 'cpp/*' | grep -E '\.(hpp|h|cpp)$' | xargs uv run clang-format --dry-run --Werror
uv run clang-tidy -p build/<wheel_tag> \
  --extra-arg=-I$(uv run python -m nanobind --include_dir) cpp/module.cpp
```

`build/<wheel_tag>` is the build directory holding `compile_commands.json`.
The C++ is header-only, so checking `module.cpp` checks every header. On
macOS also pass `--extra-arg=-isysroot$(xcrun --show-sdk-path)`: the
clang-tidy wheel cannot find the SDK by itself. The nanobind argument is
needed because the build's own copy of nanobind is in a temporary
environment that is deleted after the build.

Before adding or changing an extension op, read `.agents/extensions.md`: how
to wrap it in a `torch.autograd.Function` so autograd, forward-mode AD,
`torch.func` and `torch.compile` all work.

Docstrings in `python/orthel/` use Google style (`Args:`, `Returns:`,
`Raises:`), checked by ruff's pydocstyle rules with the Google convention.
Every function in `python/orthel/` has type annotations (ruff's `ANN`
rules), and pyright checks them (`[tool.pyright]` in `pyproject.toml`). The
C++ extension's types come from the hand-written stub
`python/orthel/transforms/_dtt.pyi`; update it with the bindings in
`cpp/module.cpp` (a test compares it with nanobind's generated stub). Tests
and examples are exempt from the docstring and annotation rules.

## Testing

Before adding or changing tests, read:

- `.agents/testing.md`: where tests go, running numerical tests on every
  device and backend, and numerical assertions.
- `.agents/numerics.md`: error measures, gradient checks, adversarial inputs,
  and references for solvers, transforms, and backends.

Integration convergence studies are excluded from pytest and run directly:

```sh
uv run python python/tests/integration/convergence.py
```
