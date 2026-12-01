"""The ``"metal"`` backend: orthel's Metal kernels on float32 MPS tensors.

The kernels (``cpp/mps/dtt.metal``, installed next to this module) run the
same radix-2 recursions as the C++ backend. They are compiled once with
``torch.mps.compile_shader`` and run on PyTorch's MPS stream. Here each
transform's split tree is flattened into the list of steps the kernels run,
and its recipe (flips, sign alternation, end-point weights and scale) into
per-point load and store factors, both cached per length.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from importlib import resources
from importlib.abc import Traversable
from typing import Any

import torch

from . import _cpp

DTYPES = (torch.float32,)
# Lines up to these lengths run in threadgroup memory; longer ones in device
# memory. Keep in sync with the instantiations in dtt.metal.
THREADGROUP_LENGTHS = (256, 1024, 2048)
# Direct sums keep a length x length table up to this length and compute the
# entries above, as in the C++ backend.
MAX_TABLE = 256
MAX_THREADS = 256
# Power-of-two dct2, idct2 and dct4 of these lengths run as codelets, one line
# per thread in registers. Keep in sync with dtt.metal.
CODELET_LENGTHS = (2, 4, 8, 16, 32)
CODELET_THREADS = 64
# Power-of-two dct2, idct2 and dct4 of these lengths run as team kernels: a
# team of length / TEAM_SEGMENT threads per line, in threadgroups of
# TEAM_THREADS threads. Keep in sync with dtt.metal.
TEAM_LENGTHS = (64, 128, 256, 512, 1024)
TEAM_SEGMENT = 32
TEAM_THREADS = 128
# Ints per group (see Group in dtt.metal).
GROUP_FIELDS = 13

# Keep in sync with the enums in dtt.metal.
_PHASES = {"copy": 0, "leaf": 1, "pre": 2, "post": 3}
_KINDS = {"dct1": 0, "dst1": 1, "dct2": 2, "idct2": 3, "dct4": 4}

# The kernel each transform runs, before its recipe's flips and factors.
_KERNEL_OF = {
    **dict.fromkeys(("dct1", "idct1"), "dct1"),
    **dict.fromkeys(("dst1", "idst1"), "dst1"),
    **dict.fromkeys(("dct2", "idct3", "dst2", "idst3"), "dct2"),
    **dict.fromkeys(("idct2", "dct3", "idst2", "dst3"), "idct2"),
    **dict.fromkeys(("dct4", "idct4", "dst4", "idst4"), "dct4"),
}


def _shader_source() -> Traversable:
    return resources.files("orthel.transforms") / "dtt.metal"


@functools.cache
def available() -> bool:
    """Whether the Metal kernels can run here: an MPS device and the shader."""
    return (
        torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
        and _shader_source().is_file()
    )


def supports(x: torch.Tensor) -> bool:
    return x.device.type == "mps" and x.dtype in DTYPES


# Which kernels "auto" may choose, from benchmarks against the torch backend
# on MPS (6-11x a memory copy): the codelets (about 1x) and the team kernels
# (about 1.2-3x) always, and the step kernels (16-50x) only with AUTO set.
AUTO = False


def _is_codelet(op: str, length: int) -> bool:
    return _KERNEL_OF[op] in ("dct2", "idct2", "dct4") and length in CODELET_LENGTHS


def _is_team(op: str, length: int) -> bool:
    return _KERNEL_OF[op] in ("dct2", "idct2", "dct4") and length in TEAM_LENGTHS


def is_fast(op: str, x: torch.Tensor, dim: int) -> bool:
    length = x.shape[dim]
    if _is_codelet(op, length) or _is_team(op, length):
        return True
    # The same splits as the C++ backend, so the same direct sums.
    return AUTO and _cpp.max_direct_size(op, length) <= _cpp.AUTO_MAX_DIRECT


@functools.cache
def _library() -> Any:  # torch's stubs do not declare the library type
    return torch.mps.compile_shader(_shader_source().read_text())


def _cos_pi(numerator: int, denominator: int) -> float:
    return math.cos(math.pi * (numerator % (2 * denominator)) / denominator)


def _sin_pi(numerator: int, denominator: int) -> float:
    return math.sin(math.pi * (numerator % (2 * denominator)) / denominator)


def _entry(kind: str, length: int, row: int, col: int) -> float:
    """Entry (row, col) of a kernel's matrix, as in cpp/cpu/dtt.hpp."""
    if kind == "dct2":
        return _cos_pi(row * (2 * col + 1), 2 * length)
    if kind == "idct2":
        weight = 1.0 if col == 0 else 2.0
        return weight / length * _cos_pi(col * (2 * row + 1), 2 * length)
    if kind == "dct4":
        return _cos_pi((2 * row + 1) * (2 * col + 1), 4 * length)
    if kind == "dct1":
        weight = 0.5 if col in (0, length - 1) else 1.0
        return weight * _cos_pi(row * col, length - 1)
    return _sin_pi((row + 1) * (col + 1), length + 1)


def _splits(kind: str, length: int) -> bool:
    if kind in ("dct2", "idct2", "dct4"):
        return length >= 2 and length % 2 == 0
    return length >= 3 and length % 2 == 1


@dataclass(frozen=True)
class _Node:
    kind: str
    length: int
    offset: int
    depth: int
    leaf: bool


@dataclass(frozen=True)
class _Plan:
    """A transform's steps, as runs of equal nodes (see ``Group`` in dtt.metal).

    ``groups`` holds 13 ints per group; ``group_ends[s]`` is where step ``s``'s
    groups end. ``kinds`` holds each grouped node's kernel.
    """

    groups: tuple[int, ...]
    group_ends: tuple[int, ...]
    kinds: tuple[int, ...]
    coefficients: tuple[float, ...]


def _children(node: _Node) -> list[tuple[str, int, int]]:
    """(kind, length, offset) of each child, as split in cpp/cpu/dtt.hpp."""
    length, offset = node.length, node.offset
    if node.kind in ("dct2", "idct2", "dct4"):
        half = length // 2
        first = {"dct2": "dct2", "idct2": "idct2", "dct4": "dct2"}[node.kind]
        second = {"dct2": "dct4", "idct2": "dct4", "dct4": "dct2"}[node.kind]
        return [(first, half, offset), (second, half, offset + half)]
    if node.kind == "dct1":  # length = 2 half + 1
        half = (length - 1) // 2
        return [("dct1", half + 1, offset), ("idct2", half, offset + half + 1)]
    half = (length + 1) // 2  # dst1: length = 2 half - 1
    return [("idct2", half, offset), ("dst1", half - 1, offset + half)]


def _items_per_node(phase: str, node: _Node) -> int:
    if phase == "leaf":
        return node.length  # one per output row
    if node.kind == "dct1":
        return (node.length - 1) // 2 + 1
    if node.kind == "dst1":
        return (node.length + 1) // 2
    return node.length // 2


@functools.cache
def _plan(kernel: str, length: int) -> _Plan:
    nodes: list[_Node] = []

    def visit(kind: str, size: int, offset: int, depth: int) -> None:
        node = _Node(kind, size, offset, depth, leaf=not _splits(kind, size))
        nodes.append(node)
        if not node.leaf:
            for child in _children(node):
                visit(*child, depth + 1)

    visit(kernel, length, 0, 0)

    coefficients: list[float] = []
    starts: dict[tuple[str, int], int] = {}

    def table(key: tuple[str, int], values: list[float]) -> int:
        if key not in starts:
            starts[key] = len(coefficients)
            coefficients.extend(values)
        return starts[key]

    def node_coefficients(phase: str, node: _Node) -> int:
        """Where a dct4 node's rotation or a leaf's table starts; -1 for none."""
        size = node.length
        if phase == "pre" and node.kind == "dct4":
            count = size // 2
            values = [_cos_pi(2 * j + 1, 4 * size) for j in range(count)]
            values += [_sin_pi(2 * j + 1, 4 * size) for j in range(count)]
            return table(("rotation", size), values)
        if phase == "leaf" and size <= MAX_TABLE:
            values = [
                _entry(node.kind, size, r, c) for r in range(size) for c in range(size)
            ]
            return table((node.kind, size), values)
        return -1

    # Each step: the nodes it works on, and the points it copies through.
    steps: list[tuple[str, list[_Node], list[int]]] = []

    def finished(depth: int) -> list[int]:
        """Points of leaves no deeper than ``depth``, which a step copies through."""
        return [
            position
            for node in nodes
            if node.leaf and node.depth <= depth
            for position in range(node.offset, node.offset + node.length)
        ]

    internal = [node for node in nodes if not node.leaf]
    depths = range(max((node.depth for node in internal), default=-1) + 1)
    for depth in depths:
        level = [node for node in internal if node.depth == depth]
        steps.append(("pre", level, finished(depth)))
    steps.append(("leaf", [node for node in nodes if node.leaf], []))
    for depth in reversed(depths):
        level = [node for node in internal if node.depth == depth]
        steps.append(("post", level, finished(depth)))

    groups: list[int] = []
    group_ends = [0]
    kinds: list[int] = []
    for phase, step_nodes, copies in steps:
        items = 0
        # Runs of adjacent nodes with the same length and items per node.
        runs: list[list[_Node]] = []
        for node in sorted(step_nodes, key=lambda n: n.offset):
            last = runs[-1][-1] if runs else None
            if (
                last is not None
                and node.offset == last.offset + last.length
                and node.length == last.length
                and _items_per_node(phase, node) == _items_per_node(phase, last)
            ):
                runs[-1].append(node)
            else:
                runs.append([node])
        for run in runs:
            first = run[0]
            per_node = _items_per_node(phase, first)
            items += per_node * len(run)
            by_kind = [-1] * len(_KINDS)
            for node in run:
                by_kind[_KINDS[node.kind]] = node_coefficients(phase, node)
            groups += [
                _PHASES[phase],
                first.length,
                first.offset,
                first.length,
                len(run),
            ]
            groups += [per_node, items, len(kinds), *by_kind]
            kinds += [_KINDS[node.kind] for node in run]
        # Runs of adjacent copied points.
        copy_runs: list[list[int]] = []
        for position in sorted(copies):
            if copy_runs and position == copy_runs[-1][-1] + 1:
                copy_runs[-1].append(position)
            else:
                copy_runs.append([position])
        for run in copy_runs:
            items += len(run)
            groups += [_PHASES["copy"], 1, run[0], 1, len(run), 1, items, -1]
            groups += [-1] * len(_KINDS)
        group_ends.append(len(groups) // GROUP_FIELDS)
    return _Plan(tuple(groups), tuple(group_ends), tuple(kinds), tuple(coefficients))


@functools.cache
def _plan_tensors(
    kernel: str, length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    plan = _plan(kernel, length)
    groups = torch.tensor(plan.groups, dtype=torch.int32, device=device)
    group_ends = torch.tensor(plan.group_ends, dtype=torch.int32, device=device)
    # Never an empty buffer, which Metal cannot bind.
    kinds = torch.tensor(plan.kinds or (0,), dtype=torch.uint8, device=device)
    coefficients = torch.tensor(plan.coefficients or (0.0,), device=device)
    return groups, group_ends, kinds, coefficients


@functools.cache
def _rotations(device: torch.device) -> torch.Tensor:
    """For each power of two L up to 1024, from L - 2: cos then sin of pi (2j + 1) / 4L, j < L / 2."""
    values: list[float] = []
    for size in CODELET_LENGTHS + TEAM_LENGTHS:
        count = size // 2
        values += [_cos_pi(2 * j + 1, 4 * size) for j in range(count)]
        values += [_sin_pi(2 * j + 1, 4 * size) for j in range(count)]
    return torch.tensor(values, device=device)


@functools.cache
def _recipe(
    op: str, length: int, transpose: bool, device: torch.device
) -> tuple[str, bool, bool, torch.Tensor]:
    """The kernel, load and store flips, and load then store factors for ``op``.

    As ``recipe`` in cpp/cpu/dtt.hpp, including the transposes for autograd.
    """
    pre = post = "none"
    points = float(length)
    scale = 1.0
    if op == "idct1":
        scale = 2 / (points - 1)
    if op == "idst1":
        scale = 2 / (points + 1)
    if op == "dst2":
        pre, post = "alt", "flip"
    if op == "idst2":
        pre, post = "flip", "alt"
    if op == "dct3":
        scale = points / 2
    if op == "idct3":
        scale = 2 / points
    if op == "dst3":
        pre, post, scale = "flip", "alt", points / 2
    if op == "idst3":
        pre, post, scale = "alt", "flip", 2 / points
    if op == "idct4":
        scale = 2 / points
    if op in ("dst4", "idst4"):
        pre, post = "flip", "alt"
    if op == "idst4":
        scale = 2 / points
    # The kernels compute half of SciPy's unnormalised transforms.
    scale *= 0.5 if op[0] == "i" else 2.0

    kernel = _KERNEL_OF[op]
    load, store = pre, post
    load_first = load_last = store_first = store_last = 1.0
    if transpose:
        load, store = store, load
        if kernel == "dct1":
            load_first = load_last = 2.0
            store_first = store_last = 0.5
        elif kernel == "dct2":
            kernel = "idct2"
            load_first = 2.0
            scale *= points / 2
        elif kernel == "idct2":
            kernel = "dct2"
            store_first = 0.5
            scale *= 2 / points

    def factors(alternate: bool, first: float, last: float, base: float) -> list[float]:
        values = [-base if alternate and j % 2 else base for j in range(length)]
        values[0] *= first
        values[-1] *= last
        return values

    load_factors = factors(load == "alt", load_first, load_last, 1.0)
    store_factors = factors(store == "alt", store_first, store_last, scale)
    values = torch.tensor(load_factors + store_factors, device=device)
    return kernel, load == "flip", store == "flip", values


@functools.lru_cache(maxsize=256)
def _launch(
    op: str,
    transpose: bool,
    dim: int,
    shape: tuple[int, ...],
    in_strides: tuple[int, ...],
    out_strides: tuple[int, ...],
    device: torch.device,
) -> tuple[Any, tuple[Any, ...], dict[str, int], bool]:
    """Everything a call with this layout needs, cached per layout.

    Returns the kernel, its arguments after ``(out, x)``, its launch size, and
    whether it needs scratch, so a repeated call does no Python work but a
    lookup.
    """
    length = shape[dim]
    kernel, load_flip, store_flip, factors = _recipe(op, length, transpose, device)
    others = [d for d in range(len(shape)) if d != dim]
    lines = math.prod(shape[d] for d in others)
    library = _library()

    def layout(count: int) -> list[int]:
        # A list, passed as constant data: creating a tensor would cost more
        # than the transform of a small input.
        return (
            [length, in_strides[dim], out_strides[dim], load_flip, store_flip, count]
            + [len(others)]
            + [shape[d] for d in others]
            + [in_strides[d] for d in others]
            + [out_strides[d] for d in others]
        )

    if _is_codelet(op, length):
        blocks = -(-lines // CODELET_THREADS)
        args = (layout(lines), _rotations(device), factors, _KINDS[kernel])
        size = {"threads": blocks * CODELET_THREADS, "group_size": CODELET_THREADS}
        return getattr(library, f"dtt_codelet_{length}"), args, size, False
    if _is_team(op, length):
        lines_per_group = TEAM_THREADS * TEAM_SEGMENT // length
        blocks = -(-lines // lines_per_group)
        args = (layout(lines), _rotations(device), factors)
        size = {"threads": blocks * TEAM_THREADS, "group_size": TEAM_THREADS}
        return getattr(library, f"dtt_team_{length}_{kernel}"), args, size, False
    groups, group_ends, kinds, coefficients = _plan_tensors(kernel, length, device)
    threads = min(MAX_THREADS, max(32, 1 << max(0, (length - 1) // 2).bit_length()))
    args = (
        layout(len(group_ends) - 1),
        groups,
        group_ends,
        kinds,
        coefficients,
        factors,
    )
    size = {"threads": lines * threads, "group_size": threads}
    fits = [limit for limit in THREADGROUP_LENGTHS if length <= limit]
    if fits:
        return getattr(library, f"dtt_threadgroup_{fits[0]}"), args, size, False
    return library.dtt_device, args, size, True


def transform(x: torch.Tensor, dim: int, op: str, transpose: bool) -> torch.Tensor:
    """Transform ``op`` (or its transpose) of the float32 MPS tensor ``x`` along ``dim >= 0``."""
    out = torch.empty_like(x)
    if out.numel() == 0:
        return out
    kernel_fn, args, size, needs_scratch = _launch(
        op, transpose, dim, tuple(x.shape), x.stride(), out.stride(), x.device
    )
    if needs_scratch:
        scratch = torch.empty(2 * x.numel(), dtype=x.dtype, device=x.device)
        kernel_fn(out, x, *args, scratch, **size)
    else:
        kernel_fn(out, x, *args, **size)
    return out
