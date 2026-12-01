"""Timing utilities for varioes devices. All timings are returned in milliseconds"""

from __future__ import annotations

import contextlib
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Timing:
    """Milliseconds per call, over several timed blocks of calls.

    Attributes:
        mean: The mean over the blocks.
        median: The median over the blocks.
        std: The sample standard deviation over the blocks.
        samples: Each block's milliseconds per call.
        calls: Calls per block.
    """

    mean: float
    median: float
    std: float
    samples: tuple[float, ...]
    calls: int

    @classmethod
    def of(cls, samples: list[float], calls: int) -> Timing:
        """The statistics of ``samples``, each block's milliseconds per call."""
        return cls(
            mean=statistics.fmean(samples),
            median=statistics.median(samples),
            std=statistics.stdev(samples),
            samples=tuple(samples),
            calls=calls,
        )


Timer = Callable[..., Timing]
Block = Callable[[Callable, torch.Tensor, int], float]


@contextlib.contextmanager
def _threads(threads: int | None) -> Iterator[None]:
    previous = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _measure(
    block: Block,
    fn: Callable,
    x: torch.Tensor,
    *,
    threads: int | None,
    min_run_time: float,
    warmup: int,
    repeats: int,
    min_block_time: float,
) -> Timing:
    if warmup < 0:
        raise ValueError(f"warmup must be at least 0, got {warmup}")
    if repeats < 2:
        raise ValueError(f"repeats must be at least 2 for a std, got {repeats}")
    with _threads(threads):
        if warmup:
            block(fn, x, warmup)
        target = max(min_block_time, min_run_time / (2 * repeats))
        calls = 1
        while block(fn, x, calls) < target:
            calls *= 2
        samples, total = [], 0.0
        while total < min_run_time or len(samples) < repeats:
            ms = block(fn, x, calls)
            samples.append(ms / calls)
            total += ms
    return Timing.of(samples, calls)


def _cpu_block(fn: Callable, x: torch.Tensor, calls: int) -> float:
    start = time.perf_counter()
    for _ in range(calls):
        fn(x)
    return (time.perf_counter() - start) * 1e3


def _mps_block(fn: Callable, x: torch.Tensor, calls: int) -> float:
    start = torch.mps.Event(enable_timing=True)
    end = torch.mps.Event(enable_timing=True)
    torch.mps.synchronize()
    start.record()
    for _ in range(calls):
        fn(x)
    end.record()
    torch.mps.synchronize()
    return start.elapsed_time(end)


def time_cpu(
    fn: Callable,
    x: torch.Tensor,
    *,
    threads: int | None = None,
    min_run_time: float = 200.0,
    warmup: int = 3,
    repeats: int = 5,
    min_block_time: float = 1.0,
) -> Timing:
    return _measure(
        _cpu_block,
        fn,
        x,
        threads=threads,
        min_run_time=min_run_time,
        warmup=warmup,
        repeats=repeats,
        min_block_time=min_block_time,
    )


def time_mps(
    fn: Callable,
    x: torch.Tensor,
    *,
    threads: int | None = None,
    min_run_time: float = 200.0,
    warmup: int = 5,
    repeats: int = 10,
    min_block_time: float = 1.0,
) -> Timing:
    return _measure(
        _mps_block,
        fn,
        x,
        threads=threads,
        min_run_time=min_run_time,
        warmup=warmup,
        repeats=repeats,
        min_block_time=min_block_time,
    )


TIMERS: dict[str, Timer] = {"cpu": time_cpu, "mps": time_mps}


def timer_for(device: str | torch.device) -> Timer:
    kind = torch.device(device).type
    if kind not in TIMERS:
        raise NotImplementedError(
            f"no timer for {kind!r} devices yet; have {', '.join(TIMERS)}"
        )
    return TIMERS[kind]
