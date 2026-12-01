"""Time each transform on each backend.
Since the fast transform (i.e, fast dct) are memory bound, the upper limit
on their performance is a memory copy. So, benchmarks report memory copy
times as well. Results are reported as a multiple of that copy.

``torch.fft.rfft`` along the same dimension is timed as a second baseline.
This maps real-to-complex, so it writes ~2x as much data as a dct/dst.

DCT-I and DST-I are timed on node-grid lengths (``n + 1`` and ``n - 1``
points along the transformed dimension). Pass ``--exact-sizes`` to time
every transform on the same shape instead.

Examples:

    uv run python benchmarks/transforms.py --cases 1024x1024@-1 --ops dct2,idct2
    uv run python benchmarks/transforms.py --threads 1,8 --dtype float32
    uv run python benchmarks/transforms.py --device mps --dtype float32
    uv run python benchmarks/transforms.py --csv results.csv
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
from dataclasses import dataclass

import torch
from orthel.backend import available_backends
from orthel.transforms import _cpp
from orthel.transforms import dtt as D
from timers import TIMERS, Timing, timer_for

OPS = [op for k in D.KINDS for op in (k, f"i{k}")]
DEFAULT_CASES = [
    "4096x256@-1",  # many short lines
    "1024x1024@-1",
    "1024x1024@0",  # strided lines
    "64x65536@-1",  # few long lines
    "128x128x128@1",
]
DTYPES = {"float32": torch.float32, "float64": torch.float64}


@dataclass(frozen=True)
class Case:
    """A tensor shape and the dimension to transform."""

    shape: tuple[int, ...]
    dim: int

    @classmethod
    def parse(cls, spec: str) -> Case:
        """Parse ``"1024x1024@-1"``: a shape, then the dimension to transform."""
        shape, _, dim = spec.partition("@")
        return cls(tuple(int(n) for n in shape.split("x")), int(dim or -1))

    def __str__(self) -> str:
        return "x".join(map(str, self.shape)) + f"@{self.dim}"

    def shape_for(self, op: str, exact: bool) -> tuple[int, ...]:
        """The shape to time ``op`` on: node-grid lengths for types I."""
        shape = list(self.shape)
        if not exact and op.endswith("ct1"):
            shape[self.dim] += 1
        elif not exact and op.endswith("st1"):
            shape[self.dim] -= 1
        return tuple(shape)


def fft_library(device: str) -> str:
    """The library ``torch.fft`` uses on ``device``, inferred from torch's build.

    torch does not report it directly: on the CPU it uses MKL when built with
    it and its bundled pocketfft otherwise.
    """
    kind = torch.device(device).type
    if kind == "cpu":
        return "MKL" if torch.backends.mkl.is_available() else "pocketfft"
    if kind == "cuda":
        return "hipFFT" if torch.version.hip else "cuFFT"
    if kind == "mps":
        return "MPSGraph"
    return "unknown"


def run(args: argparse.Namespace) -> list[dict]:
    """Time every op, backend, case and thread count."""
    timer = timer_for(args.device)

    def time(fn, x, threads) -> Timing:
        return timer(
            fn,
            x,
            threads=threads,
            min_run_time=args.min_run_time * 1e3,
            warmup=args.warmup,
            repeats=args.repeats,
        )

    rows = []
    dtype = DTYPES[args.dtype]
    generator = torch.Generator().manual_seed(0)
    for threads in args.threads:
        for case in args.cases:
            copies: dict[tuple[int, ...], Timing] = {}
            rffts: dict[tuple[int, ...], Timing] = {}
            for op in args.ops:
                shape = case.shape_for(op, args.exact_sizes)
                x = torch.randn(shape, dtype=dtype, generator=generator)
                x = x.to(args.device)
                if shape not in copies:
                    copies[shape] = time(torch.clone, x, threads)
                    rffts[shape] = time(
                        lambda t: torch.fft.rfft(t, dim=case.dim), x, threads
                    )
                copy = copies[shape].median
                copy_std = copies[shape].std
                rfft = rffts[shape]
                fn = getattr(D, op)
                row = {
                    "device": args.device,
                    "threads": threads,
                    "case": str(case),
                    "shape": "x".join(map(str, shape)),
                    "dtype": args.dtype,
                    "op": op,
                    "copy_ms": copy,
                    "copy_mean_ms": copies[shape].mean,
                    "copy_std_ms": copy_std,
                    "copy_GBps": 2 * x.nbytes / copy / 1e6,
                    "rfft_ms": rfft.median,
                    "rfft_mean_ms": rfft.mean,
                    "rfft_std_ms": rfft.std,
                    "rfft_x": rfft.median / copy,
                }
                for backend in args.backends:
                    keys = [f"{backend}_{k}" for k in ("ms", "mean_ms", "std_ms", "x")]
                    if backend == "cpp" and not _cpp.is_fast(op, x, case.dim):
                        # Large odd factors are summed directly in O(n^2).
                        row.update(dict.fromkeys(keys))
                        continue
                    timing = time(
                        lambda t, fn=fn, b=backend: fn(t, case.dim, backend=b),
                        x,
                        threads,
                    )
                    row[keys[0]] = timing.median
                    row[keys[1]] = timing.mean
                    row[keys[2]] = timing.std
                    row[keys[3]] = timing.median / copy
                rows.append(row)
                if args.progress:
                    print(".", end="", file=sys.stderr, flush=True)
    if args.progress:
        print(file=sys.stderr)
    return rows


def print_tables(rows: list[dict], backends: list[str]) -> None:
    """One Markdown table per thread count and case."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["threads"], row["case"]), []).append(row)
    for (threads, case), group in groups.items():
        # The copy of the case's own shape (DCT-I and DST-I use their own).
        shape = str(Case.parse(case)).partition("@")[0]
        ref = next((r for r in group if r["shape"] == shape), group[0])
        print(
            f"\n### {case}, {ref['dtype']} on {ref['device']}, {threads} thread(s): "
            f"copy {ref['copy_ms']:.3f} ± {ref['copy_std_ms']:.3f} ms "
            f"({ref['copy_GBps']:.1f} GB/s)\n"
        )
        header = ["op", "shape", "rfft (x copy)"] + [f"{b} (x copy)" for b in backends]
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in group:
            cells = [
                row["op"],
                row["shape"],
                f"{row['rfft_x']:.1f}x ({row['rfft_ms']:.3f} ± {row['rfft_std_ms']:.3f} ms)",
            ]
            for b in backends:
                x, ms, std = row[f"{b}_x"], row[f"{b}_ms"], row[f"{b}_std_ms"]
                cells.append(
                    "slow size" if x is None else f"{x:.1f}x ({ms:.3f} ± {std:.3f} ms)"
                )
            print("| " + " | ".join(cells) + " |")


def main(argv: list[str] | None = None) -> None:
    """Parse the options, run the timings and print or save them."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cases",
        type=lambda s: [Case.parse(c) for c in s.split(",")],
        default=[Case.parse(c) for c in DEFAULT_CASES],
        help="comma-separated SHAPE@DIM, e.g. 1024x1024@-1 (default: a mix)",
    )
    parser.add_argument(
        "--ops",
        type=lambda s: s.split(","),
        default=OPS,
        help="comma-separated transforms (default: all 16)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="device type to time on, e.g. cpu, mps or cuda (default: cpu)",
    )
    parser.add_argument(
        "--backends",
        type=lambda s: s.split(","),
        help="comma-separated backends (default: all available on the device)",
    )
    parser.add_argument("--dtype", choices=DTYPES, default="float64")
    parser.add_argument(
        "--threads",
        type=lambda s: [int(t) for t in s.split(",")],
        default=[torch.get_num_threads()],
        help="comma-separated thread counts (default: torch.get_num_threads())",
    )
    parser.add_argument(
        "--exact-sizes",
        action="store_true",
        help="time DCT-I and DST-I on the case's shape, not node-grid lengths",
    )
    parser.add_argument(
        "--min-run-time",
        type=float,
        default=0.2,
        help="seconds to time each measurement for (default: 0.2)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="untimed calls before each measurement (default: 3)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="timed blocks per measurement, at least; >= 2 (default: 5)",
    )
    parser.add_argument("--csv", help="also write the results to this CSV file")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be at least 0")
    if args.repeats < 2:
        parser.error("--repeats must be at least 2, for a standard deviation")
    for op in args.ops:
        if op not in OPS:
            parser.error(f"unknown op {op!r}; choose from {', '.join(OPS)}")
    if torch.device(args.device).type not in TIMERS:
        parser.error(
            f"no timer for {args.device!r} yet; choose from {', '.join(TIMERS)}"
        )
    try:
        torch.empty(0, device=args.device)
    except (RuntimeError, AssertionError) as e:
        parser.error(f"device {args.device!r} is not usable here: {e}")
    if args.device == "mps" and args.dtype == "float64":
        parser.error("MPS has no float64; pass --dtype float32")
    if args.backends is None:
        args.backends = list(available_backends(args.device))
    for backend in args.backends:
        if backend not in available_backends(args.device):
            parser.error(f"backend {backend!r} is not available on {args.device}")
    args.progress = sys.stderr.isatty()

    print(
        f"torch {torch.__version__}, {platform.platform()}, "
        f"{platform.processor() or platform.machine()}, "
        f"device: {args.device}, backends: {', '.join(args.backends)}, "
        f"torch.fft: {fft_library(args.device)}"
    )
    rows = run(args)
    print_tables(rows, args.backends)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
