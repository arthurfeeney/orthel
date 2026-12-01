---
name: numerics
description: "Review standards for orthel's numerical code: error measures, gradient checks, adversarial inputs, and references for solvers, transforms, and backends. Use when adding or changing solvers, transforms, backends, or numerical tests."
---

# Numerical Code

Use this guide when adding or changing solvers, transforms, backends, or numerical tests. This file defines review standards,
not algorithm or implementation details.

Do not use dense matrices for production transforms or solvers unless the operation is explicitly small;
they are fine as test references.

## PDE Solvers

Prefer backward-error and invariant checks over forward comparison with one reference answer. Depending on the
operation, test normalized reconstruction error, solve residual, symmetry, or structure preservation. 
Express tolerances as named bounds derived from `torch.finfo(dtype).eps`, dimension, and the expected operation count. 
Avoid unexplained decimal literals.

Tests for PDE solvers should additionally check
(1) grid convergence
(2) manufactured solutions, comparing with a known and sufficiently complex analytical solution.

Solvers propagate NaN and infinity: a non-finite value in the input or boundary data gives non-finite values
in the output, never an exception, hang, or silently finite result. Signed zero is not guaranteed, so tests
should not depend on the sign of a zero result.

## Orthogonal Transforms

Prefer backward-error and invariant checks over forward comparison with one reference answer. Though *additionally* 
comparing forward error with a corresponding scipy function may be acceptable. Depending on the
operation, test normalized reconstruction error and residual. Express tolerances as named bounds derived from
`torch.finfo(dtype).eps`, dimension, and the expected operation count. Avoid unexplained decimal literals.

Transforms propagate NaN and infinity: a non-finite value in the input gives non-finite values in the output,
never an exception, hang, or silently finite result. Signed zero is not guaranteed, so tests should not depend
on the sign of a zero result.

## Gradients

Check every differentiable solver and transform with `torch.autograd.gradcheck` and
`torch.autograd.gradgradcheck` in float64, on inputs that exercise each code path (all boundary types and
backends). They compare analytic gradients with finite differences, which needs float64 precision. On devices
without float64, compare gradients with a float64 CPU reference instead.

## Adversarial Inputs

Besides smooth random data, test inputs chosen to stress conditioning, cancellation, and every code path.

PDE solvers:
- Near-resonant shifts: a Helmholtz shift close to minus an eigenvalue, making the operator nearly singular.
- The null space: all-Neumann or all-periodic boundaries, where the constant mode is discarded.
- Highest- and lowest-frequency (Nyquist and constant) modes.
- Strong anisotropy: coefficients or grid spacings that differ by orders of magnitude.
- Rough data: delta functions, discontinuities, and random noise instead of smooth manufactured solutions.
- Large or badly scaled boundary values next to small sources, which cause cancellation when they are lifted
  into the right-hand side.
- float32 on large grids, where rounding error accumulates most.

Orthogonal transforms:
- Alternating signs (the Nyquist mode): maximal cancellation, with the output concentrated in one coefficient.
- Constant vectors: everything lands in coefficient 0, so errors elsewhere show as relative noise.
- A single impulse at the first or last element: exercises end-point weights and flips.
- Huge dynamic range: values near 1e±150 mixed with values of order 1.
- Near-overflow and subnormal values.
- NaN or infinity in one entry: must propagate predictably, without hangs or crashes.
- Sums of a few basis functions with known sparse transforms: every other coefficient should be at rounding level.
- Sizes on each side of every code-path boundary: codelet and radix-4/radix-2 switches, node-grid sizes
  2^k ± 1, and large primes (summed directly, with O(sqrt(n) eps) error).
- Batches that are not a multiple of the kernel's block width, lengths that are not a multiple of its tile
  size, and every stride pattern (contiguous, transposed, sliced, broadcast).
- float32 at large sizes.

## References

Standard references for choosing error measures and adversarial inputs include
(1) Higham's Accuracy and Stability of Numerical Algorithms: backward error and condition numbers (chapter 7)
    and FFT rounding-error analysis (chapter 24).
(2) Golub and Van Loan's Matrix Computations.
(3) LeVeque's Finite Difference Methods for Ordinary and Partial Differential Equations: truncation error,
    consistency, stability, and convergence.
(4) Trefethen and Bau's Numerical Linear Algebra: conditioning, backward stability, and residuals versus errors.
(5) Schatzman, "Accuracy of the discrete Fourier transform and the fast Fourier transform", SIAM J. Sci.
    Comput. (1996): how twiddle-factor accuracy dominates FFT error.
(6) Frigo and Johnson, "The Design and Implementation of FFTW3", Proc. IEEE (2005), and the benchFFT accuracy
    benchmarks: rms relative error against an arbitrary-precision reference over many sizes.
(7) Ergün, "Testing multivariate linear functions: overcoming the generator bottleneck", STOC (1995):
    randomized self-tests (linearity, impulse responses) for linear transforms.
(8) Roache's Verification and Validation in Computational Science and Engineering, and Oberkampf and Roy's
    Verification and Validation in Scientific Computing: the method of manufactured solutions and
    observed-order-of-accuracy checks.
(9) Strang, "The Discrete Cosine Transform", SIAM Review (1999): which boundary conditions correspond to
    which DCT and DST types.

When possible, include a comment citing what an error measure or adversarial input is based on.

## Backends

If an operation has multiple backends, each backends should satisfy similar numerical guarantees. Backends do
not need to be bitwise equivalent, but they should satisfy similar error tolerances
and handle NaN, infinity, signed-zero, or domain semantics in the same way (unless explicitly documented otherwise.)

Higher-level operations like PDE Solvers may not map to an explicit backend, but may invoke operations that support
different backends. These high-level operations should work, and satisfy similar numerical guarantees, with all available 
and compatible combinations of backend and device.
