// Fast DCT/DST without an FFT: real radix-2 recursions down to odd sizes,
// which are summed directly.
//
// Five kernels cover all sixteen transforms in orthel.transforms.dtt:
//
//   dct1   X_k = x_0/2 + (-1)^k x_{n-1}/2 + sum_{0<j<n-1} x_j cos(pi k j / (n-1))
//   dst1   X_k = sum_j x_j sin(pi (k+1)(j+1) / (n+1))
//   dct2   X_k = sum_j x_j cos(pi k (2j+1) / 2n)
//   idct2  the inverse of dct2
//   dct4   X_k = sum_j x_j cos(pi (2k+1)(2j+1) / 4n)
//
// The rest are these with flipped or sign-alternated inputs and outputs and
// a scale factor (see `recipe`). The recipe also doubles every forward
// transform and halves every inverse, giving SciPy's unnormalised
// ("backward") scaling. Even sizes split in half:
//
//   dct2(2m)    dct2(m) of x_j + x_{n-1-j} gives the even outputs and
//               dct4(m) of x_j - x_{n-1-j} the odd ones
//   idct2(2m)   the same steps in reverse, with idct2(m) and dct4(m)
//   dct4(2m)    rotate (x_j, x_{n-1-j}) by pi (2j+1) / 4n, then dct2(m) of
//               each half (the second as a DST-II) and one butterfly
//   dct1(2m+1)  dct1(m+1) of the symmetric part and a DCT-III(m), that is
//               idct2(m), of the rest
//   dst1(2m-1)  dst1(m-1) of the antisymmetric part and a DST-III(m), from
//               idct2(m), of the rest
//
// Every split is orthogonal up to scale, so rounding errors grow like
// O(log n). Lines are transformed Lanes(d) at a time with Highway: a block
// is n lane vectors, vector j holding element j of every line, so each step
// of a kernel is whole-vector arithmetic.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "../math_constants.hpp"
#include "dtt_codelets.hpp"
#include "thread_pool.h"

namespace orthel {

enum class Kernel { Dct1, Dst1, Dct2, Idct2, Dct4 };

// Direct sums keep an n x n table up to this size and recompute entries above.
constexpr std::int64_t kMaxTable = 256;
// dct2, idct2 and dct4 of power-of-two sizes up to this use dtt_codelets.hpp.
constexpr std::int64_t kMaxCodelet = 16;

namespace detail {

// cos(pi p / q) and sin(pi p / q), with p reduced exactly modulo 2q first.
inline double cos_pi(std::int64_t p, std::int64_t q) {
  std::int64_t r = p % (2 * q);
  return std::cos(math::pi<double> * static_cast<double>(r) /
                  static_cast<double>(q));
}
inline double sin_pi(std::int64_t p, std::int64_t q) {
  std::int64_t r = p % (2 * q);
  return std::sin(math::pi<double> * static_cast<double>(r) /
                  static_cast<double>(q));
}

// Entry (row, col) of a kernel's n x n matrix: output row, input col.
inline double entry(Kernel kind, std::int64_t n, std::int64_t row,
                    std::int64_t col) {
  switch (kind) {
    case Kernel::Dct2:
      return cos_pi(row * (2 * col + 1), 2 * n);
    case Kernel::Idct2:
      return (col == 0 ? 1.0 : 2.0) / static_cast<double>(n) *
             cos_pi(col * (2 * row + 1), 2 * n);
    case Kernel::Dct4:
      return cos_pi((2 * row + 1) * (2 * col + 1), 4 * n);
    case Kernel::Dct1:
      return (col == 0 || col == n - 1 ? 0.5 : 1.0) * cos_pi(row * col, n - 1);
    case Kernel::Dst1:
      return sin_pi((row + 1) * (col + 1), n + 1);
  }
  return 0.0;
}

// Whether a kernel of length n runs as a codelet.
inline bool is_codelet(Kernel kind, std::int64_t n) {
  const bool kind_ok =
      kind == Kernel::Dct2 || kind == Kernel::Idct2 || kind == Kernel::Dct4;
  return kind_ok && n >= 2 && n <= kMaxCodelet && (n & (n - 1)) == 0;
}

// Whether a kernel of length n takes a radix-4 step: two of the halvings
// above fused into one pass, splitting into four kernels of length n / 4.
inline bool is_radix4(Kernel kind, std::int64_t n) {
  const bool kind_ok =
      kind == Kernel::Dct2 || kind == Kernel::Idct2 || kind == Kernel::Dct4;
  return kind_ok && n > kMaxCodelet && n % 4 == 0;
}

// Whether a kernel of length n splits in half, as described above.
inline bool splits(Kernel kind, std::int64_t n) {
  switch (kind) {
    case Kernel::Dct2:
    case Kernel::Idct2:
    case Kernel::Dct4:
      return n >= 2 && n % 2 == 0;
    case Kernel::Dct1:  // n = 2m + 1 with m >= 1
    case Kernel::Dst1:  // n = 2m - 1 with m >= 2
      return n >= 3 && n % 2 == 1;
  }
  return false;
}

}  // namespace detail

// One node of a plan: either a direct sum or a split into child plans.
template <class T>
struct Plan {
  Kernel kind;
  std::int64_t n = 0;
  bool direct = false;
  bool codelet = false;   // a power-of-two dct2, idct2 or dct4: no children
  bool radix4 = false;
  std::vector<T> table;   // direct: n x n, empty when n > kMaxTable
  // dct4: the rotation by pi (2j+1) / 4n, j < n / 2. Radix-4 dct2 and idct2:
  // the rotation of their inner dct4 of length n / 2, j < n / 4.
  std::vector<T> cs, sn;
  std::shared_ptr<const Plan> a, b, c;
  std::int64_t work = 0;        // scratch lane vectors needed by run()
  std::int64_t max_direct = 0;  // largest direct sum in the tree
};

template <class T>
std::shared_ptr<const Plan<T>> get_plan(Kernel kind, std::int64_t n);

namespace detail {

template <class T>
std::shared_ptr<const Plan<T>> build_plan(Kernel kind, std::int64_t n) {
  auto p = std::make_shared<Plan<T>>();
  p->kind = kind;
  p->n = n;
  if (is_codelet(kind, n)) {
    p->codelet = true;
    p->max_direct = 1;  // as the recursion it replaces
    return p;
  }
  // cos and sin of pi (2j+1) / 4len for j < count.
  const auto rotation = [&](std::int64_t len, std::int64_t count) {
    p->cs.resize(static_cast<std::size_t>(count));
    p->sn.resize(static_cast<std::size_t>(count));
    for (std::int64_t j = 0; j < count; ++j) {
      p->cs[j] = static_cast<T>(cos_pi(2 * j + 1, 4 * len));
      p->sn[j] = static_cast<T>(sin_pi(2 * j + 1, 4 * len));
    }
  };
  if (is_radix4(kind, n)) {
    p->radix4 = true;
    const std::int64_t q = n / 4;
    switch (kind) {
      case Kernel::Dct2:
        p->a = get_plan<T>(Kernel::Dct2, q);
        p->b = get_plan<T>(Kernel::Dct4, q);
        rotation(n / 2, q);
        break;
      case Kernel::Idct2:
        p->a = get_plan<T>(Kernel::Idct2, q);
        p->b = get_plan<T>(Kernel::Dct4, q);
        p->c = get_plan<T>(Kernel::Dct2, q);
        rotation(n / 2, q);
        break;
      default:  // Dct4
        p->a = get_plan<T>(Kernel::Dct2, q);
        p->b = get_plan<T>(Kernel::Dct4, q);
        rotation(n, n / 2);
        break;
    }
  } else if (!splits(kind, n)) {
    p->direct = true;
    p->work = n;
    p->max_direct = n;
    if (n <= kMaxTable) {
      p->table.resize(static_cast<std::size_t>(n * n));
      for (std::int64_t r = 0; r < n; ++r)
        for (std::int64_t c = 0; c < n; ++c)
          p->table[r * n + c] = static_cast<T>(entry(kind, n, r, c));
    }
    return p;
  } else {
    switch (kind) {
    case Kernel::Dct2:
      p->a = get_plan<T>(Kernel::Dct2, n / 2);
      p->b = get_plan<T>(Kernel::Dct4, n / 2);
      break;
    case Kernel::Idct2:
      p->a = get_plan<T>(Kernel::Idct2, n / 2);
      p->b = get_plan<T>(Kernel::Dct4, n / 2);
      break;
    case Kernel::Dct4:
      p->a = get_plan<T>(Kernel::Dct2, n / 2);
      rotation(n, n / 2);
      break;
    case Kernel::Dct1:
      p->a = get_plan<T>(Kernel::Dct1, (n - 1) / 2 + 1);
      p->b = get_plan<T>(Kernel::Idct2, (n - 1) / 2);
      break;
    case Kernel::Dst1:
      p->a = get_plan<T>(Kernel::Dst1, (n + 1) / 2 - 1);
      p->b = get_plan<T>(Kernel::Idct2, (n + 1) / 2);
      break;
    }
  }
  std::int64_t child_work = 0;
  for (const auto* child : {&p->a, &p->b, &p->c}) {
    if (!*child) continue;
    child_work = std::max(child_work, (*child)->work);
    p->max_direct = std::max(p->max_direct, (*child)->max_direct);
  }
  p->work = n + child_work;
  return p;
}

// Transform the block x (n positions) in place, using w for scratch.
template <class T>
void run(const Plan<T>& p, T* x, T* w);

template <class T>
void run_direct(const Plan<T>& p, T* x, T* w) {
  constexpr std::int64_t K = kVectors<T>;
  const Tag<T> d;
  const std::int64_t n = p.n;
  if (n == 1) {
    const auto c = hn::Set(d, p.table[0]);
    for (std::int64_t s = 0; s < K; ++s)
      block_store(hn::Mul(c, block_load(x, 0, s)), x, 0, s);
    return;
  }
  std::copy(x, x + n * width<T>(), w);
  for (std::int64_t r = 0; r < n; ++r)
    for (std::int64_t s = 0; s < K; ++s) {
      auto acc = hn::Zero(d);
      for (std::int64_t c = 0; c < n; ++c) {
        const T m = p.table.empty() ? static_cast<T>(entry(p.kind, n, r, c))
                                    : p.table[r * n + c];
        acc = hn::MulAdd(hn::Set(d, m), block_load(w, c, s), acc);
      }
      block_store(acc, x, r, s);
    }
}

template <class T>
void run_dct2(const Plan<T>& p, T* x, T* w) {
  constexpr std::int64_t K = kVectors<T>;
  const std::int64_t n = p.n, m = n / 2, W = width<T>();
  T* u = w;
  T* v = w + m * W;
  for (std::int64_t j = 0; j < m; ++j)
    for (std::int64_t s = 0; s < K; ++s) {
      const auto lo = block_load(x, j, s), hi = block_load(x, n - 1 - j, s);
      block_store(hn::Add(lo, hi), u, j, s);
      block_store(hn::Sub(lo, hi), v, j, s);
    }
  run(*p.a, u, w + n * W);
  run(*p.b, v, w + n * W);
  for (std::int64_t q = 0; q < m; ++q)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(block_load(u, q, s), x, 2 * q, s);
      block_store(block_load(v, q, s), x, 2 * q + 1, s);
    }
}

template <class T>
void run_idct2(const Plan<T>& p, T* x, T* w) {
  constexpr std::int64_t K = kVectors<T>;
  const Tag<T> d;
  const std::int64_t n = p.n, m = n / 2, W = width<T>();
  T* u = w;
  T* v = w + m * W;
  for (std::int64_t q = 0; q < m; ++q)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(block_load(x, 2 * q, s), u, q, s);
      block_store(block_load(x, 2 * q + 1, s), v, q, s);
    }
  run(*p.a, u, w + n * W);
  run(*p.b, v, w + n * W);
  // x_j = (u_j + v_j) / 2 and x_{n-1-j} = (u_j - v_j) / 2, with
  // v = (2 / m) dct4(odd outputs).
  const auto half = hn::Set(d, T(0.5));
  const auto sm = hn::Set(d, T(1) / static_cast<T>(m));
  for (std::int64_t j = 0; j < m; ++j)
    for (std::int64_t s = 0; s < K; ++s) {
      const auto hu = hn::Mul(half, block_load(u, j, s));
      const auto sv = hn::Mul(sm, block_load(v, j, s));
      block_store(hn::Add(hu, sv), x, j, s);
      block_store(hn::Sub(hu, sv), x, n - 1 - j, s);
    }
}

// The rotation of dct4 at row j: (c x_j + s x_{n-1-j}) and, negated on odd
// rows so that dct2 of it gives the DST-II reversed, (c x_{n-1-j} - s x_j).
template <class T>
HWY_INLINE void rotate(const Plan<T>& p, std::int64_t j, hn::Vec<Tag<T>> lo,
                       hn::Vec<Tag<T>> hi, hn::Vec<Tag<T>>& a,
                       hn::Vec<Tag<T>>& b) {
  const Tag<T> d;
  const T sign = (j % 2) ? T(-1) : T(1);
  a = hn::MulAdd(hn::Set(d, p.cs[j]), lo, hn::Mul(hn::Set(d, p.sn[j]), hi));
  b = hn::MulSub(hn::Set(d, sign * p.cs[j]), hi,
                 hn::Mul(hn::Set(d, sign * p.sn[j]), lo));
}

template <class T>
void run_dct4(const Plan<T>& p, T* x, T* w) {
  constexpr std::int64_t K = kVectors<T>;
  const std::int64_t n = p.n, m = n / 2, W = width<T>();
  T* a = w;
  T* b = w + m * W;
  for (std::int64_t j = 0; j < m; ++j)
    for (std::int64_t s = 0; s < K; ++s) {
      hn::Vec<Tag<T>> va, vb;
      rotate(p, j, block_load(x, j, s), block_load(x, n - 1 - j, s), va, vb);
      block_store(va, a, j, s);
      block_store(vb, b, j, s);
    }
  run(*p.a, a, w + n * W);
  run(*p.a, b, w + n * W);
  // With C = dct2(a) and D = dct2(alt b):
  //   X_{2q} = C_q + D_{m-q},   X_{n-1-2q} = C_{m-q} - D_q,
  // where C_m = 0 and D_m = 0 stand for the missing terms at q = 0.
  for (std::int64_t s = 0; s < K; ++s) {
    block_store(block_load(a, 0, s), x, 0, s);
    block_store(hn::Neg(block_load(b, 0, s)), x, n - 1, s);
  }
  for (std::int64_t q = 1; q < m; ++q)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(hn::Add(block_load(a, q, s), block_load(b, m - q, s)), x,
                  2 * q, s);
      block_store(hn::Sub(block_load(a, m - q, s), block_load(b, q, s)), x,
                  n - 1 - 2 * q, s);
    }
}

template <class T>
void run_dct1(const Plan<T>& p, T* x, T* w) {
  // n = N + 1 with N = 2m. Even outputs: dct1(m+1) of u; odd outputs:
  // DCT-III(m) of v, which is (m / 2) idct2(m).
  constexpr std::int64_t K = kVectors<T>;
  const Tag<T> d;
  const std::int64_t n = p.n, N = n - 1, m = N / 2, W = width<T>();
  T* u = w;
  T* v = w + (m + 1) * W;
  for (std::int64_t j = 0; j < m; ++j)
    for (std::int64_t s = 0; s < K; ++s) {
      const auto lo = block_load(x, j, s), hi = block_load(x, N - j, s);
      block_store(hn::Add(lo, hi), u, j, s);
      block_store(hn::Sub(lo, hi), v, j, s);
    }
  for (std::int64_t s = 0; s < K; ++s) {
    const auto mid = block_load(x, m, s);
    block_store(hn::Add(mid, mid), u, m, s);
  }
  run(*p.a, u, w + n * W);
  run(*p.b, v, w + n * W);
  const auto h = hn::Set(d, static_cast<T>(m) / T(2));
  for (std::int64_t q = 0; q <= m; ++q)
    for (std::int64_t s = 0; s < K; ++s)
      block_store(block_load(u, q, s), x, 2 * q, s);
  for (std::int64_t q = 0; q < m; ++q)
    for (std::int64_t s = 0; s < K; ++s)
      block_store(hn::Mul(h, block_load(v, q, s)), x, 2 * q + 1, s);
}

template <class T>
void run_dst1(const Plan<T>& p, T* x, T* w) {
  // n = N - 1 with N = 2m. Odd outputs: dst1(m-1) of r; even outputs:
  // DST-III(m) of the symmetric part, computed as alternating signs times
  // (m / 2) idct2(m) of that part reversed, f.
  constexpr std::int64_t K = kVectors<T>;
  const Tag<T> d;
  const std::int64_t n = p.n, m = (n + 1) / 2, W = width<T>();
  T* f = w;
  T* r = w + m * W;
  for (std::int64_t i = 0; i < m; ++i)
    for (std::int64_t s = 0; s < K; ++s)
      block_store(
          hn::Add(block_load(x, m - 1 - i, s), block_load(x, m - 1 + i, s)), f,
          i, s);
  for (std::int64_t t = 0; t < m - 1; ++t)
    for (std::int64_t s = 0; s < K; ++s)
      block_store(hn::Sub(block_load(x, t, s), block_load(x, n - 1 - t, s)), r,
                  t, s);
  run(*p.b, f, w + n * W);
  run(*p.a, r, w + n * W);
  const T h = static_cast<T>(m) / T(2);
  for (std::int64_t q = 0; q < m; ++q) {
    const auto g = hn::Set(d, (q % 2) ? -h : h);
    for (std::int64_t s = 0; s < K; ++s)
      block_store(hn::Mul(g, block_load(f, q, s)), x, 2 * q, s);
  }
  for (std::int64_t q = 0; q < m - 1; ++q)
    for (std::int64_t s = 0; s < K; ++s)
      block_store(block_load(r, q, s), x, 2 * q + 1, s);
}

// Radix-4 steps: two levels of run_dct2, run_idct2 and run_dct4 fused, with
// the four length-n/4 sub-inputs in w and the children's scratch after them.

template <class T>
void run_dct2_radix4(const Plan<T>& p, T* x, T* w) {
  // dct2(n) -> dct2(m) of u and dct4(m) of v, m = n / 2; then dct2(m) ->
  // dct2(q) of uu and dct4(q) of uv, and dct4(m) -> two dct2(q) of a and b.
  constexpr std::int64_t K = kVectors<T>;
  const std::int64_t n = p.n, m = n / 2, q = n / 4, W = width<T>();
  T* uu = w;
  T* uv = w + q * W;
  T* a = w + 2 * q * W;
  T* b = w + 3 * q * W;
  for (std::int64_t i = 0; i < q; ++i)
    for (std::int64_t s = 0; s < K; ++s) {
      const auto x0 = block_load(x, i, s), x3 = block_load(x, n - 1 - i, s);
      const auto x1 = block_load(x, m - 1 - i, s), x2 = block_load(x, m + i, s);
      const auto u0 = hn::Add(x0, x3), v0 = hn::Sub(x0, x3);
      const auto u1 = hn::Add(x1, x2), v1 = hn::Sub(x1, x2);
      block_store(hn::Add(u0, u1), uu, i, s);
      block_store(hn::Sub(u0, u1), uv, i, s);
      hn::Vec<Tag<T>> va, vb;
      rotate(p, i, v0, v1, va, vb);
      block_store(va, a, i, s);
      block_store(vb, b, i, s);
    }
  run(*p.a, uu, w + n * W);
  run(*p.b, uv, w + n * W);
  run(*p.a, a, w + n * W);
  run(*p.a, b, w + n * W);
  for (std::int64_t r = 0; r < q; ++r)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(block_load(uu, r, s), x, 4 * r, s);
      block_store(block_load(uv, r, s), x, 4 * r + 2, s);
    }
  for (std::int64_t s = 0; s < K; ++s) {
    block_store(block_load(a, 0, s), x, 1, s);
    block_store(hn::Neg(block_load(b, 0, s)), x, n - 1, s);
  }
  for (std::int64_t r = 1; r < q; ++r)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(hn::Add(block_load(a, r, s), block_load(b, q - r, s)), x,
                  4 * r + 1, s);
      block_store(hn::Sub(block_load(a, q - r, s), block_load(b, r, s)), x,
                  n - 1 - 4 * r, s);
    }
}

template <class T>
void run_idct2_radix4(const Plan<T>& p, T* x, T* w) {
  // The reverse of run_dct2_radix4: idct2(m) of the even inputs (as idct2(q)
  // and dct4(q)) and dct4(m) of the odd ones (as two dct2(q)).
  constexpr std::int64_t K = kVectors<T>;
  const Tag<T> d;
  const std::int64_t n = p.n, m = n / 2, q = n / 4, W = width<T>();
  T* uu = w;
  T* uv = w + q * W;
  T* a = w + 2 * q * W;
  T* b = w + 3 * q * W;
  for (std::int64_t i = 0; i < q; ++i)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(block_load(x, 4 * i, s), uu, i, s);
      block_store(block_load(x, 4 * i + 2, s), uv, i, s);
      hn::Vec<Tag<T>> va, vb;
      rotate(p, i, block_load(x, 2 * i + 1, s), block_load(x, n - 1 - 2 * i, s),
             va, vb);
      block_store(va, a, i, s);
      block_store(vb, b, i, s);
    }
  run(*p.a, uu, w + n * W);
  run(*p.b, uv, w + n * W);
  run(*p.c, a, w + n * W);
  run(*p.c, b, w + n * W);
  // V_j, output j of the dct4(m): V_2r = a_r + b_{q-r}, V_{m-1-2r} = a_{q-r} -
  // b_r, with V_0 = a_0 and V_{m-1} = -b_0.
  const auto V = [&](std::int64_t j, std::int64_t s) {
    if (j % 2 == 0) {
      const std::int64_t r = j / 2;
      return r == 0 ? block_load(a, 0, s)
                    : hn::Add(block_load(a, r, s), block_load(b, q - r, s));
    }
    const std::int64_t r = (m - 1 - j) / 2;
    return r == 0 ? hn::Neg(block_load(b, 0, s))
                  : hn::Sub(block_load(a, q - r, s), block_load(b, r, s));
  };
  const auto half = hn::Set(d, T(0.5));
  const auto sq = hn::Set(d, T(1) / static_cast<T>(q));
  const auto sm = hn::Set(d, T(1) / static_cast<T>(m));
  for (std::int64_t i = 0; i < q; ++i) {
    const std::int64_t k = m - 1 - i;
    for (std::int64_t s = 0; s < K; ++s) {
      const auto hu = hn::Mul(half, block_load(uu, i, s));
      const auto sv = hn::Mul(sq, block_load(uv, i, s));
      const auto ui = hn::Mul(half, hn::Add(hu, sv));
      const auto uk = hn::Mul(half, hn::Sub(hu, sv));
      const auto vi = hn::Mul(sm, V(i, s)), vk = hn::Mul(sm, V(k, s));
      block_store(hn::Add(ui, vi), x, i, s);
      block_store(hn::Sub(ui, vi), x, n - 1 - i, s);
      block_store(hn::Add(uk, vk), x, k, s);
      block_store(hn::Sub(uk, vk), x, n - 1 - k, s);
    }
  }
}

template <class T>
void run_dct4_radix4(const Plan<T>& p, T* x, T* w) {
  // dct4(n) -> rotate, then dct2(m) of a and of b; each dct2(m) -> dct2(q) of
  // the sums and dct4(q) of the differences.
  constexpr std::int64_t K = kVectors<T>;
  const std::int64_t n = p.n, m = n / 2, q = n / 4, W = width<T>();
  T* as = w;
  T* ad = w + q * W;
  T* bs = w + 2 * q * W;
  T* bd = w + 3 * q * W;
  for (std::int64_t i = 0; i < q; ++i) {
    const std::int64_t k = m - 1 - i;
    for (std::int64_t s = 0; s < K; ++s) {
      hn::Vec<Tag<T>> a0, b0, a1, b1;
      rotate(p, i, block_load(x, i, s), block_load(x, n - 1 - i, s), a0, b0);
      rotate(p, k, block_load(x, k, s), block_load(x, n - 1 - k, s), a1, b1);
      block_store(hn::Add(a0, a1), as, i, s);
      block_store(hn::Sub(a0, a1), ad, i, s);
      block_store(hn::Add(b0, b1), bs, i, s);
      block_store(hn::Sub(b0, b1), bd, i, s);
    }
  }
  run(*p.a, as, w + n * W);
  run(*p.b, ad, w + n * W);
  run(*p.a, bs, w + n * W);
  run(*p.b, bd, w + n * W);
  // Outputs of the two dct2(m): A_2r = as_r, A_{2r+1} = ad_r, and B likewise.
  const auto A = [&](std::int64_t j, std::int64_t s) {
    return block_load(j % 2 ? ad : as, j / 2, s);
  };
  const auto B = [&](std::int64_t j, std::int64_t s) {
    return block_load(j % 2 ? bd : bs, j / 2, s);
  };
  for (std::int64_t s = 0; s < K; ++s) {
    block_store(A(0, s), x, 0, s);
    block_store(hn::Neg(B(0, s)), x, n - 1, s);
  }
  for (std::int64_t j = 1; j < m; ++j)
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(hn::Add(A(j, s), B(m - j, s)), x, 2 * j, s);
      block_store(hn::Sub(A(m - j, s), B(j, s)), x, n - 1 - 2 * j, s);
    }
}

template <class T, std::int64_t N>
void run_codelet(Kernel kind, T* x) {
  switch (kind) {
    case Kernel::Dct2:
      return codelet::dct2<T, N>(x);
    case Kernel::Idct2:
      return codelet::idct2<T, N>(x);
    case Kernel::Dct4:
      return codelet::dct4<T, N>(x);
    case Kernel::Dct1:
    case Kernel::Dst1:
      break;
  }
}

template <class T>
void run_codelet(const Plan<T>& p, T* x) {
  static_assert(kMaxCodelet <= 32, "add cases for larger codelets");
  switch (p.n) {
    case 2:
      return run_codelet<T, 2>(p.kind, x);
    case 4:
      return run_codelet<T, 4>(p.kind, x);
    case 8:
      return run_codelet<T, 8>(p.kind, x);
    case 16:
      return run_codelet<T, 16>(p.kind, x);
    case 32:
      return run_codelet<T, 32>(p.kind, x);
  }
}

template <class T>
void run(const Plan<T>& p, T* x, T* w) {
  if (p.codelet) return run_codelet(p, x);
  if (p.direct) return run_direct(p, x, w);
  if (p.radix4) {
    switch (p.kind) {
      case Kernel::Dct2:
        return run_dct2_radix4(p, x, w);
      case Kernel::Idct2:
        return run_idct2_radix4(p, x, w);
      default:
        return run_dct4_radix4(p, x, w);
    }
  }
  switch (p.kind) {
    case Kernel::Dct2:
      return run_dct2(p, x, w);
    case Kernel::Idct2:
      return run_idct2(p, x, w);
    case Kernel::Dct4:
      return run_dct4(p, x, w);
    case Kernel::Dct1:
      return run_dct1(p, x, w);
    case Kernel::Dst1:
      return run_dst1(p, x, w);
  }
}

// Transpose the L x L tile r in place (r[i] lane k becomes r[k] lane i), L =
// Lanes(d) a power of two: log2(L) rounds of interleaving each row with the
// row L / 2 below it. Needs fixed-width vectors, which can be array elements.
template <class T>
HWY_INLINE void transpose(hn::Vec<Tag<T>>* r) {
  const Tag<T> d;
  constexpr std::int64_t L = hn::MaxLanes(Tag<T>());
  for (std::int64_t round = 1; round < L; round *= 2) {
    hn::Vec<Tag<T>> s[L];
    for (std::int64_t i = 0; i < L / 2; ++i) {
      s[2 * i] = hn::InterleaveWholeLower(d, r[i], r[i + L / 2]);
      s[2 * i + 1] = hn::InterleaveWholeUpper(d, r[i], r[i + L / 2]);
    }
    for (std::int64_t i = 0; i < L; ++i) r[i] = s[i];
  }
}

}  // namespace detail

// Plans are built once per (kernel, length, type) and shared.
template <class T>
std::shared_ptr<const Plan<T>> get_plan(Kernel kind, std::int64_t n) {
  static std::recursive_mutex mutex;
  static std::map<std::pair<int, std::int64_t>, std::shared_ptr<const Plan<T>>>
      cache;
  std::lock_guard<std::recursive_mutex> lock(mutex);
  const auto key = std::make_pair(static_cast<int>(kind), n);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto plan = detail::build_plan<T>(kind, n);
  cache.emplace(key, plan);
  return plan;
}

// A transform as: load (flip or alternate signs, weight the end points),
// kernel, store (weight the end points, scale, flip or alternate signs).
struct Recipe {
  Kernel kernel = Kernel::Dct2;
  bool load_flip = false, load_alt = false;
  double load_first = 1, load_last = 1;
  double store_first = 1, store_last = 1;
  bool store_flip = false, store_alt = false;
  double scale = 1;
};

inline Kernel kernel_of(const std::string& op) {
  if (op == "dct1" || op == "idct1") return Kernel::Dct1;
  if (op == "dst1" || op == "idst1") return Kernel::Dst1;
  if (op == "dct2" || op == "idct3" || op == "dst2" || op == "idst3")
    return Kernel::Dct2;
  if (op == "idct2" || op == "dct3" || op == "idst2" || op == "dst3")
    return Kernel::Idct2;
  if (op == "dct4" || op == "idct4" || op == "dst4" || op == "idst4")
    return Kernel::Dct4;
  throw std::invalid_argument("unknown transform '" + op + "'");
}

// The recipe for `op` on n points, or for its transpose (used for autograd).
inline Recipe recipe(const std::string& op, std::int64_t n, bool transpose) {
  enum Edge { kNone, kFlip, kAlt };
  Edge pre = kNone, post = kNone;
  const double dn = static_cast<double>(n);
  double scale = 1;
  if (op == "idct1") scale = 2 / (dn - 1);
  if (op == "idst1") scale = 2 / (dn + 1);
  if (op == "dst2") pre = kAlt, post = kFlip;
  if (op == "idst2") pre = kFlip, post = kAlt;
  if (op == "dct3") scale = dn / 2;
  if (op == "idct3") scale = 2 / dn;
  if (op == "dst3") pre = kFlip, post = kAlt, scale = dn / 2;
  if (op == "idst3") pre = kAlt, post = kFlip, scale = 2 / dn;
  if (op == "idct4") scale = 2 / dn;
  if (op == "dst4" || op == "idst4") pre = kFlip, post = kAlt;
  if (op == "idst4") scale = 2 / dn;
  // The kernels compute half of SciPy's unnormalised transforms.
  scale *= op[0] == 'i' ? 0.5 : 2.0;

  Recipe r;
  r.kernel = kernel_of(op);
  r.scale = scale;
  Edge load = pre, store = post;
  if (transpose) {
    // (post K pre)^T = pre^T K^T post^T. Flips and signs are symmetric;
    // dct1, dct2 and idct2 transpose into kernels with end-point weights.
    std::swap(load, store);
    switch (r.kernel) {
      case Kernel::Dct1:
        // dct1^T = W dct1 W^-1 with W = diag(1/2, 1, ..., 1, 1/2).
        r.load_first = r.load_last = 2;
        r.store_first = r.store_last = 0.5;
        break;
      case Kernel::Dct2:  // dct2^T = (n/2) idct2 diag(2, 1, ..., 1)
        r.kernel = Kernel::Idct2;
        r.load_first = 2;
        r.scale *= dn / 2;
        break;
      case Kernel::Idct2:  // idct2^T = (2/n) diag(1/2, 1, ..., 1) dct2
        r.kernel = Kernel::Dct2;
        r.store_first = 0.5;
        r.scale *= 2 / dn;
        break;
      case Kernel::Dst1:
      case Kernel::Dct4:
        break;
    }
  }
  r.load_flip = load == kFlip;
  r.load_alt = load == kAlt;
  r.store_flip = store == kFlip;
  r.store_alt = store == kAlt;
  return r;
}

// Apply `r` along dimension `axis` of an ndim-dimensional array of the given
// shape, reading `in` and writing `out` through their own strides (counted
// in elements). The input may have any strides, including 0 for broadcast
// dimensions; the output must not overlap itself or the input.
template <class T>
void transform(const T* in, const std::int64_t* in_strides, T* out,
               const std::int64_t* out_strides, const std::int64_t* shape,
               std::int64_t ndim, std::int64_t axis, const Recipe& r,
               std::int64_t nthreads) {
  namespace hn = hwy::HWY_NAMESPACE;
  using D = detail::Tag<T>;
  const D d;
  constexpr std::int64_t K = detail::kVectors<T>;
  constexpr std::int64_t kMaxL = hn::MaxLanes(D());
  const std::int64_t L = detail::lanes<T>(), B = detail::width<T>();
  // Tiles transpose arrays of vectors, which scalable vectors can't be. With
  // 2 lanes (float64 on NEON) they measured slower than element by element.
  constexpr bool kTiles = !HWY_HAVE_SCALABLE && kMaxL >= 4;

  if (axis < 0 || axis >= ndim) throw std::invalid_argument("axis out of range");
  const std::int64_t n = shape[axis];
  const std::int64_t in_step = in_strides[axis], out_step = out_strides[axis];

  // The other dimensions, last varying fastest, ordered by decreasing input
  // stride so that a block's lines are close in memory for any layout. For
  // a C-contiguous input this is the natural order.
  std::vector<std::int64_t> dims;
  std::int64_t lines = 1;
  for (std::int64_t k = 0; k < ndim; ++k) {
    if (k == axis) continue;
    dims.push_back(k);
    lines *= shape[k];
  }
  std::stable_sort(dims.begin(), dims.end(), [&](std::int64_t a, std::int64_t b) {
    return std::abs(in_strides[a]) > std::abs(in_strides[b]);
  });
  if (n == 0 || lines == 0) return;
  if (r.kernel == Kernel::Dct1 && n < 2)
    throw std::invalid_argument("dct1 needs at least 2 points");
  const auto plan = get_plan<T>(r.kernel, n);
  const std::int64_t blocks = (lines + B - 1) / B;

  // Per-point load and store factors: sign, end-point weight and scale.
  std::vector<T> load(static_cast<std::size_t>(n)), store(load.size());
  for (std::int64_t j = 0; j < n; ++j) {
    double f = (r.load_alt && j % 2) ? -1.0 : 1.0;
    double g = (r.store_alt && j % 2) ? -r.scale : r.scale;
    if (j == 0) f *= r.load_first, g *= r.store_first;
    if (j == n - 1) f *= r.load_last, g *= r.store_last;
    load[j] = static_cast<T>(f);
    store[j] = static_cast<T>(g);
  }

  auto work = [&](std::int64_t first, std::int64_t last) {
    auto buffer = hwy::AllocateAligned<T>(
        static_cast<std::size_t>((n + plan->work) * B));
    if (!buffer) throw std::bad_alloc();
    T* x = buffer.get();
    T* w = x + n * B;
    std::int64_t in_base[K * kMaxL], out_base[K * kMaxL];
    for (std::int64_t block = first; block < last; ++block) {
      const std::int64_t count = std::min(B, lines - block * B);
      // Where each line starts: its index over the other dimensions.
      for (std::int64_t l = 0; l < count; ++l) {
        std::int64_t t = block * B + l, i = 0, o = 0;
        for (auto k = dims.rbegin(); k != dims.rend(); ++k) {
          const std::int64_t index = t % shape[*k];
          t /= shape[*k];
          i += index * in_strides[*k];
          o += index * out_strides[*k];
        }
        in_base[l] = i;
        out_base[l] = o;
      }
      // Adjacent lines (each a step of 1 from the last): every position is
      // B contiguous values, copied as K vectors.
      const auto adjacent = [&](const std::int64_t* base) {
        if (count != B) return false;
        for (std::int64_t l = 1; l < B; ++l)
          if (base[l] != base[0] + l) return false;
        return true;
      };
      const bool adjacent_in = adjacent(in_base), adjacent_out = adjacent(out_base);
      // Contiguous lines: L x L tiles, one contiguous row per line, each
      // transposed in registers.
      const bool tile_in = kTiles && !adjacent_in && count == B && in_step == 1;
      const bool tile_out = kTiles && !adjacent_out && count == B && out_step == 1;

      std::int64_t j = 0;
      if (adjacent_in) {
        for (; j < n; ++j) {
          const T* src = in + in_base[0] + (r.load_flip ? n - 1 - j : j) * in_step;
          const auto f = hn::Set(d, load[j]);
          for (std::int64_t s = 0; s < K; ++s)
            detail::block_store(hn::Mul(f, hn::LoadU(d, src + s * L)), x, j, s);
        }
      }
      // The flip is a template constant so tiles can stay in registers.
      // Group by group, so each pass streams through only L lines.
      const std::int64_t tiled = n - n % L;
      const auto tiles_in = [&](auto flip) {
        constexpr bool F = decltype(flip)::value;
        for (std::int64_t s = 0; s < K; ++s)
          for (std::int64_t t = 0; t < tiled; t += L) {
            const std::int64_t start = F ? n - t - L : t;
            hn::Vec<D> tile[kMaxL];
            for (std::int64_t l = 0; l < L; ++l)
              tile[l] = hn::LoadU(d, in + in_base[s * L + l] + start);
            detail::transpose<T>(tile);
            for (std::int64_t k = 0; k < L; ++k)
              detail::block_store(
                  hn::Mul(hn::Set(d, load[t + k]), tile[F ? L - 1 - k : k]), x,
                  t + k, s);
          }
        j = tiled;
      };
      if constexpr (kTiles) {
        if (tile_in) {
          if (r.load_flip)
            tiles_in(std::true_type{});
          else
            tiles_in(std::false_type{});
        }
      }
      for (; j < n; ++j) {
        const std::int64_t src = (r.load_flip ? n - 1 - j : j) * in_step;
        T* xj = x + j * B;
        for (std::int64_t l = 0; l < count; ++l)
          xj[l] = load[j] * in[in_base[l] + src];
        for (std::int64_t l = count; l < B; ++l) xj[l] = T(0);
      }

      detail::run(*plan, x, w);

      j = 0;
      if (adjacent_out) {
        for (; j < n; ++j) {
          T* dst = out + out_base[0] + (r.store_flip ? n - 1 - j : j) * out_step;
          const auto g = hn::Set(d, store[j]);
          for (std::int64_t s = 0; s < K; ++s)
            hn::StoreU(hn::Mul(g, detail::block_load(x, j, s)), d, dst + s * L);
        }
      }
      const auto tiles_out = [&](auto flip) {
        constexpr bool F = decltype(flip)::value;
        for (std::int64_t s = 0; s < K; ++s)
          for (std::int64_t t = 0; t < tiled; t += L) {
            const std::int64_t start = F ? n - t - L : t;
            hn::Vec<D> tile[kMaxL];
            for (std::int64_t k = 0; k < L; ++k)
              tile[F ? L - 1 - k : k] = hn::Mul(hn::Set(d, store[t + k]),
                                                detail::block_load(x, t + k, s));
            detail::transpose<T>(tile);
            for (std::int64_t l = 0; l < L; ++l)
              hn::StoreU(tile[l], d, out + out_base[s * L + l] + start);
          }
        j = tiled;
      };
      if constexpr (kTiles) {
        if (tile_out) {
          if (r.store_flip)
            tiles_out(std::true_type{});
          else
            tiles_out(std::false_type{});
        }
      }
      for (; j < n; ++j) {
        const std::int64_t dst = (r.store_flip ? n - 1 - j : j) * out_step;
        const T* xj = x + j * B;
        for (std::int64_t l = 0; l < count; ++l)
          out[out_base[l] + dst] = store[j] * xj[l];
      }
    }
  };

  // Threads only pay off once each has a few hundred thousand points.
  const std::int64_t by_size = std::max<std::int64_t>(1, lines * n / (1 << 17));
  ThreadPool::global().parallel_for(blocks, std::min(nthreads, by_size), work);
}

}  // namespace orthel
