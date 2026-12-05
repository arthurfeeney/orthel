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
// In the code, n is `length`, m is `half` and n / 4 is `quarter`.
//
// Every split is orthogonal up to scale, so rounding errors grow like
// O(log n). Lines are transformed a block at a time with Highway: a block is
// n positions, position j holding element j of every line in its lines, so
// each step of a kernel is whole-vector arithmetic.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "dtt_codelets.hpp"
#include "thread_pool.hpp"

namespace orthel {

enum class Kernel : std::uint8_t { Dct1, Dst1, Dct2, Idct2, Dct4 };

// Direct sums keep a length x length table up to this length and recompute
// entries above.
constexpr std::int64_t kMaxTable = 256;
// dct2, idct2 and dct4 of power-of-two lengths up to this use dtt_codelets.hpp.
constexpr std::int64_t kMaxCodelet = 16;

namespace detail {

// cos(pi numerator / denominator) and sin(...), with the numerator reduced
// exactly modulo 2 denominator first.
inline double cos_pi(std::int64_t numerator, std::int64_t denominator) {
  const std::int64_t reduced = numerator % (2 * denominator);
  return std::cos(std::numbers::pi * static_cast<double>(reduced) /
                  static_cast<double>(denominator));
}
inline double sin_pi(std::int64_t numerator, std::int64_t denominator) {
  const std::int64_t reduced = numerator % (2 * denominator);
  return std::sin(std::numbers::pi * static_cast<double>(reduced) /
                  static_cast<double>(denominator));
}

// Entry (row, col) of a kernel's length x length matrix: output row, input col.
inline double entry(Kernel kind, std::int64_t length, std::int64_t row, std::int64_t col) {
  switch (kind) {
    case Kernel::Dct2:
      return cos_pi(row * (2 * col + 1), 2 * length);
    case Kernel::Idct2:
      return (col == 0 ? 1.0 : 2.0) / static_cast<double>(length) *
             cos_pi(col * (2 * row + 1), 2 * length);
    case Kernel::Dct4:
      return cos_pi((2 * row + 1) * (2 * col + 1), 4 * length);
    case Kernel::Dct1:
      return (col == 0 || col == length - 1 ? 0.5 : 1.0) * cos_pi(row * col, length - 1);
    case Kernel::Dst1:
      return sin_pi((row + 1) * (col + 1), length + 1);
  }
  return 0.0;
}

// Whether a kernel of this length runs as a codelet.
inline bool is_codelet(Kernel kind, std::int64_t length) {
  const bool kind_ok = kind == Kernel::Dct2 || kind == Kernel::Idct2 || kind == Kernel::Dct4;
  return kind_ok && length >= 2 && length <= kMaxCodelet &&
         std::has_single_bit(static_cast<std::uint64_t>(length));
}

// Whether a kernel of this length takes a radix-4 step: two of the halvings
// above fused into one pass, splitting into four kernels of a quarter length.
inline bool is_radix4(Kernel kind, std::int64_t length) {
  const bool kind_ok = kind == Kernel::Dct2 || kind == Kernel::Idct2 || kind == Kernel::Dct4;
  return kind_ok && length > kMaxCodelet && length % 4 == 0;
}

// Whether a kernel of this length splits in half, as described above.
inline bool splits(Kernel kind, std::int64_t length) {
  switch (kind) {
    case Kernel::Dct2:
    case Kernel::Idct2:
    case Kernel::Dct4:
      return length >= 2 && length % 2 == 0;
    case Kernel::Dct1:  // length = 2 half + 1 with half >= 1
    case Kernel::Dst1:  // length = 2 half - 1 with half >= 2
      return length >= 3 && length % 2 == 1;
  }
  return false;
}

}  // namespace detail

// One node of a plan: either a direct sum or a split into child plans.
template <class T>
struct Plan {
  Kernel kind;
  std::int64_t length = 0;
  bool direct = false;
  bool codelet = false;  // a power-of-two dct2, idct2 or dct4: no children
  bool radix4 = false;
  std::vector<T> table;  // direct: length x length, empty when length > kMaxTable
  // dct4: the rotation by pi (2j+1) / 4 length, j < length / 2. Radix-4 dct2
  // and idct2: the rotation of their inner dct4 of half the length,
  // j < length / 4.
  std::vector<T> cosines, sines;
  std::shared_ptr<const Plan> first, second, third;
  std::int64_t scratch_positions = 0;  // scratch needed by run(), in positions
  std::int64_t max_direct = 0;         // largest direct sum in the tree
};

template <class T>
std::shared_ptr<const Plan<T>> get_plan(Kernel kind, std::int64_t length);

namespace detail {

template <class T>
std::shared_ptr<const Plan<T>> build_plan(Kernel kind, std::int64_t length) {
  auto plan = std::make_shared<Plan<T>>();
  plan->kind = kind;
  plan->length = length;
  if (is_codelet(kind, length)) {
    plan->codelet = true;
    plan->max_direct = 1;  // as the recursion it replaces
    return plan;
  }
  // cos and sin of pi (2j+1) / 4 rotation_length for j < count.
  const auto rotation = [&](std::int64_t rotation_length, std::int64_t count) {
    plan->cosines.resize(static_cast<std::size_t>(count));
    plan->sines.resize(static_cast<std::size_t>(count));
    for (std::int64_t j = 0; j < count; ++j) {
      plan->cosines[j] = static_cast<T>(cos_pi(2 * j + 1, 4 * rotation_length));
      plan->sines[j] = static_cast<T>(sin_pi(2 * j + 1, 4 * rotation_length));
    }
  };
  if (is_radix4(kind, length)) {
    plan->radix4 = true;
    const std::int64_t quarter = length / 4;
    switch (kind) {
      case Kernel::Dct2:
        plan->first = get_plan<T>(Kernel::Dct2, quarter);
        plan->second = get_plan<T>(Kernel::Dct4, quarter);
        rotation(length / 2, quarter);
        break;
      case Kernel::Idct2:
        plan->first = get_plan<T>(Kernel::Idct2, quarter);
        plan->second = get_plan<T>(Kernel::Dct4, quarter);
        plan->third = get_plan<T>(Kernel::Dct2, quarter);
        rotation(length / 2, quarter);
        break;
      default:  // Dct4
        plan->first = get_plan<T>(Kernel::Dct2, quarter);
        plan->second = get_plan<T>(Kernel::Dct4, quarter);
        rotation(length, length / 2);
        break;
    }
  } else if (!splits(kind, length)) {
    plan->direct = true;
    plan->scratch_positions = length;
    plan->max_direct = length;
    if (length <= kMaxTable) {
      plan->table.resize(static_cast<std::size_t>(length * length));
      for (std::int64_t row = 0; row < length; ++row)
        for (std::int64_t col = 0; col < length; ++col)
          plan->table[row * length + col] = static_cast<T>(entry(kind, length, row, col));
    }
    return plan;
  } else {
    const std::int64_t half = length / 2;
    switch (kind) {
      case Kernel::Dct2:
        plan->first = get_plan<T>(Kernel::Dct2, half);
        plan->second = get_plan<T>(Kernel::Dct4, half);
        break;
      case Kernel::Idct2:
        plan->first = get_plan<T>(Kernel::Idct2, half);
        plan->second = get_plan<T>(Kernel::Dct4, half);
        break;
      case Kernel::Dct4:
        plan->first = get_plan<T>(Kernel::Dct2, half);
        rotation(length, half);
        break;
      case Kernel::Dct1:
        plan->first = get_plan<T>(Kernel::Dct1, (length - 1) / 2 + 1);
        plan->second = get_plan<T>(Kernel::Idct2, (length - 1) / 2);
        break;
      case Kernel::Dst1:
        plan->first = get_plan<T>(Kernel::Dst1, (length + 1) / 2 - 1);
        plan->second = get_plan<T>(Kernel::Idct2, (length + 1) / 2);
        break;
    }
  }
  std::int64_t child_scratch = 0;
  for (const auto* child : {&plan->first, &plan->second, &plan->third}) {
    if (!*child) continue;
    child_scratch = std::max(child_scratch, (*child)->scratch_positions);
    plan->max_direct = std::max(plan->max_direct, (*child)->max_direct);
  }
  plan->scratch_positions = length + child_scratch;
  return plan;
}

// Transform `block` (plan.length positions) in place, using `scratch`.
template <class T>
void run(const Plan<T>& plan, T* block, T* scratch);

template <class T>
void run_direct(const Plan<T>& plan, T* block, T* scratch) {
  const Tag<T> tag;
  const std::int64_t length = plan.length;
  if (length == 1) {
    const auto factor = hn::Set(tag, plan.table[0]);
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(hn::Mul(factor, block_load(block, 0, vec)), block, 0, vec);
    return;
  }
  std::copy(block, block + length * block_lines<T>(), scratch);
  for (std::int64_t row = 0; row < length; ++row)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      auto sum = hn::Zero(tag);
      for (std::int64_t col = 0; col < length; ++col) {
        const T coefficient = plan.table.empty()
                                  ? static_cast<T>(entry(plan.kind, length, row, col))
                                  : plan.table[row * length + col];
        sum = hn::MulAdd(hn::Set(tag, coefficient), block_load(scratch, col, vec), sum);
      }
      block_store(sum, block, row, vec);
    }
}

template <class T>
void run_dct2(const Plan<T>& plan, T* block, T* scratch) {
  const std::int64_t length = plan.length, half = length / 2;
  const std::int64_t position_size = block_lines<T>();
  T* sums = scratch;
  T* differences = scratch + half * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      const auto low = block_load(block, j, vec), high = block_load(block, length - 1 - j, vec);
      block_store(hn::Add(low, high), sums, j, vec);
      block_store(hn::Sub(low, high), differences, j, vec);
    }
  run(*plan.first, sums, child_scratch);
  run(*plan.second, differences, child_scratch);
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(block_load(sums, j, vec), block, 2 * j, vec);
      block_store(block_load(differences, j, vec), block, 2 * j + 1, vec);
    }
}

template <class T>
void run_idct2(const Plan<T>& plan, T* block, T* scratch) {
  const Tag<T> tag;
  const std::int64_t length = plan.length, half = length / 2;
  const std::int64_t position_size = block_lines<T>();
  T* evens = scratch;
  T* odds = scratch + half * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(block_load(block, 2 * j, vec), evens, j, vec);
      block_store(block_load(block, 2 * j + 1, vec), odds, j, vec);
    }
  run(*plan.first, evens, child_scratch);
  run(*plan.second, odds, child_scratch);
  // x_j = (u_j + v_j) / 2 and x_{n-1-j} = (u_j - v_j) / 2, with u the
  // transformed evens and v = (2 / m) dct4(odds).
  const auto even_scale = hn::Set(tag, T(0.5));
  const auto odd_scale = hn::Set(tag, T(1) / static_cast<T>(half));
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      const auto even = hn::Mul(even_scale, block_load(evens, j, vec));
      const auto odd = hn::Mul(odd_scale, block_load(odds, j, vec));
      block_store(hn::Add(even, odd), block, j, vec);
      block_store(hn::Sub(even, odd), block, length - 1 - j, vec);
    }
}

// The rotation of dct4 at row j: (c x_j + s x_{n-1-j}) and, negated on odd
// rows so that dct2 of it gives the DST-II reversed, (c x_{n-1-j} - s x_j).
template <class T>
HWY_INLINE void rotate(const Plan<T>& plan, std::int64_t row, hn::Vec<Tag<T>> low,
                       hn::Vec<Tag<T>> high, hn::Vec<Tag<T>>& first, hn::Vec<Tag<T>>& second) {
  const Tag<T> tag;
  const T sign = (row % 2) ? T(-1) : T(1);
  const T cosine = plan.cosines[row], sine = plan.sines[row];
  first = hn::MulAdd(hn::Set(tag, cosine), low, hn::Mul(hn::Set(tag, sine), high));
  second = hn::MulSub(hn::Set(tag, sign * cosine), high, hn::Mul(hn::Set(tag, sign * sine), low));
}

template <class T>
void run_dct4(const Plan<T>& plan, T* block, T* scratch) {
  const std::int64_t length = plan.length, half = length / 2;
  const std::int64_t position_size = block_lines<T>();
  T* first = scratch;
  T* second = scratch + half * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      hn::Vec<Tag<T>> rotated_first, rotated_second;
      rotate(plan, j, block_load(block, j, vec), block_load(block, length - 1 - j, vec),
             rotated_first, rotated_second);
      block_store(rotated_first, first, j, vec);
      block_store(rotated_second, second, j, vec);
    }
  run(*plan.first, first, child_scratch);
  run(*plan.first, second, child_scratch);
  // With C = dct2(first) and D = dct2(alt second):
  //   X_{2q} = C_q + D_{m-q},   X_{n-1-2q} = C_{m-q} - D_q,
  // where C_m = 0 and D_m = 0 stand for the missing terms at q = 0.
  for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
    block_store(block_load(first, 0, vec), block, 0, vec);
    block_store(hn::Neg(block_load(second, 0, vec)), block, length - 1, vec);
  }
  for (std::int64_t j = 1; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(hn::Add(block_load(first, j, vec), block_load(second, half - j, vec)), block,
                  2 * j, vec);
      block_store(hn::Sub(block_load(first, half - j, vec), block_load(second, j, vec)), block,
                  length - 1 - 2 * j, vec);
    }
}

template <class T>
void run_dct1(const Plan<T>& plan, T* block, T* scratch) {
  // length = 2 half + 1. Even outputs: dct1(half + 1) of the symmetric part;
  // odd outputs: DCT-III(half) of the antisymmetric part, which is
  // (half / 2) idct2(half).
  const Tag<T> tag;
  const std::int64_t length = plan.length, last = length - 1, half = last / 2;
  const std::int64_t position_size = block_lines<T>();
  T* symmetric = scratch;
  T* antisymmetric = scratch + (half + 1) * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      const auto low = block_load(block, j, vec), high = block_load(block, last - j, vec);
      block_store(hn::Add(low, high), symmetric, j, vec);
      block_store(hn::Sub(low, high), antisymmetric, j, vec);
    }
  for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
    const auto middle = block_load(block, half, vec);
    block_store(hn::Add(middle, middle), symmetric, half, vec);
  }
  run(*plan.first, symmetric, child_scratch);
  run(*plan.second, antisymmetric, child_scratch);
  const auto odd_scale = hn::Set(tag, static_cast<T>(half) / T(2));
  for (std::int64_t j = 0; j <= half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(block_load(symmetric, j, vec), block, 2 * j, vec);
  for (std::int64_t j = 0; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(hn::Mul(odd_scale, block_load(antisymmetric, j, vec)), block, 2 * j + 1, vec);
}

template <class T>
void run_dst1(const Plan<T>& plan, T* block, T* scratch) {
  // length = 2 half - 1. Odd outputs: dst1(half - 1) of the antisymmetric
  // part; even outputs: DST-III(half) of the symmetric part, computed as
  // alternating signs times (half / 2) idct2(half) of that part reversed.
  const Tag<T> tag;
  const std::int64_t length = plan.length, half = (length + 1) / 2;
  const std::int64_t position_size = block_lines<T>();
  T* symmetric = scratch;
  T* antisymmetric = scratch + half * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t i = 0; i < half; ++i)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(
          hn::Add(block_load(block, half - 1 - i, vec), block_load(block, half - 1 + i, vec)),
          symmetric, i, vec);
  for (std::int64_t i = 0; i < half - 1; ++i)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(hn::Sub(block_load(block, i, vec), block_load(block, length - 1 - i, vec)),
                  antisymmetric, i, vec);
  run(*plan.second, symmetric, child_scratch);
  run(*plan.first, antisymmetric, child_scratch);
  const T even_scale = static_cast<T>(half) / T(2);
  for (std::int64_t j = 0; j < half; ++j) {
    const auto signed_scale = hn::Set(tag, (j % 2) ? -even_scale : even_scale);
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(hn::Mul(signed_scale, block_load(symmetric, j, vec)), block, 2 * j, vec);
  }
  for (std::int64_t j = 0; j < half - 1; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(block_load(antisymmetric, j, vec), block, 2 * j + 1, vec);
}

// Radix-4 steps: two levels of run_dct2, run_idct2 and run_dct4 fused, with
// the four quarter-length sub-inputs in scratch and the children's scratch
// after them.

template <class T>
void run_dct2_radix4(const Plan<T>& plan, T* block, T* scratch) {
  // dct2(length) -> dct2(half) of the sums and dct4(half) of the
  // differences; then dct2(half) -> dct2(quarter) of `even_sums` and
  // dct4(quarter) of `even_differences`, and dct4(half) -> two dct2(quarter)
  // of `odd_first` and `odd_second`.
  const std::int64_t length = plan.length, half = length / 2, quarter = length / 4;
  const std::int64_t position_size = block_lines<T>();
  T* even_sums = scratch;
  T* even_differences = scratch + quarter * position_size;
  T* odd_first = scratch + 2 * quarter * position_size;
  T* odd_second = scratch + 3 * quarter * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t i = 0; i < quarter; ++i)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      const auto x0 = block_load(block, i, vec), x3 = block_load(block, length - 1 - i, vec);
      const auto x1 = block_load(block, half - 1 - i, vec), x2 = block_load(block, half + i, vec);
      const auto outer_sum = hn::Add(x0, x3), outer_difference = hn::Sub(x0, x3);
      const auto inner_sum = hn::Add(x1, x2), inner_difference = hn::Sub(x1, x2);
      block_store(hn::Add(outer_sum, inner_sum), even_sums, i, vec);
      block_store(hn::Sub(outer_sum, inner_sum), even_differences, i, vec);
      hn::Vec<Tag<T>> rotated_first, rotated_second;
      rotate(plan, i, outer_difference, inner_difference, rotated_first, rotated_second);
      block_store(rotated_first, odd_first, i, vec);
      block_store(rotated_second, odd_second, i, vec);
    }
  run(*plan.first, even_sums, child_scratch);
  run(*plan.second, even_differences, child_scratch);
  run(*plan.first, odd_first, child_scratch);
  run(*plan.first, odd_second, child_scratch);
  for (std::int64_t j = 0; j < quarter; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(block_load(even_sums, j, vec), block, 4 * j, vec);
      block_store(block_load(even_differences, j, vec), block, 4 * j + 2, vec);
    }
  for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
    block_store(block_load(odd_first, 0, vec), block, 1, vec);
    block_store(hn::Neg(block_load(odd_second, 0, vec)), block, length - 1, vec);
  }
  for (std::int64_t j = 1; j < quarter; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(hn::Add(block_load(odd_first, j, vec), block_load(odd_second, quarter - j, vec)),
                  block, 4 * j + 1, vec);
      block_store(hn::Sub(block_load(odd_first, quarter - j, vec), block_load(odd_second, j, vec)),
                  block, length - 1 - 4 * j, vec);
    }
}

template <class T>
void run_idct2_radix4(const Plan<T>& plan, T* block, T* scratch) {
  // The reverse of run_dct2_radix4: idct2(half) of the even inputs (as
  // idct2(quarter) and dct4(quarter)) and dct4(half) of the odd ones (as two
  // dct2(quarter)).
  const Tag<T> tag;
  const std::int64_t length = plan.length, half = length / 2, quarter = length / 4;
  const std::int64_t position_size = block_lines<T>();
  T* even_evens = scratch;
  T* even_odds = scratch + quarter * position_size;
  T* odd_first = scratch + 2 * quarter * position_size;
  T* odd_second = scratch + 3 * quarter * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t i = 0; i < quarter; ++i)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(block_load(block, 4 * i, vec), even_evens, i, vec);
      block_store(block_load(block, 4 * i + 2, vec), even_odds, i, vec);
      hn::Vec<Tag<T>> rotated_first, rotated_second;
      rotate(plan, i, block_load(block, 2 * i + 1, vec), block_load(block, length - 1 - 2 * i, vec),
             rotated_first, rotated_second);
      block_store(rotated_first, odd_first, i, vec);
      block_store(rotated_second, odd_second, i, vec);
    }
  run(*plan.first, even_evens, child_scratch);
  run(*plan.second, even_odds, child_scratch);
  run(*plan.third, odd_first, child_scratch);
  run(*plan.third, odd_second, child_scratch);
  // Output j of the dct4(half), V_j: V_2r = a_r + b_{quarter-r} and
  // V_{half-1-2r} = a_{quarter-r} - b_r, with V_0 = a_0 and V_{half-1} = -b_0
  // (a = odd_first, b = odd_second, r = index).
  const auto odd_output = [&](std::int64_t j, std::int64_t vec) {
    if (j % 2 == 0) {
      const std::int64_t index = j / 2;
      return index == 0 ? block_load(odd_first, 0, vec)
                        : hn::Add(block_load(odd_first, index, vec),
                                  block_load(odd_second, quarter - index, vec));
    }
    const std::int64_t index = (half - 1 - j) / 2;
    return index == 0 ? hn::Neg(block_load(odd_second, 0, vec))
                      : hn::Sub(block_load(odd_first, quarter - index, vec),
                                block_load(odd_second, index, vec));
  };
  const auto one_half = hn::Set(tag, T(0.5));
  const auto inner_odd_scale = hn::Set(tag, T(1) / static_cast<T>(quarter));
  const auto odd_scale = hn::Set(tag, T(1) / static_cast<T>(half));
  for (std::int64_t i = 0; i < quarter; ++i) {
    const std::int64_t mirror = half - 1 - i;
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      const auto even = hn::Mul(one_half, block_load(even_evens, i, vec));
      const auto odd = hn::Mul(inner_odd_scale, block_load(even_odds, i, vec));
      const auto even_low = hn::Mul(one_half, hn::Add(even, odd));
      const auto even_high = hn::Mul(one_half, hn::Sub(even, odd));
      const auto odd_low = hn::Mul(odd_scale, odd_output(i, vec));
      const auto odd_high = hn::Mul(odd_scale, odd_output(mirror, vec));
      block_store(hn::Add(even_low, odd_low), block, i, vec);
      block_store(hn::Sub(even_low, odd_low), block, length - 1 - i, vec);
      block_store(hn::Add(even_high, odd_high), block, mirror, vec);
      block_store(hn::Sub(even_high, odd_high), block, length - 1 - mirror, vec);
    }
  }
}

template <class T>
void run_dct4_radix4(const Plan<T>& plan, T* block, T* scratch) {
  // dct4(length) -> rotate, then dct2(half) of the first and second halves;
  // each dct2(half) -> dct2(quarter) of the sums and dct4(quarter) of the
  // differences.
  const std::int64_t length = plan.length, half = length / 2, quarter = length / 4;
  const std::int64_t position_size = block_lines<T>();
  T* first_sums = scratch;
  T* first_differences = scratch + quarter * position_size;
  T* second_sums = scratch + 2 * quarter * position_size;
  T* second_differences = scratch + 3 * quarter * position_size;
  T* child_scratch = scratch + length * position_size;
  for (std::int64_t i = 0; i < quarter; ++i) {
    const std::int64_t mirror = half - 1 - i;
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      hn::Vec<Tag<T>> first_low, second_low, first_high, second_high;
      rotate(plan, i, block_load(block, i, vec), block_load(block, length - 1 - i, vec), first_low,
             second_low);
      rotate(plan, mirror, block_load(block, mirror, vec),
             block_load(block, length - 1 - mirror, vec), first_high, second_high);
      block_store(hn::Add(first_low, first_high), first_sums, i, vec);
      block_store(hn::Sub(first_low, first_high), first_differences, i, vec);
      block_store(hn::Add(second_low, second_high), second_sums, i, vec);
      block_store(hn::Sub(second_low, second_high), second_differences, i, vec);
    }
  }
  run(*plan.first, first_sums, child_scratch);
  run(*plan.second, first_differences, child_scratch);
  run(*plan.first, second_sums, child_scratch);
  run(*plan.second, second_differences, child_scratch);
  // Outputs of the two dct2(half): even ones from the sums, odd ones from the
  // differences.
  const auto first_output = [&](std::int64_t j, std::int64_t vec) {
    return block_load(j % 2 ? first_differences : first_sums, j / 2, vec);
  };
  const auto second_output = [&](std::int64_t j, std::int64_t vec) {
    return block_load(j % 2 ? second_differences : second_sums, j / 2, vec);
  };
  for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
    block_store(first_output(0, vec), block, 0, vec);
    block_store(hn::Neg(second_output(0, vec)), block, length - 1, vec);
  }
  for (std::int64_t j = 1; j < half; ++j)
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(hn::Add(first_output(j, vec), second_output(half - j, vec)), block, 2 * j, vec);
      block_store(hn::Sub(first_output(half - j, vec), second_output(j, vec)), block,
                  length - 1 - 2 * j, vec);
    }
}

template <class T, std::int64_t Length>
void run_codelet(Kernel kind, T* block) {
  switch (kind) {
    case Kernel::Dct2:
      return codelet::dct2<T, Length>(block);
    case Kernel::Idct2:
      return codelet::idct2<T, Length>(block);
    case Kernel::Dct4:
      return codelet::dct4<T, Length>(block);
    case Kernel::Dct1:
    case Kernel::Dst1:
      break;
  }
}

template <class T>
void run_codelet(const Plan<T>& plan, T* block) {
  static_assert(kMaxCodelet <= 32, "add cases for larger codelets");
  switch (plan.length) {
    case 2:
      return run_codelet<T, 2>(plan.kind, block);
    case 4:
      return run_codelet<T, 4>(plan.kind, block);
    case 8:
      return run_codelet<T, 8>(plan.kind, block);
    case 16:
      return run_codelet<T, 16>(plan.kind, block);
    case 32:
      return run_codelet<T, 32>(plan.kind, block);
  }
}

template <class T>
void run(const Plan<T>& plan, T* block, T* scratch) {
  if (plan.codelet) return run_codelet(plan, block);
  if (plan.direct) return run_direct(plan, block, scratch);
  if (plan.radix4) {
    switch (plan.kind) {
      case Kernel::Dct2:
        return run_dct2_radix4(plan, block, scratch);
      case Kernel::Idct2:
        return run_idct2_radix4(plan, block, scratch);
      default:
        return run_dct4_radix4(plan, block, scratch);
    }
  }
  switch (plan.kind) {
    case Kernel::Dct2:
      return run_dct2(plan, block, scratch);
    case Kernel::Idct2:
      return run_idct2(plan, block, scratch);
    case Kernel::Dct4:
      return run_dct4(plan, block, scratch);
    case Kernel::Dct1:
      return run_dct1(plan, block, scratch);
    case Kernel::Dst1:
      return run_dst1(plan, block, scratch);
  }
}

// Transpose the square tile `rows` in place (rows[i] lane k becomes rows[k]
// lane i), with as many rows as lanes, a power of two: log2(lanes) rounds of
// interleaving each row with the row lanes / 2 below it. Needs fixed-width
// vectors, which can be array elements.
template <class T>
HWY_INLINE void transpose(hn::Vec<Tag<T>>* rows) {
  const Tag<T> tag;
  constexpr std::int64_t kLanes = hn::MaxLanes(Tag<T>());
  for (std::int64_t round = 1; round < kLanes; round *= 2) {
    hn::Vec<Tag<T>> interleaved[kLanes];
    for (std::int64_t i = 0; i < kLanes / 2; ++i) {
      interleaved[2 * i] = hn::InterleaveWholeLower(tag, rows[i], rows[i + kLanes / 2]);
      interleaved[2 * i + 1] = hn::InterleaveWholeUpper(tag, rows[i], rows[i + kLanes / 2]);
    }
    for (std::int64_t i = 0; i < kLanes; ++i) rows[i] = interleaved[i];
  }
}

}  // namespace detail

// Plans are built once per (kernel, length, type) and shared.
template <class T>
std::shared_ptr<const Plan<T>> get_plan(Kernel kind, std::int64_t length) {
  static std::recursive_mutex mutex;
  static std::map<std::pair<int, std::int64_t>, std::shared_ptr<const Plan<T>>> cache;
  std::scoped_lock lock(mutex);
  const auto key = std::make_pair(static_cast<int>(kind), length);
  auto found = cache.find(key);
  if (found != cache.end()) return found->second;
  auto plan = detail::build_plan<T>(kind, length);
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
  if (op == "dct2" || op == "idct3" || op == "dst2" || op == "idst3") return Kernel::Dct2;
  if (op == "idct2" || op == "dct3" || op == "idst2" || op == "dst3") return Kernel::Idct2;
  if (op == "dct4" || op == "idct4" || op == "dst4" || op == "idst4") return Kernel::Dct4;
  throw std::invalid_argument("unknown transform '" + op + "'");
}

// The recipe for `op` on `length` points, or for its transpose (used for
// autograd).
inline Recipe recipe(const std::string& op, std::int64_t length, bool transpose) {
  enum Edge : std::uint8_t { kNone, kFlip, kAlt };
  Edge pre = kNone, post = kNone;
  const double points = static_cast<double>(length);
  double scale = 1;
  if (op == "idct1") scale = 2 / (points - 1);
  if (op == "idst1") scale = 2 / (points + 1);
  if (op == "dst2") pre = kAlt, post = kFlip;
  if (op == "idst2") pre = kFlip, post = kAlt;
  if (op == "dct3") scale = points / 2;
  if (op == "idct3") scale = 2 / points;
  if (op == "dst3") pre = kFlip, post = kAlt, scale = points / 2;
  if (op == "idst3") pre = kAlt, post = kFlip, scale = 2 / points;
  if (op == "idct4") scale = 2 / points;
  if (op == "dst4" || op == "idst4") pre = kFlip, post = kAlt;
  if (op == "idst4") scale = 2 / points;
  // The kernels compute half of SciPy's unnormalised transforms.
  scale *= op[0] == 'i' ? 0.5 : 2.0;

  Recipe result;
  result.kernel = kernel_of(op);
  result.scale = scale;
  Edge load = pre, store = post;
  if (transpose) {
    // (post K pre)^T = pre^T K^T post^T. Flips and signs are symmetric;
    // dct1, dct2 and idct2 transpose into kernels with end-point weights.
    std::swap(load, store);
    switch (result.kernel) {
      case Kernel::Dct1:
        // dct1^T = W dct1 W^-1 with W = diag(1/2, 1, ..., 1, 1/2).
        result.load_first = result.load_last = 2;
        result.store_first = result.store_last = 0.5;
        break;
      case Kernel::Dct2:  // dct2^T = (n/2) idct2 diag(2, 1, ..., 1)
        result.kernel = Kernel::Idct2;
        result.load_first = 2;
        result.scale *= points / 2;
        break;
      case Kernel::Idct2:  // idct2^T = (2/n) diag(1/2, 1, ..., 1) dct2
        result.kernel = Kernel::Dct2;
        result.store_first = 0.5;
        result.scale *= 2 / points;
        break;
      case Kernel::Dst1:
      case Kernel::Dct4:
        break;
    }
  }
  result.load_flip = load == kFlip;
  result.load_alt = load == kAlt;
  result.store_flip = store == kFlip;
  result.store_alt = store == kAlt;
  return result;
}

// Apply `recipe` along dimension `axis` of an ndim-dimensional array of the
// given shape, reading `in` and writing `out` through their own strides
// (counted in elements). The input may have any strides, including 0 for
// broadcast dimensions; the output must not overlap itself or the input.
template <class T>
void transform(const T* in, const std::int64_t* in_strides, T* out, const std::int64_t* out_strides,
               const std::int64_t* shape, std::int64_t ndim, std::int64_t axis,
               const Recipe& recipe, std::int64_t nthreads) {
  namespace hn = hwy::HWY_NAMESPACE;
  using Tag = detail::Tag<T>;
  const Tag tag;
  constexpr std::int64_t kVectors = detail::kVectorsPerPosition<T>;
  constexpr std::int64_t kMaxLanes = hn::MaxLanes(Tag());
  const std::int64_t lanes = detail::lanes<T>(), block_lines = detail::block_lines<T>();
  // Tiles transpose arrays of vectors, which scalable vectors can't be. With
  // 2 lanes (float64 on NEON) they measured slower than element by element.
  constexpr bool kTiles = !HWY_HAVE_SCALABLE && kMaxLanes >= 4;

  if (axis < 0 || axis >= ndim) throw std::invalid_argument("axis out of range");
  const std::int64_t length = shape[axis];
  const std::int64_t in_step = in_strides[axis], out_step = out_strides[axis];

  // The other dimensions, last varying fastest, ordered by decreasing input
  // stride so that a block's lines are close in memory for any layout. For
  // a C-contiguous input this is the natural order.
  std::vector<std::int64_t> dims;
  std::int64_t lines = 1;
  for (std::int64_t dim = 0; dim < ndim; ++dim) {
    if (dim == axis) continue;
    dims.push_back(dim);
    lines *= shape[dim];
  }
  std::stable_sort(dims.begin(), dims.end(), [&](std::int64_t left, std::int64_t right) {
    return std::abs(in_strides[left]) > std::abs(in_strides[right]);
  });
  if (length == 0 || lines == 0) return;
  if (recipe.kernel == Kernel::Dct1 && length < 2)
    throw std::invalid_argument("dct1 needs at least 2 points");
  const auto plan = get_plan<T>(recipe.kernel, length);
  const std::int64_t blocks = (lines + block_lines - 1) / block_lines;

  // Per-point load and store factors: sign, end-point weight and scale.
  std::vector<T> load(static_cast<std::size_t>(length)), store(load.size());
  for (std::int64_t j = 0; j < length; ++j) {
    double load_factor = (recipe.load_alt && j % 2) ? -1.0 : 1.0;
    double store_factor = (recipe.store_alt && j % 2) ? -recipe.scale : recipe.scale;
    if (j == 0) load_factor *= recipe.load_first, store_factor *= recipe.store_first;
    if (j == length - 1) load_factor *= recipe.load_last, store_factor *= recipe.store_last;
    load[j] = static_cast<T>(load_factor);
    store[j] = static_cast<T>(store_factor);
  }

  auto work = [&](std::int64_t first, std::int64_t last) {
    auto buffer = hwy::AllocateAligned<T>(
        static_cast<std::size_t>((length + plan->scratch_positions) * block_lines));
    if (!buffer) throw std::bad_alloc();
    T* block = buffer.get();
    T* scratch = block + length * block_lines;
    std::int64_t in_base[kVectors * kMaxLanes], out_base[kVectors * kMaxLanes];
    for (std::int64_t block_index = first; block_index < last; ++block_index) {
      const std::int64_t count = std::min(block_lines, lines - block_index * block_lines);
      // Where each line starts: its index over the other dimensions.
      for (std::int64_t line = 0; line < count; ++line) {
        std::int64_t remaining = block_index * block_lines + line, in_offset = 0, out_offset = 0;
        for (auto dim = dims.rbegin(); dim != dims.rend(); ++dim) {
          const std::int64_t index = remaining % shape[*dim];
          remaining /= shape[*dim];
          in_offset += index * in_strides[*dim];
          out_offset += index * out_strides[*dim];
        }
        in_base[line] = in_offset;
        out_base[line] = out_offset;
      }
      // Adjacent lines (each a step of 1 from the last): every position is
      // block_lines contiguous values, copied as kVectors vectors.
      const auto adjacent = [&](const std::int64_t* base) {
        if (count != block_lines) return false;
        for (std::int64_t line = 1; line < block_lines; ++line)
          if (base[line] != base[0] + line) return false;
        return true;
      };
      const bool adjacent_in = adjacent(in_base), adjacent_out = adjacent(out_base);
      // Contiguous lines: lanes x lanes tiles, one contiguous row per line,
      // each transposed in registers.
      const bool tile_in = kTiles && !adjacent_in && count == block_lines && in_step == 1;
      const bool tile_out = kTiles && !adjacent_out && count == block_lines && out_step == 1;

      std::int64_t position = 0;
      if (adjacent_in) {
        for (; position < length; ++position) {
          const T* source =
              in + in_base[0] + (recipe.load_flip ? length - 1 - position : position) * in_step;
          const auto factor = hn::Set(tag, load[position]);
          for (std::int64_t vec = 0; vec < kVectors; ++vec)
            detail::block_store(hn::Mul(factor, hn::LoadU(tag, source + vec * lanes)), block,
                                position, vec);
        }
      }
      // The flip is a template constant so tiles can stay in registers.
      // Group by group, so each pass streams through only `lanes` lines.
      const std::int64_t tiled = length - length % lanes;
      const auto tiles_in = [&](auto flip) {
        constexpr bool kFlip = decltype(flip)::value;
        for (std::int64_t vec = 0; vec < kVectors; ++vec)
          for (std::int64_t tile_start = 0; tile_start < tiled; tile_start += lanes) {
            const std::int64_t offset = kFlip ? length - tile_start - lanes : tile_start;
            hn::Vec<Tag> tile[kMaxLanes];
            for (std::int64_t line = 0; line < lanes; ++line)
              tile[line] = hn::LoadU(tag, in + in_base[vec * lanes + line] + offset);
            detail::transpose<T>(tile);
            for (std::int64_t lane = 0; lane < lanes; ++lane)
              detail::block_store(hn::Mul(hn::Set(tag, load[tile_start + lane]),
                                          tile[kFlip ? lanes - 1 - lane : lane]),
                                  block, tile_start + lane, vec);
          }
        position = tiled;
      };
      if constexpr (kTiles) {
        if (tile_in) {
          if (recipe.load_flip)
            tiles_in(std::true_type{});
          else
            tiles_in(std::false_type{});
        }
      }
      for (; position < length; ++position) {
        const std::int64_t source = (recipe.load_flip ? length - 1 - position : position) * in_step;
        T* row = block + position * block_lines;
        for (std::int64_t line = 0; line < count; ++line)
          row[line] = load[position] * in[in_base[line] + source];
        for (std::int64_t line = count; line < block_lines; ++line) row[line] = T(0);
      }

      detail::run(*plan, block, scratch);

      position = 0;
      if (adjacent_out) {
        for (; position < length; ++position) {
          T* destination =
              out + out_base[0] + (recipe.store_flip ? length - 1 - position : position) * out_step;
          const auto factor = hn::Set(tag, store[position]);
          for (std::int64_t vec = 0; vec < kVectors; ++vec)
            hn::StoreU(hn::Mul(factor, detail::block_load(block, position, vec)), tag,
                       destination + vec * lanes);
        }
      }
      const auto tiles_out = [&](auto flip) {
        constexpr bool kFlip = decltype(flip)::value;
        for (std::int64_t vec = 0; vec < kVectors; ++vec)
          for (std::int64_t tile_start = 0; tile_start < tiled; tile_start += lanes) {
            const std::int64_t offset = kFlip ? length - tile_start - lanes : tile_start;
            hn::Vec<Tag> tile[kMaxLanes];
            for (std::int64_t lane = 0; lane < lanes; ++lane)
              tile[kFlip ? lanes - 1 - lane : lane] =
                  hn::Mul(hn::Set(tag, store[tile_start + lane]),
                          detail::block_load(block, tile_start + lane, vec));
            detail::transpose<T>(tile);
            for (std::int64_t line = 0; line < lanes; ++line)
              hn::StoreU(tile[line], tag, out + out_base[vec * lanes + line] + offset);
          }
        position = tiled;
      };
      if constexpr (kTiles) {
        if (tile_out) {
          if (recipe.store_flip)
            tiles_out(std::true_type{});
          else
            tiles_out(std::false_type{});
        }
      }
      for (; position < length; ++position) {
        const std::int64_t destination =
            (recipe.store_flip ? length - 1 - position : position) * out_step;
        const T* row = block + position * block_lines;
        for (std::int64_t line = 0; line < count; ++line)
          out[out_base[line] + destination] = store[position] * row[line];
      }
    }
  };

  // Threads only pay off once each has a few hundred thousand points.
  constexpr std::int64_t kPointsPerThread = 131'072;  // 2^17
  const std::int64_t by_size = std::max<std::int64_t>(1, lines * length / kPointsPerThread);
  ThreadPool::global().parallel_for(blocks, std::min(nthreads, by_size), work);
}

}  // namespace orthel
