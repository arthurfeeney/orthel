// Fixed-size dct2, idct2 and dct4 for power-of-two N: the same steps as the
// recursions in dtt.hpp, with N a template parameter so the compiler unrolls
// them into straight-line code.
//
// A block holds N positions of width<T>() values, one per line: position j
// is kVectors<T> consecutive Highway vectors. Codelets transform a block in
// place.

#pragma once

#include <hwy/highway.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../math_constants.hpp"

namespace orthel {
namespace detail {

namespace hn = hwy::HWY_NAMESPACE;

template <class T>
using Tag = hn::ScalableTag<T>;

template <class T>
HWY_INLINE std::int64_t lanes() {
  return static_cast<std::int64_t>(hn::Lanes(Tag<T>()));
}

// Vectors per position: about 8 lines per block, so that per-block costs are
// shared by enough lines when vectors are narrow (2 doubles on NEON).
template <class T>
constexpr std::int64_t kVectors = std::max<std::int64_t>(
    1, 8 / static_cast<std::int64_t>(hn::MaxLanes(Tag<T>())));

// Lines per block, and values per position.
template <class T>
HWY_INLINE std::int64_t width() {
  return kVectors<T> * lanes<T>();
}

// Vector s of position j of the block x.
template <class T>
HWY_INLINE hn::Vec<Tag<T>> block_load(const T* x, std::int64_t j,
                                      std::int64_t s) {
  return hn::Load(Tag<T>(), x + j * width<T>() + s * lanes<T>());
}

template <class T>
HWY_INLINE void block_store(hn::Vec<Tag<T>> v, T* x, std::int64_t j,
                            std::int64_t s) {
  hn::Store(v, Tag<T>(), x + j * width<T>() + s * lanes<T>());
}

}  // namespace detail

namespace codelet {

namespace hn = hwy::HWY_NAMESPACE;
using detail::block_load;
using detail::block_store;
using detail::kVectors;
using detail::Tag;

// cos and sin of pi (2j + 1) / 4N, j < N / 2: the rotation in dct4<N>.
template <class T, std::int64_t N>
struct Rotation {
  T cs[N / 2], sn[N / 2];

  Rotation() {
    for (std::int64_t j = 0; j < N / 2; ++j) {
      const double angle =
          math::pi<double> * static_cast<double>(2 * j + 1) / (4.0 * N);
      cs[j] = static_cast<T>(std::cos(angle));
      sn[j] = static_cast<T>(std::sin(angle));
    }
  }

  static const Rotation& get() {
    static const Rotation rotation;
    return rotation;
  }
};

// Scratch for M positions.
template <class T, std::int64_t M>
struct Scratch {
  HWY_ALIGN T data[M * kVectors<T> * hn::MaxLanes(Tag<T>())];
};

template <class T, std::int64_t N>
void dct4(T* x);

template <class T, std::int64_t N>
void dct2(T* x) {
  if constexpr (N > 1) {
    constexpr std::int64_t m = N / 2, K = kVectors<T>;
    Scratch<T, m> u, v;
    for (std::int64_t j = 0; j < m; ++j)
      for (std::int64_t s = 0; s < K; ++s) {
        const auto a = block_load(x, j, s), b = block_load(x, N - 1 - j, s);
        block_store(hn::Add(a, b), u.data, j, s);
        block_store(hn::Sub(a, b), v.data, j, s);
      }
    dct2<T, m>(u.data);
    dct4<T, m>(v.data);
    for (std::int64_t q = 0; q < m; ++q)
      for (std::int64_t s = 0; s < K; ++s) {
        block_store(block_load(u.data, q, s), x, 2 * q, s);
        block_store(block_load(v.data, q, s), x, 2 * q + 1, s);
      }
  }
}

template <class T, std::int64_t N>
void idct2(T* x) {
  if constexpr (N > 1) {
    constexpr std::int64_t m = N / 2, K = kVectors<T>;
    const Tag<T> d;
    Scratch<T, m> u, v;
    for (std::int64_t q = 0; q < m; ++q)
      for (std::int64_t s = 0; s < K; ++s) {
        block_store(block_load(x, 2 * q, s), u.data, q, s);
        block_store(block_load(x, 2 * q + 1, s), v.data, q, s);
      }
    idct2<T, m>(u.data);
    dct4<T, m>(v.data);
    const auto half = hn::Set(d, T(0.5));
    const auto sm = hn::Set(d, T(1) / static_cast<T>(m));
    for (std::int64_t j = 0; j < m; ++j)
      for (std::int64_t s = 0; s < K; ++s) {
        const auto hu = hn::Mul(half, block_load(u.data, j, s));
        const auto sv = hn::Mul(sm, block_load(v.data, j, s));
        block_store(hn::Add(hu, sv), x, j, s);
        block_store(hn::Sub(hu, sv), x, N - 1 - j, s);
      }
  }
}

template <class T, std::int64_t N>
void dct4(T* x) {
  constexpr std::int64_t K = kVectors<T>;
  const Tag<T> d;
  if constexpr (N == 1) {
    const auto c = hn::Set(d, math::cos_pi_4<T>);
    for (std::int64_t s = 0; s < K; ++s)
      block_store(hn::Mul(c, block_load(x, 0, s)), x, 0, s);
  } else {
    constexpr std::int64_t m = N / 2;
    const auto& r = Rotation<T, N>::get();
    Scratch<T, m> a, b;
    for (std::int64_t j = 0; j < m; ++j) {
      const T sign = (j % 2) ? T(-1) : T(1);
      const auto c = hn::Set(d, r.cs[j]), sn = hn::Set(d, r.sn[j]);
      const auto gc = hn::Set(d, sign * r.cs[j]);
      const auto gs = hn::Set(d, sign * r.sn[j]);
      for (std::int64_t s = 0; s < K; ++s) {
        const auto lo = block_load(x, j, s), hi = block_load(x, N - 1 - j, s);
        block_store(hn::MulAdd(c, lo, hn::Mul(sn, hi)), a.data, j, s);
        block_store(hn::MulSub(gc, hi, hn::Mul(gs, lo)), b.data, j, s);
      }
    }
    dct2<T, m>(a.data);
    dct2<T, m>(b.data);
    for (std::int64_t s = 0; s < K; ++s) {
      block_store(block_load(a.data, 0, s), x, 0, s);
      block_store(hn::Neg(block_load(b.data, 0, s)), x, N - 1, s);
    }
    for (std::int64_t q = 1; q < m; ++q)
      for (std::int64_t s = 0; s < K; ++s) {
        block_store(
            hn::Add(block_load(a.data, q, s), block_load(b.data, m - q, s)), x,
            2 * q, s);
        block_store(
            hn::Sub(block_load(a.data, m - q, s), block_load(b.data, q, s)), x,
            N - 1 - 2 * q, s);
      }
  }
}

}  // namespace codelet
}  // namespace orthel
