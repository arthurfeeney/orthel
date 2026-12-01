// Fixed-size dct2, idct2 and dct4 for power-of-two lengths: the same steps as
// the recursions in dtt.hpp, with the length a template parameter so the
// compiler unrolls them into straight-line code.
//
// A block holds `Length` positions of block_lines<T>() values, one per line:
// a position is kVectorsPerPosition<T> consecutive Highway vectors. Codelets
// transform a block in place.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

#include <hwy/highway.h>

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
constexpr std::int64_t kVectorsPerPosition =
    std::max<std::int64_t>(1, 8 / static_cast<std::int64_t>(hn::MaxLanes(Tag<T>())));

// Lines per block, which is also the number of values in a position.
template <class T>
HWY_INLINE std::int64_t block_lines() {
  return kVectorsPerPosition<T> * lanes<T>();
}

// Vector `vec` of position `position` of `block`.
template <class T>
HWY_INLINE hn::Vec<Tag<T>> block_load(const T* block, std::int64_t position, std::int64_t vec) {
  return hn::Load(Tag<T>(), block + position * block_lines<T>() + vec * lanes<T>());
}

template <class T>
HWY_INLINE void block_store(hn::Vec<Tag<T>> value, T* block, std::int64_t position,
                            std::int64_t vec) {
  hn::Store(value, Tag<T>(), block + position * block_lines<T>() + vec * lanes<T>());
}

}  // namespace detail

namespace codelet {

namespace hn = hwy::HWY_NAMESPACE;
using detail::block_load;
using detail::block_store;
using detail::kVectorsPerPosition;
using detail::Tag;

// cos and sin of pi (2j + 1) / 4 Length, j < Length / 2: the rotation in
// dct4<Length>.
template <class T, std::int64_t Length>
struct Rotation {
  T cosines[Length / 2], sines[Length / 2];

  Rotation() {
    for (std::int64_t j = 0; j < Length / 2; ++j) {
      const double angle =
          std::numbers::pi_v<double> * static_cast<double>(2 * j + 1) / (4.0 * Length);
      cosines[j] = static_cast<T>(std::cos(angle));
      sines[j] = static_cast<T>(std::sin(angle));
    }
  }

  static const Rotation& get() {
    static const Rotation rotation;
    return rotation;
  }
};

// Scratch space for `Positions` positions.
template <class T, std::int64_t Positions>
struct Scratch {
  HWY_ALIGN T data[Positions * kVectorsPerPosition<T> * hn::MaxLanes(Tag<T>())];
};

template <class T, std::int64_t Length>
void dct4(T* block);

template <class T, std::int64_t Length>
void dct2(T* block) {
  if constexpr (Length > 1) {
    constexpr std::int64_t kHalf = Length / 2;
    Scratch<T, kHalf> sums, differences;
    for (std::int64_t j = 0; j < kHalf; ++j)
      for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
        const auto low = block_load(block, j, vec);
        const auto high = block_load(block, Length - 1 - j, vec);
        block_store(hn::Add(low, high), sums.data, j, vec);
        block_store(hn::Sub(low, high), differences.data, j, vec);
      }
    dct2<T, kHalf>(sums.data);
    dct4<T, kHalf>(differences.data);
    for (std::int64_t j = 0; j < kHalf; ++j)
      for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
        block_store(block_load(sums.data, j, vec), block, 2 * j, vec);
        block_store(block_load(differences.data, j, vec), block, 2 * j + 1, vec);
      }
  }
}

template <class T, std::int64_t Length>
void idct2(T* block) {
  if constexpr (Length > 1) {
    constexpr std::int64_t kHalf = Length / 2;
    const Tag<T> tag;
    Scratch<T, kHalf> evens, odds;
    for (std::int64_t j = 0; j < kHalf; ++j)
      for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
        block_store(block_load(block, 2 * j, vec), evens.data, j, vec);
        block_store(block_load(block, 2 * j + 1, vec), odds.data, j, vec);
      }
    idct2<T, kHalf>(evens.data);
    dct4<T, kHalf>(odds.data);
    const auto even_scale = hn::Set(tag, T(0.5));
    const auto odd_scale = hn::Set(tag, T(1) / static_cast<T>(kHalf));
    for (std::int64_t j = 0; j < kHalf; ++j)
      for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
        const auto even = hn::Mul(even_scale, block_load(evens.data, j, vec));
        const auto odd = hn::Mul(odd_scale, block_load(odds.data, j, vec));
        block_store(hn::Add(even, odd), block, j, vec);
        block_store(hn::Sub(even, odd), block, Length - 1 - j, vec);
      }
  }
}

template <class T, std::int64_t Length>
void dct4(T* block) {
  const Tag<T> tag;
  if constexpr (Length == 1) {
    // cos(pi / 4) = sqrt(2) / 2, where halving is exact.
    const auto factor = hn::Set(tag, std::numbers::sqrt2_v<T> / T(2));
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec)
      block_store(hn::Mul(factor, block_load(block, 0, vec)), block, 0, vec);
  } else {
    constexpr std::int64_t kHalf = Length / 2;
    const auto& rotation = Rotation<T, Length>::get();
    Scratch<T, kHalf> first, second;
    for (std::int64_t j = 0; j < kHalf; ++j) {
      const T sign = (j % 2) ? T(-1) : T(1);
      const auto cosine = hn::Set(tag, rotation.cosines[j]);
      const auto sine = hn::Set(tag, rotation.sines[j]);
      const auto signed_cosine = hn::Set(tag, sign * rotation.cosines[j]);
      const auto signed_sine = hn::Set(tag, sign * rotation.sines[j]);
      for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
        const auto low = block_load(block, j, vec);
        const auto high = block_load(block, Length - 1 - j, vec);
        block_store(hn::MulAdd(cosine, low, hn::Mul(sine, high)), first.data, j, vec);
        block_store(hn::MulSub(signed_cosine, high, hn::Mul(signed_sine, low)), second.data, j,
                    vec);
      }
    }
    dct2<T, kHalf>(first.data);
    dct2<T, kHalf>(second.data);
    for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
      block_store(block_load(first.data, 0, vec), block, 0, vec);
      block_store(hn::Neg(block_load(second.data, 0, vec)), block, Length - 1, vec);
    }
    for (std::int64_t j = 1; j < kHalf; ++j)
      for (std::int64_t vec = 0; vec < kVectorsPerPosition<T>; ++vec) {
        block_store(
            hn::Add(block_load(first.data, j, vec), block_load(second.data, kHalf - j, vec)), block,
            2 * j, vec);
        block_store(
            hn::Sub(block_load(first.data, kHalf - j, vec), block_load(second.data, j, vec)), block,
            Length - 1 - 2 * j, vec);
      }
  }
}

}  // namespace codelet
}  // namespace orthel
