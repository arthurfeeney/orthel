#pragma once

namespace orthel {
namespace math {

// C++17 has no std::numbers; these are correctly rounded for float and double.
template <class T>
inline constexpr T pi = static_cast<T>(3.141592653589793238462643383279502884L);

// cos(pi / 4) = sin(pi / 4) = 1 / sqrt(2).
template <class T>
inline constexpr T cos_pi_4 =
    static_cast<T>(0.707106781186547524400844362104849039L);

}  // namespace math
}  // namespace orthel
