#ifndef HeterogeneousCore_AlpakaMath_deltaPhi_h
#define HeterogeneousCore_AlpakaMath_deltaPhi_h

#include <alpaka/alpaka.hpp>
#include <xtd/xtd.h>

namespace cms::alpakatools {

  // reduce to [-pi,pi]
  template <std::floating_point T>
  ALPAKA_FN_HOST_ACC inline T reducePhiRange(T x) {
    constexpr T o2pi = T{1.} / (T{2.} * std::numbers::pi_v<T>);
    if (xtd::abs(x) <= std::numbers::pi_v<T>)
      return x;
    T n = xtd::round(x * o2pi);
    return x - n * T{2.} * std::numbers::pi_v<T>;
  }

  template <typename T>
  ALPAKA_FN_HOST_ACC inline T phi(T x, T y) {
    return reducePhiRange(std::numbers::pi_v<T> + xtd::atan2(-y, -x));
  }

  template <typename T>
  ALPAKA_FN_HOST_ACC inline T deltaPhi(T x1, T y1, T x2, T y2) {
    return xtd::atan2(x1 * y2 - x2 * y1, x1 * x2 + y1 * y2);
  }

  template <typename T>
  ALPAKA_FN_HOST_ACC inline T deltaPhi(T phi1, T phi2) {
    return reducePhiRange(phi1 - phi2);
  }

}  // namespace cms::alpakatools

#endif
