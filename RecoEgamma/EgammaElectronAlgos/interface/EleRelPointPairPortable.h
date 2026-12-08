#ifndef RecoEgamma_EgammaElectronAlgos_interface_EleRelPointPairPortable_h
#define RecoEgamma_EgammaElectronAlgos_interface_EleRelPointPairPortable_h

#include <cmath>
#include <xtd/xtd.h>
#include "HeterogeneousCore/AlpakaMath/interface/deltaPhi.h"
#include "RecoEgamma/EgammaElectronAlgos/interface/Phys3DVector.h"

//==========================================================================
// When wanting to compute and compare several characteristics of one or two
// points, relatively to a given origin, using GPU-friendly Phys3DVector
//============================================================================

namespace egamma {

  template <typename T>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE auto relative_eta(const math::Phys3DVector<T>& p,
                                                        const math::Phys3DVector<T>& origin) -> T {
    const T tmp = math::diff_norm2(p, origin);
    const T pdiff = xtd::sqrt(tmp);
    const T z = p[2] - origin[2];

    return static_cast<T>(0.5) * xtd::log((pdiff + z) / (pdiff - z));
  }

  template <typename T>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE auto relative_phi(const math::Phys3DVector<T>& p1,
                                                        const math::Phys3DVector<T>& p2) -> T {
    const T phi = xtd::atan2(p1[1], p1[0]) - xtd::atan2(p2[1], p2[0]);
    return cms::alpakatools::reducePhiRange(phi);
  }

  template <typename T = double>
  class EleRelPointPairPortable {
  public:
    using Vec3 = egamma::math::Phys3DVector<T>;

    // Constructor to compute relative points
    constexpr EleRelPointPairPortable(const Vec3& p1, const Vec3& p2, const Vec3& origin)
        : relP1(p1 - origin), relP2(p2 - origin) {}

    // Calculate differences
    constexpr inline T dZ() const { return (relP1[2] - relP2[2]); }

    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE T dPerp() const {
      const T relP1_rho = relP1.rho();
      const T relP2_rho = relP2.rho();

      return (relP1_rho - relP2_rho);
    }

    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE auto dPhi() const { return relative_phi(relP1, relP2); }

  private:
    Vec3 relP1;  // Relative point 1
    Vec3 relP2;  // Relative point 2
  };

  template <typename T>
  EleRelPointPairPortable(const egamma::math::Phys3DVector<T>&,
                          const egamma::math::Phys3DVector<T>&,
                          const egamma::math::Phys3DVector<T>&) -> EleRelPointPairPortable<T>;

}  // namespace egamma

#endif  // RecoEgamma_EgammaElectronAlgos_interface_EleRelPointPairPortable_h
