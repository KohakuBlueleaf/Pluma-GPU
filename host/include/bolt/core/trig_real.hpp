// The routines of core/trig_shared.hpp and core/exp_log_shared.hpp for the library's `Real`: in single precision the
// shared routines (one for the host and the device), in the research build's wide type the library's own functions.
#pragma once

#include <cmath>
#include <type_traits>

#include "bolt/core/exp_log_shared.hpp"
#include "bolt/core/trig_shared.hpp"

namespace bolt {

    template <class R> inline void sin_cos_of(R x, R* sine, R* cosine) {
        if constexpr (std::is_same_v<R, float>) {
            trig::sin_cos(x, sine, cosine);
        } else {
            *sine = std::sin(x);
            *cosine = std::cos(x);
        }
    }
    template <class R> inline R atan2_of(R y, R x) {
        if constexpr (std::is_same_v<R, float>) {
            return trig::atan2_f(y, x);
        } else {
            return std::atan2(y, x);
        }
    }
    template <class R> inline R exp_of(R x) {
        if constexpr (std::is_same_v<R, float>) {
            return exp_log::exp_f(x);
        } else {
            return std::exp(x);
        }
    }

    template <class R> inline R log_of(R x) {
        if constexpr (std::is_same_v<R, float>) {
            return exp_log::log_f(x);
        } else {
            return std::log(x);
        }
    }
    template <class R> inline R expm1_of(R x) {
        if constexpr (std::is_same_v<R, float>) {
            return exp_log::expm1_f(x);
        } else {
            return std::expm1(x);
        }
    }

} // namespace bolt
