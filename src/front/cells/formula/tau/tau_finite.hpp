// The finiteness test of tau's product, written once for the host and the device (private to
// frontend/formula/device/tau). A number is finite when x - x is 0 (an infinity or a not-a-number gives a
// not-a-number); the library's own `isfinite` is not used so that the host's check and the device's flag are the same
// expression.
#pragma once

#if defined(__CUDACC__)
#define TAU_FINITE_HD __host__ __device__
#else
#define TAU_FINITE_HD
#endif

namespace bolt::tau {

    TAU_FINITE_HD inline bool tau_finite(float x) {
        return x - x == 0.0f;
    }

} // namespace bolt::tau
