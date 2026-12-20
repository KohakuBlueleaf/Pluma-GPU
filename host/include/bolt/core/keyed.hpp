// Random numbers keyed by what they decide (docs/implementation.md 0.6): a
// counter-based generator, a pure function of its key, so two estimators that decide
// the same thing draw the same number.
#pragma once

#include <cstdint>
#include <limits>

#include "bolt/core/real.hpp"
#include "bolt/core/host_device.hpp"

namespace bolt {

    // A bijective 64-bit mix (the finaliser of splitmix64).
    BOLT_HOST_DEVICE inline std::uint64_t mix64(std::uint64_t z) {
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // The uniform number in [0, 1) of the key (stream, sample, event, purpose): the top
    // bits of the hash, as many as Real's mantissa holds, so the value is exact and
    // below 1.
    BOLT_HOST_DEVICE inline Real keyed_uniform(std::uint64_t stream, std::uint64_t sample, std::uint64_t event,
                                               std::uint64_t purpose) {
        std::uint64_t h = mix64(stream);
        h = mix64(h ^ sample);
        h = mix64(h ^ event);
        h = mix64(h ^ purpose);
        constexpr int bits = std::numeric_limits<Real>::digits;
        constexpr Real scale = Real(1) / static_cast<Real>(std::uint64_t(1) << bits);
        return static_cast<Real>(h >> (64 - bits)) * scale;
    }

    // What a number decides: the emitter, the point on it (two), the direction (two),
    // a line's flight (its optical depth, docs/implementation.md 13).
    enum Purpose : std::uint64_t {
        PURPOSE_EMITTER = 1,
        PURPOSE_EMITTER_U = 2,
        PURPOSE_EMITTER_V = 3,
        PURPOSE_DIRECTION_U = 4,
        PURPOSE_DIRECTION_V = 5,
        PURPOSE_FLIGHT = 6,
        // Which technique a surface of the glTF model draws its direction by
        // (docs/implementation.md 13).
        PURPOSE_LOBE = 7,
        // Which branch a smooth dielectric takes (docs/implementation.md 13.2).
        PURPOSE_BRANCH = 8,
        // The offset of a pencil's lattice along its two coordinates (docs/implementation.md 7.2).
        PURPOSE_PENCIL_SHIFT_A = 9,
        PURPOSE_PENCIL_SHIFT_B = 10,
        // Whether the reference path continues after an event.
        PURPOSE_ROULETTE = 11,
    };

}  // namespace bolt
