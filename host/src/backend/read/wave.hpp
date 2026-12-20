#pragma once
#ifdef BOLT_CUDA_READ
#include "flight_samples.hpp"
#include "bolt/backend/pencil/regions.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "spatial/transport.hpp"
#endif
#include "src/kept/field_read/connect_scene.hpp"
#include "bolt/core/keyed.hpp"
#include <functional>

namespace bolt::read2 {
    // The cell kernel can be an arbitrary callback. Keep both of its values
    // until the device draws the one connection, using its discrete-grid PDF.
    struct Pair {
        Vec3 origin, target[2];
        Colour before, value[2];
        uint64_t seed;
        int cell, target_cell, source, bin, small;
        Real probability;
        Vec3 axis{};  // For deferred bins small encodes -(pixel + 1).
        BOLT_HOST_DEVICE int choose() const {
            return keyed_uniform(seed, source, bin, 0x4152454100ULL + 6) < probability ? small : 1 - small;
        }
        BOLT_HOST_DEVICE Colour contribution(int index) const {
            const Real pdf = index == small ? probability : 1 - probability;
            return (Real(0.5) / pdf) * value[index];
        }
    };
    struct AreaEvent {
        uint64_t word[4]{};
        int piece = -1, lines = 0;
    };
    struct Lane {
        AreaEvent* event = nullptr;
        int pixel = 0;
        std::vector<Pair> pairs;
        Colour after{};
    };
    inline thread_local Lane* capture = nullptr;

    struct Seed {
        uint64_t stream, key;
        Vec2 shift;
    };
    struct Meeting {
        LineMeeting value;
        bool valid;
    };
    struct Pixel {
        int first, end;
        Colour after;
    };
    struct Term {
        Colour light;
        int fallback;
    };
    // One device scene for the primary and secondary waves and area visibility.
    struct WaveDevice {
        virtual ~WaveDevice() = default;
        virtual kept_gpu::Geometry geometry() const = 0;
        virtual void trace(const kept_gpu::Query*, int n, Meeting*, Seed*, uint64_t stream) = 0;
        virtual void direct(const Pair*, int m, const Pixel*, int n, Term*, signed char*,
                            const std::function<void(Pair*)>& generate) = 0;
    };
    std::unique_ptr<WaveDevice> make_wave(const read_connect::Scene& scene);
#ifdef BOLT_CUDA_READ
    struct Wave {
        static void sample(const Reader&, CameraBatch&, const std::vector<RegionEntry>*, const CarryCamera&,
                           const Reader::SkyFirstEvents&, std::vector<SpatialSample>&, LookupPicture&);
    };
#endif
}  // namespace bolt::read2
