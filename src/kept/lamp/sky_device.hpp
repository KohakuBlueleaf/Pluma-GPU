// The sky's mean radiance of each (cell, face, square) key on the card: plain data in, plain data out (sky_device.cu).
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace bolt::lamp_device {

    // A key: the square (rev of K x K) of a face with the frame (t1, t2, m) of the face, whose 32 x 32 directions the sky is looked up along.
    struct SkyKeyIn {
        int K = 1, rev = 0;
        float t1[3]{}, t2[3]{}, m[3]{};
    };

    // An environment: kind 0 a constant radiance, kind 1 a table of width x height radiances starting at `pixel_offset` (in pixels) of the pool.
    struct SkyEnvIn {
        int kind = 0, width = 0, height = 0;
        float radiance[3]{};
        std::size_t pixel_offset = 0;
    };

    // A sky function (the sky of one cell): its environments envs[first, first + count), summed in that order.
    struct SkyFunctionIn {
        std::size_t first = 0, count = 0;
    };

    struct SkyJob {
        std::vector<SkyKeyIn> keys;
        std::vector<SkyEnvIn> envs;
        std::vector<SkyFunctionIn> functions;
        std::vector<float> pixels;  // r g b of every table pixel, the tables one after the other
    };

    // The mean (r g b a key) of the radiance of the key's 32 x 32 directions summed over the functions, as the host's lay_sky finds it. False and
    // `why` when it does not fit `budget` bytes.
    bool sky_means_device(const SkyJob& job, std::size_t budget, std::vector<float>* means, std::string* why);

}  // namespace bolt::lamp_device
