// The camera's line of a pixel: its direction from the scene's camera and the key from the pixel's stream (backend/carry/camera.cpp direction,
// backend/read/reader.cpp sample). Compiles for the device.
#pragma once
#include "src/read/physics/lines.cuh"
#include "src/read/physics/scene.cuh"
#include "src/read/physics/tile_order.cuh"

namespace bcu {

    // The direction of the camera's line through the pixel q of a picture of width x height (backend/carry/camera.cpp direction).
    BCU_FN float3 camera_direction(const SceneView& scene, int width, int height, int q) {
        const float* c = scene.camera;
        const float3 forward = normalize(make3(c[3], c[4], c[5]));
        const float3 up = make3(c[9], c[10], c[11]);
        const float3 right = normalize(cross(forward, up));
        const float3 above = cross(right, forward);
        const float tan_y = c[12], tan_x = tan_y * static_cast<float>(width) / static_cast<float>(height);
        const int i = q % width, j = q / width;
        const float x = (2.0f * (static_cast<float>(i) + 0.5f) / static_cast<float>(width) - 1.0f) * tan_x;
        const float y = (2.0f * (static_cast<float>(j) + 0.5f) / static_cast<float>(height) - 1.0f) * tan_y;
        return normalize(forward + x * right - y * above);
    }

    // The camera line of the pixel `q` of a picture of width x height lines written to the slot `slot` of the lines: the line's
    // start and key, and the state of the path it starts (weight 1, share 1, nothing met before).
    __device__ inline void camera_line_make(const SceneView& scene, int width, int height, std::uint64_t stream, const Lines& lines, int slot, int q) {
        const float* c = scene.camera;
        const float3 d = camera_direction(scene, width, height, q);
        lines.direction[slot] = make_float4(d.x, d.y, d.z, 0.0f);
        lines.origin[slot] = make_float4(c[0], c[1], c[2], 0.0f);
        lines.start_cell[slot] = -1;
        lines.start_piece[slot] = -1;
        lines.mode[slot] = LINE_CAMERA;
        lines.steps[slot] = 0;
        // The sample 0 of the pixel: the pixel's stream, then the key of its first sample.
        const std::uint64_t pixel_stream = mix64(static_cast<std::uint64_t>(q) ^ mix64(stream));
        lines.key[slot] = mix64(pixel_stream ^ mix64(lines.sample + static_cast<std::uint64_t>(lines.camera_rep) + 1));
        lines.rep[slot] = lines.camera_rep;
        lines.pixel[slot] = q;
        lines.stream[slot] = pixel_stream;
        lines.weight[slot] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        lines.share[slot] = 1.0f;
        lines.events[slot] = 0;
        lines.flags[slot] = 0;
        lines.pushes[slot] = 0;
        lines.hit_share[slot] = 1.0f;
        lines.branch_gain[slot] = 1.0f;
        lines.chain[slot] = 0;
        lines.extra[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

}  // namespace bcu
