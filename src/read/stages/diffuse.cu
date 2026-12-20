// The kernels of the queues whose work is the same for every event: a diffuse event reads its patch's arrival once (one thread an event:
// a fit lookup of 27 nodes at most), a line that left the scene reads the sky (one thread a line).
#include "src/read/physics/kept.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        // One thread an event: one fit lookup of at most 27 nodes, no shared work; events: up to 1.7 M.
        __global__ void diffuse_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture, const __grid_constant__ Queues queues, const __grid_constant__ Kept kept) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= queues.range[2 * Q_DIFFUSE + 1]) {
                return;
            }
            const int q = queues.order[queues.range[2 * Q_DIFFUSE] + i];
            if (take_kept(kept, lines, events, picture, q)) {
                return;
            }
            const float4 p = events.point[q], w = events.world[q];
            const int cell = events.cell[q], piece = events.piece[q], patch = queues.patch_of[q];
            const float3 point = make3(p.x, p.y, p.z), world = make3(w.x, w.y, w.z);
            float3 value;
            RowClass klass;
            // The Flight reader reads a camera event by the complement of the first flight where the flight's table has it (the event is ready); every
            // other event of it, and every event of the other readers, by the whole field (the surface fit is the Field reader's only).
            const float* emitted = scene.material_f + material_col::F * scene.piece_mat[scene.piece_first[cell] + piece] + material_col::EMITTED;
            // An event with a line (a partly covered surface's straight pass) or an emission is no `plain` event: the complement does not read it (reader.cpp).
            const bool emits = emitted[0] > 0.0f || emitted[1] > 0.0f || emitted[2] > 0.0f ||
                               scene.material_i[material_col::I * scene.piece_mat[scene.piece_first[cell] + piece] + material_col::OPACITY_MODE] != 0;
            if (scene.reader_flight != 0 && (lines.flags[q] & PF_READER) == 0 && !emits && read_diffuse_complement(scene, cell, piece, patch, point, world, &value)) {
                klass = ROW_COMPLEMENT;
                events.ready[q] = 1;
                events.chart[q] = scene.patch_i[patch_col::I * (scene.patch_first[cell] + patch) + patch_col::CHART];
            } else {
                klass = read_diffuse(scene, scene.reader_push != 0 ? nullptr : &scene.field_fit, cell, piece, patch, point, world, &value);
            }
            picture.value[q] = make_float4(value.x, value.y, value.z, 0.0f);
            picture.klass[q] = klass;
        }

        // One thread a line: a constant sum or one texel of the sky map; lines: up to 0.3 M.
        __global__ void sky_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Picture picture, const __grid_constant__ Queues queues) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= queues.range[2 * Q_SKY + 1]) {
                return;
            }
            const int q = queues.order[queues.range[2 * Q_SKY] + i];
            const float4 d = lines.direction[q];
            bool known = false;
            const float3 value = sky_radiance(scene, make3(d.x, d.y, d.z), &known);
            picture.value[q] = make_float4(value.x, value.y, value.z, 0.0f);
            picture.klass[q] = known ? ROW_SKY : ROW_SKY_LAMP;
        }

    }  // namespace

    void launch_diffuse(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Kept& kept, cudaStream_t stream) {
        diffuse_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(scene, lines, events, picture, queues, kept);
    }

    void launch_sky(const SceneView& scene, const Lines& lines, const Picture& picture, const Queues& queues, cudaStream_t stream) {
        sky_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(scene, lines, picture, queues);
    }

}  // namespace bcu
