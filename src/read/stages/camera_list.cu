// The camera's list of a picture size (FirstHits::order): the pixels whose first hit is a smooth material first, the others after, each part in the tiles' order. Made once from the
// first hits; the steps take the camera's lines from it, the repetitions use the same list.
#include <cub/cub.cuh>

#include "src/read/physics/layout.cuh"
#include "src/read/physics/tile_order.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        // Whether the camera's g-th line has a smooth glass or mirror for its first hit.
        __device__ __forceinline__ bool smooth_first(const SceneView& scene, const FirstHits& first, int g) {
            const int row = first.row[tile_pixel(g, first.width, first.height)];
            return row >= 0 && smooth_material(scene, scene.piece_mat[row]);
        }

        __global__ void flag_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ FirstHits first, int* scan, int total) {
            const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (g < total) {
                scan[g] = smooth_first(scene, first, g) ? 1 : 0;
            } else if (g == total) {
                scan[g] = 0;
            }
        }

        // A smooth line goes to the place its count says, a line of the other part after all the smooth ones.
        __global__ void place_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ FirstHits first, const int* scan, int total) {
            const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (g >= total) {
                return;
            }
            const int before = scan[g], smooth = scan[total];
            first.order[smooth_first(scene, first, g) ? before : smooth + g - before] = tile_pixel(g, first.width, first.height);
        }

    }  // namespace

    std::size_t camera_list_bytes(int total) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), total + 1);
        return bytes;
    }

    void launch_camera_list(const SceneView& scene, const FirstHits& first, int* scratch, char* storage, std::size_t storage_bytes, cudaStream_t stream) {
        const int total = first.width * first.height;
        flag_kernel<<<(total + 256) / 256, 256, 0, stream>>>(scene, first, scratch, total);
        std::size_t bytes = storage_bytes;
        cub::DeviceScan::ExclusiveSum(storage, bytes, scratch, scratch, total + 1, stream);
        place_kernel<<<(total + 255) / 256, 256, 0, stream>>>(scene, first, scratch, total);
    }

}  // namespace bcu
