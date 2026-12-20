// What the scene can have, decided once at load from its tables (the pieces' materials, the patches), so that the read does not launch a stage the scene cannot have.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "src/read/physics/layout.cuh"
#include "src/read/physics/lobe_mask.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/sky_draws.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        enum Need : int { NEED_DIRECTIONAL_PIECE, NEED_COAT_PIECE, NEED_LOBE_MASK, NEED_SMOOTH, NEED_WARP_SPAWN, NEED_NONUNIFORM_PATCH, NEED_COUNT };

        // One thread a piece (the first `pieces` threads) or a patch row (the next `patch_rows`): which of the needs it makes possible.
        __global__ void needs_kernel(const __grid_constant__ SceneView scene, int pieces, int patch_rows, int* needs) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < pieces) {
                const int material = scene.piece_mat[i];
                if (directional_class(scene, material) == ROW_DIRECTIONAL) {
                    needs[NEED_DIRECTIONAL_PIECE] = 1;
                }
                if (sharp_layout(scene, material).coat) {
                    needs[NEED_COAT_PIECE] = 1;
                }
                if (lobe_mask_used(scene, material)) {
                    needs[NEED_LOBE_MASK] = 1;
                }
                if (smooth_material(scene, material)) {
                    needs[NEED_SMOOTH] = 1;
                }
                if (spawn_by_warp_always(scene, material)) {
                    needs[NEED_WARP_SPAWN] = 1;
                }
            } else if (i < pieces + patch_rows) {
                if (scene.patch_i[patch_col::I * (i - pieces) + patch_col::UNIFORM] == 0) {
                    needs[NEED_NONUNIFORM_PATCH] = 1;
                }
            }
        }

    }  // namespace

    namespace {

        // The guide table of the cdfs (device/sky_draws.cuh sky_pick_guided): a thread a (cdf, g), the first index in [0, n + 1] whose cdf is above g / size, the cdfs of `rows` tables n + 1 apart.
        __global__ void sky_guide_kernel(const float* cdf, int n, int rows, int* guide) {
            const long long size = sky_guide_size(n), at = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (at >= rows * (size + 1)) {
                return;
            }
            const long long row = at / (size + 1), g = at - row * (size + 1);
            const float* c = cdf + row * (n + 1);
            const float t = static_cast<float>(g) / static_cast<float>(size);
            int lo = 0, hi = n + 1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (c[mid] > t) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            guide[at] = lo;
        }

        // The guide tables of the scene's sky maps (device memory kept for the read): the row cdf's and the column cdfs' of each map item.
        void build_sky_guides(SceneView* scene, const std::vector<int>& items) {
            const int count = scene->empty_items;
            std::vector<int> row_first(count), column_first(count), first(2 * static_cast<std::size_t>(count), 0);
            cudaMemcpy(row_first.data(), scene->empty_row_cdf_first, count * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(column_first.data(), scene->empty_column_cdf_first, count * sizeof(int), cudaMemcpyDeviceToHost);
            long long rows_total = 0, columns_total = 0;
            for (int k = 0; k < count; ++k) {
                if (items[3 * static_cast<std::size_t>(k)] == 4) {
                    const int width = items[3 * static_cast<std::size_t>(k) + 1], height = items[3 * static_cast<std::size_t>(k) + 2];
                    first[2 * static_cast<std::size_t>(k)] = static_cast<int>(rows_total);
                    first[2 * static_cast<std::size_t>(k) + 1] = static_cast<int>(columns_total);
                    rows_total += sky_guide_size(height) + 1;
                    columns_total += static_cast<long long>(height) * (sky_guide_size(width) + 1);
                }
            }
            if (rows_total == 0) {
                return;
            }
            int *row_guide = nullptr, *column_guide = nullptr, *first_d = nullptr;
            cudaMalloc(reinterpret_cast<void**>(&row_guide), rows_total * sizeof(int));
            cudaMalloc(reinterpret_cast<void**>(&column_guide), columns_total * sizeof(int));
            cudaMalloc(reinterpret_cast<void**>(&first_d), first.size() * sizeof(int));
            cudaMemcpy(first_d, first.data(), first.size() * sizeof(int), cudaMemcpyHostToDevice);
            for (int k = 0; k < count; ++k) {
                if (items[3 * static_cast<std::size_t>(k)] != 4) {
                    continue;
                }
                const int width = items[3 * static_cast<std::size_t>(k) + 1], height = items[3 * static_cast<std::size_t>(k) + 2];
                const long long rows_n = sky_guide_size(height) + 1, columns_n = static_cast<long long>(height) * (sky_guide_size(width) + 1);
                sky_guide_kernel<<<static_cast<unsigned>((rows_n + 127) / 128), 128>>>(scene->empty_row_cdf + row_first[static_cast<std::size_t>(k)], height, 1, row_guide + first[2 * static_cast<std::size_t>(k)]);
                sky_guide_kernel<<<static_cast<unsigned>((columns_n + 127) / 128), 128>>>(scene->empty_column_cdf + column_first[static_cast<std::size_t>(k)], width, height,
                                                                                        column_guide + first[2 * static_cast<std::size_t>(k) + 1]);
            }
            cudaDeviceSynchronize();
            scene->empty_guide_row = row_guide;
            scene->empty_guide_column = column_guide;
            scene->empty_guide_first = first_d;
            std::printf("the sky maps' guide tables: %.1f MB\n", static_cast<float>(rows_total + columns_total) * sizeof(int) / 1048576.0f);
        }

    }  // namespace

    void build_sky_broad(SceneView* scene, int draws, bool partial_pieces) {
        scene->sky_broad = 0;
        if (scene->empty_items <= 0 || scene->connector_count <= 0) {
            return;
        }
        std::vector<int> items(3 * static_cast<std::size_t>(scene->empty_items));
        cudaMemcpy(items.data(), scene->empty_item_i, items.size() * sizeof(int), cudaMemcpyDeviceToHost);
        int envs = 0, narrow = 0;
        for (int k = 0; k < scene->empty_items; ++k) {
            const int kind = items[3 * static_cast<std::size_t>(k)];
            (kind == 3 || kind == 4 ? envs : narrow) += 1;
        }
        int empty[3] = {};
        cudaMemcpy(empty, scene->empty_i, sizeof empty, cudaMemcpyDeviceToHost);
        // The broad part is the empty space's own only where its sky has no lattice of pencils (sky_d 0) and is a field, not lines.
        if (envs == 0 || empty[1] != 0 || empty[2] != 0) {
            return;
        }
        std::vector<int> sources(static_cast<std::size_t>(scene->connector_count)), mapped(static_cast<std::size_t>(std::max(scene->light_mapped_count, 0)));
        cudaMemcpy(sources.data(), scene->connector_sources, sources.size() * sizeof(int), cudaMemcpyDeviceToHost);
        if (!mapped.empty()) {
            cudaMemcpy(mapped.data(), scene->light_mapped_cells, mapped.size() * sizeof(int), cudaMemcpyDeviceToHost);
        }
        int k = -1;
        for (int i = 0; i < scene->connector_count; ++i) {
            if (sources[static_cast<std::size_t>(i)] == scene->empty_cell) {
                k = i;
            }
        }
        if (k < 0) {
            return;
        }
        // (a source with narrow items and no map keeps its connections to them: the broad part is the field's then, as in the CPU's reader)
        const bool has_map = std::find(mapped.begin(), mapped.end(), scene->empty_cell) != mapped.end();
        if (!has_map && narrow > 0) {
            return;
        }
        if (partial_pieces) {
            throw std::runtime_error("the sky's broad part sampled at the receiver is not read for a scene with partly covering pieces (its visibility is a bit a draw)");
        }
        scene->sky_broad = 1;
        scene->sky_k = k;
        scene->sky_envs = envs;
        scene->sky_draws = draws;
        scene->sky_stride = sky_stride(draws);
        build_sky_guides(scene, items);
        std::printf("the sky's broad part is sampled at the receiver: %d environment(s), %d draws an event\n", envs, draws);
    }

    void build_scene_needs(SceneView* scene, int pieces, int patch_rows) {
        int* d = device_array<int>(NEED_COUNT);
        cudaMemset(d, 0, NEED_COUNT * sizeof(int));
        const int n = pieces + patch_rows;
        if (n > 0) {
            needs_kernel<<<(n + 127) / 128, 128>>>(*scene, pieces, patch_rows, d);
        }
        int h[NEED_COUNT] = {};
        cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
        // An event is in the directional queue where its piece's material is of the directional class and its patch is not a uniform diffuse one (a patch that is not uniform, or a coat).
        scene->directional_possible = h[NEED_DIRECTIONAL_PIECE] != 0 && (h[NEED_NONUNIFORM_PATCH] != 0 || h[NEED_COAT_PIECE] != 0) ? 1 : 0;
        // The step classifies only the events whose spawn reads the lobes' mask (a rough surface, a coat): those are the step's directional events.
        scene->lobe_mask_possible = scene->directional_possible != 0 && h[NEED_LOBE_MASK] != 0 ? 1 : 0;
        scene->smooth_possible = h[NEED_SMOOTH];
        scene->warp_spawn_possible = h[NEED_WARP_SPAWN] != 0 || scene->lobe_mask_possible != 0 ? 1 : 0;
        std::printf("the scene can have: pencil pairs %d beams (%d general), directional events %d, lobe masks at the steps %d, smooth spawns %d, warp spawns %d\n", scene->pencil_beams, scene->pencil_general_beams,
                    scene->directional_possible, scene->lobe_mask_possible, scene->smooth_possible, scene->warp_spawn_possible);
    }

}  // namespace bcu
