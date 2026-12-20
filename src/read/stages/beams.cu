// The table of the parallel beams (device/beams.cuh), made once at load on the device: a row a pair of the scene, the views of its map, and the lists of the
// pairs of each kind.
#include <algorithm>
#include <vector>

#include "src/read/physics/beams.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        __global__ void beam_table_kernel(const __grid_constant__ SceneView scene, BeamRow* rows, BeamView* views) {
            const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (p < scene.light_pairs) {
                make_beam(scene, p, rows + p, views);
            }
        }

    }  // namespace

    void build_beam_table(SceneView* scene, int view_count) {
        const int pairs = scene->light_pairs;
        BeamRow* rows = device_array<BeamRow>(static_cast<std::size_t>(std::max(pairs, 1)));
        BeamView* views = device_array<BeamView>(static_cast<std::size_t>(std::max(view_count, 1)));
        if (pairs > 0) {
            beam_table_kernel<<<(pairs + 127) / 128, 128>>>(*scene, rows, views);
        }
        cudaDeviceSynchronize();
        std::vector<BeamRow> host(static_cast<std::size_t>(pairs));
        if (pairs > 0) {
            cudaMemcpy(host.data(), rows, host.size() * sizeof(BeamRow), cudaMemcpyDeviceToHost);
        }
        std::vector<int> parallel, general;
        for (int p = 0; p < pairs; ++p) {
            const int kind = host[static_cast<std::size_t>(p)].kind;
            if (kind == BEAM_PARALLEL) {
                parallel.push_back(p);
            } else if (kind == BEAM_GENERAL) {
                general.push_back(p);
            }
        }
        const auto upload = [](const std::vector<int>& v) {
            int* d = device_array<int>(std::max<std::size_t>(v.size(), 1));
            if (!v.empty()) {
                cudaMemcpy(d, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice);
            }
            return d;
        };
        scene->beam_rows = rows;
        scene->beam_views = views;
        scene->beam_parallel = upload(parallel);
        scene->beam_general = upload(general);
        scene->pencil_beams = 0;
        scene->pencil_general_beams = 0;
        for (const BeamRow& r : host) {
            scene->pencil_beams += r.pencil;
            scene->pencil_general_beams += r.pencil != 0 && r.kind == BEAM_GENERAL ? 1 : 0;
        }
        // The second part of a ramp (the receiver's own shadows) is made for a pair whose ramp is a walk (a parallel beam with an edge field and a width, the ramp switched on) in a cell
        // that lends its triangles (ramp_tail_cells): a scene where no beam is of that kind has no tail pool and none of the tail's passes.
        int ramp_on = 0;
        if (scene->light_i != nullptr) {
            cudaMemcpy(&ramp_on, scene->light_i, sizeof(int), cudaMemcpyDeviceToHost);
        }
        bool walks = false;
        for (const BeamRow& r : host) {
            walks = walks || (r.kind == BEAM_PARALLEL && r.pencil != 0 && r.edge0 != 0 && r.sp.width > 0.0f);
        }
        bool edge_field = false;
        for (const BeamRow& r : host) {
            edge_field = edge_field || r.edge0 != 0;
        }
        scene->ramp_walks_possible = ramp_on != 0 && edge_field ? 1 : 0;
        scene->ramp_tails_possible = ramp_on != 0 && walks && scene->ramp_tail_cells > 0 ? 1 : 0;
        // The clip and unapart kernels (the clip arena) serve the finite bins: a general beam that cannot give pencil pairs.
        bool finite = false;
        for (const BeamRow& r : host) {
            finite = finite || (r.kind == BEAM_GENERAL && r.pencil == 0);
        }
        scene->finite_bins_possible = finite ? 1 : 0;
        // The CPU's rule for keeping the mapped light of a camera's first event (Lights::fixed_direct): every cell is empty or declares a key-free transmission
        // (Ability EMPTY = bit 3, FIXED_TRANSMISSION = bit 13) and every mapped pencil is parallel. Only the declarations decide it, never a draw.
        bool fixed = pairs > 0;
        {
            std::vector<std::uint32_t> flags(static_cast<std::size_t>(std::max(scene->cells, 1)), 0u);
            if (scene->cells > 0) {
                cudaMemcpy(flags.data(), scene->cell_flags, static_cast<std::size_t>(scene->cells) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost);
            }
            for (int c = 0; c < scene->cells; ++c) {
                fixed = fixed && (flags[static_cast<std::size_t>(c)] & ((1u << 3) | (1u << 13))) != 0;
            }
            for (const BeamRow& r : host) {
                fixed = fixed && r.kind != BEAM_GENERAL;
            }
        }
        scene->fixed_direct_possible = fixed ? 1 : 0;
        scene->beam_parallel_count = static_cast<int>(parallel.size());
        scene->beam_general_count = static_cast<int>(general.size());
        std::printf("beam table: %d beams, %zu parallel, %zu general, %zu dark (no term); the ramp's second part (receiver's own shadows) possible: %d, a finite bin: %d, the mapped light of a first event fixed: %d, a ramp that is a walk: %d\n", pairs, parallel.size(), general.size(),
                    static_cast<std::size_t>(pairs) - parallel.size() - general.size(), scene->ramp_tails_possible, scene->finite_bins_possible, scene->fixed_direct_possible, scene->ramp_walks_possible);
    }

}  // namespace bcu
