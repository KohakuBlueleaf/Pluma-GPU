// The empty space's table of a scene's line-built cells made on an NVIDIA GPU
// (frontend/triangles/optix/empty/device_table.hpp), with the time of each part; cpu=1 makes the host's empty_table as
// well and prints where the two differ: the values (the entries one of them lacks among them), the columns' sums of
// differences, the sink, lost, spread and distance, and the first moments. Usage: empty_table_gpu [--numerics=FILE]
// SCENE WIDTH HEIGHT [key=value ...] Keys: n, K, s (the s x s rule, 8), c (the tolerance, 0.5), cpu=0|1, repeat=N.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real milliseconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real, std::milli>(Clock::now() - t0).count();
    }

    // The entries' places by (column, row).
    std::vector<std::size_t> ordered(const EmptyTable& t) {
        std::vector<std::size_t> at(t.G.vals.size());
        for (std::size_t i = 0; i < at.size(); ++i) {
            at[i] = i;
        }
        std::sort(at.begin(), at.end(), [&](std::size_t a, std::size_t b) {
            return t.G.cols[a] != t.G.cols[b] ? t.G.cols[a] < t.G.cols[b] : t.G.rows[a] < t.G.rows[b];
        });
        return at;
    }

    void compare(const EmptyTable& a, const EmptyTable& b) {
        const std::vector<std::size_t> pa = ordered(a), pb = ordered(b);
        const std::size_t ne = a.sink.size();
        std::vector<Real> column(ne, 0.0f), identity(ne, 0.0f);
        long common = 0, only_a = 0, only_b = 0;
        Real only = 0.0f, value = 0.0f, moment = 0.0f;
        const auto meets = [&](std::size_t i, std::size_t j) {
            const int ca = i < pa.size() ? a.G.cols[pa[i]] : INT32_MAX,
                      cb = j < pb.size() ? b.G.cols[pb[j]] : INT32_MAX;
            const int ra = i < pa.size() ? a.G.rows[pa[i]] : INT32_MAX,
                      rb = j < pb.size() ? b.G.rows[pb[j]] : INT32_MAX;
            return ca != cb ? (ca < cb ? -1 : 1) : ra != rb ? (ra < rb ? -1 : 1) : 0;
        };
        for (std::size_t i = 0, j = 0; i < pa.size() || j < pb.size();) {
            const int side = meets(i, j);
            const Real va = side <= 0 ? a.G.vals[pa[i]] : 0.0f, vb = side >= 0 ? b.G.vals[pb[j]] : 0.0f;
            const std::size_t col = static_cast<std::size_t>(side <= 0 ? a.G.cols[pa[i]] : b.G.cols[pb[j]]);
            column[col] += std::fabs(va - vb);
            identity[col] += vb;
            if (side == 0) {
                ++common;
                value = std::max(value, std::fabs(va - vb));
                for (std::size_t k = 0; k < 4; ++k) {
                    moment = std::max(moment, std::fabs(a.M[pa[i]][k] - b.M[pb[j]][k]));
                }
            } else {
                (side < 0 ? only_a : only_b) += 1;
                only = std::max(only, std::max(va, vb));
            }
            i += side <= 0 ? 1 : 0;
            j += side >= 0 ? 1 : 0;
        }
        std::printf("entries: in both %ld, the host's alone %ld, the device's alone %ld (the largest of them %.3e)\n",
                    common, only_a, only_b, only);
        std::printf("largest differences: value %.3e, moment %.3e\n", value, moment);
        std::vector<Real> l1;
        Real sink = 0.0f, lost = 0.0f, spread = 0.0f, distance = 0.0f, most_identity = 0.0f, at_most = 0.0f;
        for (std::size_t e = 0; e < ne; ++e) {
            const Real total = identity[e] + b.sink[e] + b.lost[e];
            if (total > 0.0f) {
                l1.push_back(column[e]);
                most_identity = std::max(most_identity, std::fabs(total - 1));
            }
            sink = std::max(sink, std::fabs(a.sink[e] - b.sink[e]));
            lost = std::max(lost, std::fabs(a.lost[e] - b.lost[e]));
            spread = std::max(spread, std::fabs(a.spread[e] - b.spread[e]));
            distance =
                std::max(distance, std::fabs(a.distance[e] - b.distance[e]) / std::max(a.distance[e], Real(1e-6f)));
        }
        std::sort(l1.begin(), l1.end());
        Real mean = 0.0f;
        for (const Real v : l1) {
            mean += v / static_cast<Real>(l1.size());
            at_most = std::max(at_most, v);
        }
        const auto at = [&](Real q) {
            return l1.empty() ? Real(0.0f) : l1[static_cast<std::size_t>(q * static_cast<Real>(l1.size() - 1))];
        };
        std::printf("a column's sum of differences: mean %.3e, median %.3e, p99 %.3e, p99.9 %.3e, most %.3e\n", mean,
                    at(0.5f), at(0.99f), at(0.999f), at_most);
        std::printf("largest differences: sink %.3e, lost %.3e, spread %.3e, distance (relative) %.3e; the device's "
                    "columns' sums less 1: %.3e\n",
                    sink, lost, spread, distance, most_identity);
    }

    int program_main(int argc, char** argv) {
        numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(
                argc, argv, {"SCENE WIDTH HEIGHT [key=value ...]", 3, {"n", "K", "s", "c", "cpu", "repeat"}}, &taken)) {
            return 2;
        }
        if (taken.positional.size() != 3) {
            std::fprintf(stderr, "usage: empty_table_gpu [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]\n");
            return 2;
        }
        const auto integer = [&](const char* k, int fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? fallback : std::stoi(it->second);
        };
        const auto scene = std::make_shared<const Scene>(
            load_scene(taken.positional[0], std::stoi(taken.positional[1]), std::stoi(taken.positional[2])));
        KindChoice kind;
        kind.formula = false;
        const UnifiedScene unified = unified_scene(scene, integer("n", 8), integer("K", 4), {}, kind);
        std::vector<AssemblyCell> cells;
        for (const UnifiedCell& u : unified.cells) {
            if (u.geometry.has_region()) {
                cells.push_back(assembly_cell(u));
            }
        }
        const Interface itf = build_interface(cells);
        const int s = integer("s", 8);
        const auto given = taken.keys.find("c");
        const Real c = given == taken.keys.end() ? EMPTY_TABLE_C_DEFAULT : static_cast<Real>(std::stof(given->second));
        const TablePipeline pipeline;
        std::printf("pipeline %.1f ms\n", pipeline.setup_ms());
        EmptyTable device;
        for (int run = 1; run <= integer("repeat", 1); ++run) {
            DeviceTableTimes tm;
            const DeviceTable kept =
                table_on_device(itf, s, c, [&]() -> const TablePipeline& { return pipeline; }, &tm);
            const auto t0 = Clock::now();
            device = kept.host();
            const Real down = milliseconds_since(t0);
            std::printf("run %d (ms): total %.1f = flatten %.1f, upload %.1f, reach %.1f, structure %.1f, nodes %.1f, "
                        "land %.1f, sums %.1f and the rest; batches %d (outgrown %d), nodes landed %lld, entries %zu, "
                        "device memory %.0f MB; brought to the host in %.1f\n",
                        run, tm.total, tm.flatten, tm.upload, tm.reach, tm.structure, tm.nodes, tm.land, tm.sums,
                        tm.batches, tm.outgrown, tm.leaves, device.G.vals.size(),
                        static_cast<Real>(tm.device_bytes) / 1048576, down);
            std::fflush(stdout);
        }
        if (integer("cpu", 0) != 0) {
            const auto t0 = Clock::now();
            const EmptyTable host = empty_table(itf, s, c);
            std::printf("host %.1f ms, nodes landed %ld, entries %zu\n", milliseconds_since(t0), host.counts.directions,
                        host.G.vals.size());
            compare(host, device);
        }
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program_main, argc, argv);
}
