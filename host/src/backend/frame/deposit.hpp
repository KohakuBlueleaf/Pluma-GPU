#pragma once
#ifdef BOLT_CUDA_DEPOSIT
#include "src/solve/correction/deposit.hpp"
#include "../empty/piece_shape.hpp"
#include "../stage_options.hpp"
#include "bolt/backend/assembly/assembled.hpp"
#include <chrono>
#include <climits>
#include <cstdio>
#include <future>

namespace bolt {
    inline auto describe_deposit(const AssembledScene& scene, float* mass) {
        const auto& itf = scene.faces;
        const auto& t = scene.table;
        std::vector<PieceShape> shape;
        for (const auto& p : itf.pieces)
            shape.push_back(shape_of(p));
        deposit::Description desc;
        auto& pieces = desc.pieces;
        auto& offsets = desc.offsets;
        for (int p = 0; p < int(shape.size()); ++p) {
            const auto& me = itf.pieces[p];
            const int out = itf.entry(p, SIDE_OUT, 0);
            int K = itf.parts[me.part].shared ? 0 : itf.K_of(me.cell);
            int begin = int(offsets.size());
            if (K) {
                for (auto nb : scene.correction_neighbours[p]) {
                    const auto& q = itf.pieces[nb.piece];
                    if (q.part != me.part || (q.iu == me.iu && q.iv == me.iv))
                        continue;
                    auto d = shape[nb.piece].centre - shape[p].centre;
                    offsets.push_back({itf.entry(nb.piece, SIDE_OUT, 0), d.x, d.y});
                }
                if (mass)
                    for (int o = out; o < out + K * K; ++o)
                        mass[o] = itf.measure(o) * (t.retained.empty() ? 1.f : t.retained[o]);
            }
            if (!mass)
                desc.areas.push_back(me.area);
            pieces.push_back({out, K, begin, int(offsets.size()), shape[p].reach.x, shape[p].reach.y});
        }
        return desc;
    }

    inline auto reserve_deposit(const AssembledScene& scene, SceneImage& image) {
        const auto& t = scene.table;
        return deposit::reserve(image, describe_deposit(scene, nullptr), scene.faces.entry_count(), int(t.M.size()),
                                scene.faces.entry_piece_of.data(), t.retained.empty() ? nullptr : t.retained.data(),
                                t.lines_moment.empty() ? nullptr : t.lines_moment.data(), t.G.rows.data(),
                                t.G.cols.data(), t.G.vals.data(), t.M.data());
    }
    inline auto stage_deposit(const AssembledScene& scene, int order) {
        const auto& t = scene.table;
        if (!order || !stage_options::fast() || !stage_options::enabled("BOLT_GPU_DEPOSIT") || t.M.empty() ||
            t.M.size() > INT_MAX || scene.correction_neighbours.size() != scene.faces.pieces.size())
            return std::future<std::shared_ptr<DepositPlan>>{};
        // The landing rule has finished. Only immutable frame data is read here.
        return std::async(std::launch::async, [&scene] {
            const auto start = std::chrono::steady_clock::now();
            const auto& t = scene.table;
            const auto& itf = scene.faces;
            const int n = itf.entry_count();
            std::vector<float> mass(n);
            auto [pieces, offsets, areas] = describe_deposit(scene, mass.data());
            auto plan = deposit::prepare(n, int(t.M.size()), int(pieces.size()), int(offsets.size()), pieces.data(),
                                         offsets.data(), itf.entry_piece_of.data(), mass.data(),
                                         t.retained.empty() ? nullptr : t.retained.data(),
                                         t.lines_moment.empty() ? nullptr : t.lines_moment.data(), t.G.rows.data(),
                                         t.G.cols.data(), t.G.vals.data(), t.M.data());
            std::printf("STAGE_DEPOSIT edges=%zu async_prepare_ms=%.3f\n", t.M.size(),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            return plan;
        });
    }
}  // namespace bolt
#endif
