#pragma once
#include <chrono>
#include <atomic>

#include "follow.hpp"

namespace bolt::lamp_detail {
    // In a kept survey no event has positive share yet. Every record of
    // an origin therefore uses that origin's unique global unknown as its
    // bundle. Stable counting by receiving piece leaves bundles contiguous,
    // and preserves the original floating-point order inside each one.
    inline EventShares survey_shares(const AssembledScene& scene, const std::vector<std::vector<EventRecord>>& origins,
                                     const std::vector<std::unique_ptr<SubCells>>& cells,
                                     const std::vector<Real>& spread) {
        EventShares result;
        result.r.resize(cells.size());
        std::vector<size_t> base(cells.size() + 1);
        for (size_t c = 0; c < cells.size(); ++c) {
            const auto n = scene.cell_entries[c].pieces.size();
            result.r[c].assign(n, ray_share(ShareSetting::NEEDED, true, nullptr, 0));
            base[c + 1] = base[c] + n;
        }
        std::vector<size_t> offsets(base.back() + 1);
        for (const auto& origin : origins)
            for (const auto& e : origin)
                ++offsets[base[e.cell] + e.piece + 1];
        for (size_t i = 1; i < offsets.size(); ++i)
            offsets[i] += offsets[i - 1];
        auto cursor = offsets;
        std::vector<const EventRecord*> events(offsets.back());
        for (const auto& origin : origins)
            for (const auto& e : origin)
                events[cursor[base[e.cell] + e.piece]++] = &e;

        // The grid cache is lazy. A piece and all its grid sizes belong to
        // a single worker. Reuse its counters across successive bundles.
#pragma omp parallel
        {
            std::array<BinCount, 3> pooled;
#pragma omp for schedule(dynamic, 8)
            for (long k = 0; k < static_cast<long>(base.back()); ++k) {
                size_t first = offsets[k], end = offsets[k + 1];
                if (first == end)
                    continue;
                const int c = events[first]->cell, piece = events[first]->piece;
                const auto& sub = *cells[c];
                const auto group = scene.cell_entries[c].out_group[piece];
                const auto measure = sub.measure(true, group.first);
                std::array<Real, 4> position_measure{};
                for (int i = 0; i < SUB_CELLS; ++i)
                    position_measure[i % 4] += measure[i];
                Real receiver = 0;
                for (int i = 0; i < group.count; ++i)
                    receiver += spread[scene.numbering.out_global[c][group.first + i]];
                if (group.count > 0)
                    receiver /= Real(group.count);

                Real& share = result.r[c][piece];
                while (first < end) {
                    size_t last = first;
                    Real sum = 0, sq = 0;
                    do {
                        const auto v = events[last++]->weight;
                        const Real w = (v.x + v.y + v.z) / 3.0;
                        sum += w;
                        sq += w * w;
                    } while (last < end && events[last]->bundle == events[first]->bundle);
                    const auto& grid = sub.grid(piece, grid_side(sum * sum / sq, 1));
                    for (auto& channel : pooled) {
                        channel.sum = channel.square = 0;
                        channel.bin.assign(grid.measure.size(), 0);
                    }
                    std::array<PositionCount, 3> position{};
                    for (; first < last; ++first) {
                        const auto& e = *events[first];
                        const int pos = sub.of(true, group.first, e.st, {0, 0, 1}) % 4, at = grid.cell(e.st);
                        const Real w[] = {e.weight.x, e.weight.y, e.weight.z};
                        for (int ch = 0; ch < 3; ++ch) {
                            position[ch].add(pos, w[ch]);
                            pooled[ch].add(at, w[ch]);
                        }
                    }
                    for (int ch = 0; ch < 3; ++ch) {
                        const auto stat = position_stat(position[ch], position_measure, pooled[ch], grid.measure);
                        share = std::max(share, ray_share(ShareSetting::NEEDED, true, &stat, receiver));
                    }
                }
            }
        }
        return result;
    }
}  // namespace bolt::lamp_detail

#ifdef BOLT_KEPT_RESIDENT
#include "src/kept/relation/kept_survey.hpp"
#include <climits>
#include <numeric>
namespace bolt::lamp_detail {
    inline EventShares device_shares(const AssembledScene& scene, const std::vector<std::vector<EventRecord>>& origins,
                                     const std::vector<std::unique_ptr<SubCells>>& cells,
                                     const std::vector<Real>& spread, resident::EventBatch& batch) {
        EventShares result;
        result.r.resize(cells.size());
        std::vector<int> base(cells.size() + 1), offsets(origins.size() + 1);
        for (size_t c = 0; c < cells.size(); ++c) {
            const auto size = scene.cell_entries[c].pieces.size();
            result.r[c].resize(size);
            base[c + 1] = base[c] + int(size);
        }
        size_t count = 0;
        for (size_t w = 0; w < origins.size(); ++w) {
            count += origins[w].size();
            if (count > size_t(INT_MAX / 3)) {
                if (batch.data)
                    throw std::overflow_error("kept survey exceeds device indexing");
                return survey_shares(scene, origins, cells, spread);
            }
            if (batch.data && w < batch.ranges.size()) {
                auto& r = batch.ranges[w];
                r.offset = batch.size;
                r.host_start = offsets[w];
                r.host_count = int(origins[w].size());
                if (size_t(batch.size) + r.count + r.host_count > size_t(INT_MAX / 3))
                    throw std::overflow_error("kept event view exceeds device indexing");
                batch.size += r.count + r.host_count;
            }
            offsets[w + 1] = int(count);
        }
        std::vector<resident::SurveySample> samples(count);
        std::vector<resident::SurveyGrid> grids(base.back());
#pragma omp parallel for schedule(static)
        for (long w = 0; w < long(origins.size()); ++w) {
            int i = offsets[w];
            for (const auto& e : origins[w])
                samples[i++] = {base[e.cell] + e.piece, e.bundle, e.st, e.weight};
        }
        // Geometry is owned by the host SubCells lazy polygon cache. The
        // 2x2 grid cuts are exactly the position medians. Its two measures
        // have different normalization orders, so retain both.
        std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 32)
        for (int i = 0; i < base.back(); ++i) {
            try {
                const int c = int(std::upper_bound(base.begin(), base.end(), i) - base.begin()) - 1;
                if (!cells[c])
                    continue;
                const int piece = i - base[c];
                auto group = scene.cell_entries[c].out_group[piece];
                auto& g = grids[i];
                if (!group.count)
                    continue;
                for (int j = 0; j < group.count; ++j)
                    g.receiver += spread[scene.numbering.out_global[c][group.first + j]];
                g.receiver /= Real(group.count);
                if (!(g.receiver > 0))
                    continue;
                const auto measure = cells[c]->measure(true, group.first);
                for (int j = 0; j < SUB_CELLS; ++j)
                    g.quarter[j % 4] += measure[j];
                const auto& grid = cells[c]->grid(piece, 2);
                g.median = {grid.s_cut[0], grid.t_cut[0]};
                std::copy_n(grid.measure.begin(), 4, g.measure);
            } catch (...) {
#pragma omp critical(kept_grid_error)
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        auto values = resident::survey_gpu(grids, samples, batch, base);
        if (batch.data)
            std::printf("KEPT_EVENT_VIEW combined=%d host=%zu\n", batch.size, count);
        int wide = 0;
        for (size_t c = 0; c < cells.size(); ++c)
            for (size_t i = 0; i < result.r[c].size(); ++i) {
                auto v = values[base[c] + i];
                result.r[c][i] = v.share;
                wide += v.adaptive;
            }
        size_t retry = 0;
        if (wide) {
            // Recompute every bundle of an adaptive piece together. The
            // existing lazy polygon grids stay on their owning host thread.
            std::vector<std::vector<EventRecord>> extra(1);
            if (batch.data) {
                for (const auto& x : samples) {
                    if (!values[x.piece].adaptive)
                        continue;
                    const int c = int(std::upper_bound(base.begin(), base.end(), x.piece) - base.begin()) - 1;
                    extra[0].push_back({c, x.piece - base[c], x.bundle, x.st, x.weight});
                }
            } else
                for (const auto& row : origins)
                    for (const auto& e : row)
                        if (values[base[e.cell] + e.piece].adaptive)
                            extra[0].push_back(e);
            retry = extra[0].size();
            auto fallback = survey_shares(scene, extra, cells, spread);
            for (size_t c = 0; c < cells.size(); ++c)
                for (size_t i = 0; i < result.r[c].size(); ++i)
                    if (values[base[c] + i].adaptive)
                        result.r[c][i] = fallback.r[c][i];
        }
        if (wide && batch.data) {
            batch.invalidate.resize(batch.ranges.size());
            for (size_t w = 0; w < batch.ranges.size(); ++w) {
                auto r = batch.ranges[w];
                for (int i = 0; i < r.count; ++i) {
                    const int piece = samples[r.offset + i].piece;
                    const int c = int(std::upper_bound(base.begin(), base.end(), piece) - base.begin()) - 1;
                    if (result.at(c, piece - base[c]) > 0)
                        batch.invalidate[w] = 1;
                }
            }
        }
        std::printf("KEPT_SURVEY samples=%zu pieces=%d adaptive_pieces=%d adaptive_events=%zu\n",
                    batch.data ? size_t(batch.size) : count, base.back(), wide, retry);
        return result;
    }
}  // namespace bolt::lamp_detail
#endif

#ifdef BOLT_KEPT_RESIDENT
namespace bolt::lamp_detail {
    struct SourceBatch {
        struct Cell {
            std::vector<resident::BeamSample> samples;
            std::vector<resident::BeamEntry> beams;
            std::vector<resident::BeamGrid> grids;
            std::vector<Real> measure;
            std::vector<int> outputs;
        };
        std::vector<Cell> cells;
        std::atomic<long> grid_us{0}, grid_max_us{0};
        std::atomic<int> grid_max_side{0};
        // A cell has a single beam key. Distinct in-faces, unequal weights
        // and counts beyond exact FP32 unit addition use stage_shares.
        std::atomic<bool> any_weighted{false};
        bool collect(int c, const std::vector<ExitRecord>& pool, const SubCells& sub, const AssembledScene& scene,
                     const std::vector<Real>& spread, std::vector<Real>& r) {
            if (pool.size() > (1u << 24))
                return false;
            const char* sw = std::getenv("BOLT_KEPT_SWEEP");
            const bool allow_weighted = sw && *sw == '1';
            bool cell_weighted = false;
            for (const auto& x : pool) {
                if (x.in_face != pool.front().in_face || x.p.cell != c)
                    return false;
                if (x.p.weight.x != 1 || x.p.weight.y != 1 || x.p.weight.z != 1) {
                    if (!allow_weighted)
                        return false;
                    cell_weighted = true;
                }
            }
            if (cell_weighted)
                any_weighted.store(true, std::memory_order_relaxed);
            auto& a = cells[c];
            r.assign(scene.cell_entries[c].out_count(), 0);
            if (pool.empty())
                return true;
            std::vector<int> count(scene.cell_entries[c].pieces.size()), grid(count.size(), -1), beam(r.size(), -1);
            std::vector<Real> wsum(cell_weighted ? count.size() : 0, 0), wsq(cell_weighted ? count.size() : 0, 0);
            for (const auto& x : pool) {
                const int pc = sub.piece_of(true, x.out_local);
                ++count[pc];
                if (cell_weighted) {
                    const Real mw = (x.p.weight.x + x.p.weight.y + x.p.weight.z) / Real(3.0);
                    wsum[pc] += mw;
                    wsq[pc] += mw * mw;
                }
            }
            a.samples.reserve(pool.size());
            for (const auto& x : pool) {
                int piece = sub.piece_of(true, x.out_local);
                Real neff =
                    cell_weighted && wsq[piece] > 0 ? (wsum[piece] * wsum[piece] / wsq[piece]) : Real(count[piece]);
                const auto g0 = std::chrono::steady_clock::now();
                const bool fresh = grid[piece] < 0;
                const auto& g = sub.grid(piece, grid_side(neff, 1));
                if (fresh) {
                    const long us = long(
                        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - g0)
                            .count());
                    grid_us += us;
                    long seen = grid_max_us.load();
                    while (us > seen && !grid_max_us.compare_exchange_weak(seen, us)) {
                    }
                    if (us == grid_max_us.load())
                        grid_max_side = g.side;
                }
                if (grid[piece] < 0) {
                    grid[piece] = int(a.grids.size());
                    a.grids.push_back({int(a.measure.size()), int(g.measure.size())});
                    a.measure.insert(a.measure.end(), g.measure.begin(), g.measure.end());
                }
                auto& id = beam[x.out_local];
                if (id < 0) {
                    id = int(a.beams.size());
                    auto& b = a.beams.emplace_back();
                    b.grid = grid[piece];
                    b.receiver = spread[x.out];
                    const auto m = sub.measure(true, x.out_local);
                    std::copy(m.begin(), m.end(), b.measure);
                    a.outputs.push_back(x.out_local);
                }
                a.samples.push_back({id, sub.of(true, x.out_local, x.st, x.local_direction),
                                     a.grids[grid[piece]].offset + g.cell(Vec2{x.st}), x.p.weight});
            }
            return true;
        }
        void finish(std::vector<std::vector<Real>>& leaving) {
            Cell all;
            size_t ns = 0, nb = 0, ng = 0, nm = 0;
            for (const auto& c : cells) {
                ns += c.samples.size();
                nb += c.beams.size();
                ng += c.grids.size();
                nm += c.measure.size();
            }
            if (std::max({ns, nb, ng, nm}) > size_t(INT_MAX))
                throw std::overflow_error("kept source batch");
            all.samples.reserve(ns);
            all.beams.reserve(nb);
            all.grids.reserve(ng);
            all.measure.reserve(nm);
            for (const auto& c : cells) {
                for (auto x : c.samples) {
                    x.beam += int(all.beams.size());
                    x.bin += int(all.measure.size());
                    all.samples.push_back(x);
                }
                for (auto x : c.beams) {
                    x.grid += int(all.grids.size());
                    all.beams.push_back(x);
                }
                for (auto x : c.grids) {
                    x.offset += int(all.measure.size());
                    all.grids.push_back(x);
                }
                all.measure.insert(all.measure.end(), c.measure.begin(), c.measure.end());
            }
            auto values =
                resident::source_shares_gpu(all.samples, all.beams, all.grids, all.measure, any_weighted.load());
            size_t i = 0;
            for (size_t c = 0; c < cells.size(); ++c)
                for (int out : cells[c].outputs)
                    leaving[c][out] = values[i++];
            std::printf("KEPT_BEAMS samples=%zu beams=%zu grids=%zu bins=%zu grid_build_ms=%.3f grid_max_ms=%.3f "
                        "grid_max_side=%d\n",
                        ns, nb, ng, nm, grid_us.load() / 1e3, grid_max_us.load() / 1e3, grid_max_side.load());
        }
    };
}  // namespace bolt::lamp_detail
#endif
