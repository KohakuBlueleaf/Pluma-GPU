#pragma once
#include "batch.hpp"
#include "prepare.hpp"
#include "wave.hpp"

namespace bolt::assembly2 {
    template <class Node, class Measure, class Rect> struct Templates {
        using Shape = Angular<Rect>;
        struct Record {
            Node node;
            Shape geometry;
            Real weight;
            int K, square;
        };
        Wave w;
        bool active = false;
        bool stagingFast = false;
        TemplateArray<Record> records;
        std::vector<std::vector<Candidate>> staging;
        std::vector<Run> ranges;
        std::vector<int> starts, positions;

        void add(Node node, const Measure& own, int K, int square, Run* run = nullptr) {
            Real mass = own.mass(node.lo, node.hi);
            if (!(mass > 0))
                return;
            Shape a{};
            if (stagingFast)
                Shape::template calculate<true>(a, node, own);
            else
                a = Shape::get(node, own);
            Record record{node, a, mass * Real(K * K) / 4, K, square};
            Patch p{};
            std::copy_n(a.local, 5, p.local);
            p.radial = 16 / node.pd;
            p.tangent = 16 / (a.radial ? node.py : node.px);
            if (run) {
                int i = run->first + run->count++;
                records[i] = record;
                w.patches[i] = p;
                return;
            }
            records.push_back(record);
            p.slot = w.slots;
            w.slots += p.radial * p.tangent;
            w.patches.push_back(p);
        }

        template <class Rule>
        void build(Context& ctx, const Interface& itf, const ReceiverIndex& index, const BundleReach& reach, Real c,
                   std::vector<EmptyTable::Counts>& counts) {
            if (!ctx.geometry || !gpu_default_on("BOLT_GPU_ASSEMBLY2_WAVE"))
                return;
            if (itf.regions.size() > 64 || BOLT_RASTER_CONSTRUCTION || query_counts()) {
                std::fprintf(stderr, "ASSEMBLY2_WAVE fallback=scene\n");
                return;
            }
            const auto start = Context::Clock::now();
            for (int r = 0; r < int(itf.regions.size()); ++r) {
                int K = itf.K_of(r);
                if (K % 2) {
                    std::fprintf(stderr, "ASSEMBLY2_WAVE fallback=odd_K\n");
                    return;
                }
                w.zones.push_back(
                    {index.region_lo(r), index.region_hi(r), itf.face_start[r], itf.face_start[r] + itf.face_count(r)});
                for (int f = 0; f < itf.face_count(r); ++f) {
                    auto plane = itf.regions[r].plane(f);
                    w.walls.push_back({plane.normal, plane.point});
                }
            }
            w.units = ctx.geometry->units;
            for (std::size_t i = 0; i < w.units.size(); ++i)
                if (!w.units[i])
                    w.units[i] = -std::sqrt(itf.pieces[i].area);
            const auto& num = numerics();
            w.policy = {ctx.geometry->view(), w.zones.data(),         w.walls.data(),  w.units.data(), c,
                        num.strata_count_tie, num.strata_plane_reach, num.entry_settle};
            starts.resize(itf.pieces.size() + 1);
            std::map<int, int> bases;
            for (int p = 0; p < int(itf.pieces.size()); ++p) {
                starts[p + 1] = starts[p];
                const auto& piece = itf.pieces[p];
                if (itf.parts[piece.part].shared)
                    continue;
                int K = itf.K_of(piece.cell);
                starts[p + 1] += K * K;
                if (bases.count(K))
                    continue;
                bases[K] = int(records.size());
                for (int k = 0; k < K * K; ++k) {
                    Node a{Real(k % K) / K, Real(k % K + 1) / K, Real(k / K) / K, Real(k / K + 1) / K, 0, 1};
                    add(a, Measure(a.x0, a.x1, a.y0, a.y1), K, k);
                }
            }
            if (!starts.back())
                return;
            stagingFast = gpu_default_on("BOLT_GPU_ASSEMBLY2_STAGING");
            if (stagingFast) {
                // Estimate one K=4 angular grid per active root. Growth
                // remains unrestricted up to the existing template limit.
                auto estimate = std::min<size_t>(size_t(starts.back()) * 16, 10000000);
                bool parallel = gpu_default_on("BOLT_GPU_ASSEMBLY2_SETUP");
                records.reserve(estimate, parallel);
                w.patches.reserve(estimate, parallel);
            }
            w.frontier.resize(starts.back());
            w.roots.resize(starts.back());
            w.stats.resize(starts.back());
            const auto& mapping = bases;
            bool resident = gpu_default_on("BOLT_GPU_ASSEMBLY2_ROWS");
            std::atomic<bool> invalid{false};
            if (resident) {
                staging.resize(itf.pieces.size());
                ranges.resize(starts.back());
            }
#pragma omp parallel for schedule(dynamic)
            for (int p = 0; p < int(itf.pieces.size()); ++p) {
                if (starts[p + 1] == starts[p])
                    continue;
                Rule rule(itf, index, p, c, &counts[p]);
                auto of = reach.of(p);
                auto& piece = itf.pieces[p];
                auto frame = itf.regions[piece.cell].frame(piece.face);
                std::vector<FaceRef> list;
                int base = mapping.at(itf.K_of(piece.cell));
                for (int i = starts[p]; i < starts[p + 1]; ++i) {
                    int k = i - starts[p];
                    of.square(k, &list);
                    unsigned long long mask = 0;
                    for (auto f : list)
                        mask |= 1ull << f.cell;
                    if (resident) {
                        auto& dst = staging[p];
                        auto pos = of.candidates().begin();
                        ranges[i] = {int(dst.size()), int(list.size())};
                        for (auto f : list) {
                            while (pos != of.candidates().end() &&
                                   (pos->face.cell != f.cell || pos->face.face != f.face))
                                ++pos;
                            if (pos == of.candidates().end()) {
                                invalid = true;
                                break;
                            }
                            dst.push_back({pos->H.lo, pos->H.hi, pos->n, itf.face_index(f.cell, f.face)});
                        }
                    }
                    w.roots[i] = {rule.origin(), frame, mask, p};
                    w.frontier[i] = {i, base + k};
                }
            }
            if (invalid)
                throw std::logic_error("invalid wave square reach");
            w.extend = [&](const int* demands) { w.expand(demands); };
            // Keep both first-touch loops in the OpenMP host translation unit.
            w.reserve = [&](int n) {
                w.patches.resize(n);
                records.resize(n);
            };
            w.children = [&](int i, int tr, int tt, Run& run) {
                const Record r = records[i];
                auto a = r.node;
                slices(a, Measure(a.x0, a.x1, a.y0, a.y1), tr, tt, r.geometry.radial, r.geometry.lo, r.geometry.hi,
                       [&](Node child, const Measure& own) { add(child, own, r.K, r.square, &run); });
            };
            if (bases.size() == 1 && bases.begin()->first == 4 && flag("BOLT_GPU_ASSEMBLY2_TREE")) {
                w.angles = [&](const std::vector<Tile>& tiles) {
                    records.resize(tiles.size());
                    w.patches.resize(tiles.size());
#pragma omp parallel for schedule(static)
                    for (int i = 0; i < int(tiles.size()); ++i) {
                        const auto& t = tiles[i];
                        Node nd{t.x0, t.x1, t.y0, t.y1, t.lo, t.hi, t.px, t.py, t.pd, i >= 16};
                        Measure own(t.x0, t.x1, t.y0, t.y1);
                        Run run{i, 0};
                        w.patches[i] = {};
                        add(nd, own, 4, t.square, &run);
                    }
                };
            }
            auto staged = Context::Clock::now();
#ifdef BOLT_CUDA_ASSEMBLY
            if (ctx.device)
                decide(ctx.device.get(), w);
            else
#endif
                w.emulate();
            auto finish = Context::Clock::now();
            positions.resize(w.roots.size() + 1);
            int next = 0;
            if (w.codes) {
                std::copy_n(w.codes.get() + w.terminals, positions.size(), positions.data());
                next = int(positions.size());
            }
            for (int i = 0; !w.codes && i < int(w.frontier.size()); ++i) {
                const auto& x = w.frontier[i];
                if (x.patch >= 0 || x.square < next - 1)
                    throw std::runtime_error("invalid terminal wave order");
                while (next <= x.square)
                    positions[next++] = i;
            }
            while (next < int(positions.size()))
                positions[next++] = int(w.frontier.size());
            if (flag("BOLT_GPU_ASSEMBLY2_PROFILE") || gpu_default_on("BOLT_GPU_ASSEMBLY2_SETUP"))
                std::fprintf(stderr, "ASSEMBLY2_TEMPLATES resize_touch_ms=%.3f fill_ms=%.3f\n", w.resizeMs, w.fillMs);
            active = true;
            std::fprintf(
                stderr,
                "ASSEMBLY2_WAVE roots=%zu templates=%zu leaves=%zu stage_ms=%.3f decision_ms=%.3f index_ms=%.3f\n",
                w.roots.size(), records.size(), w.leafCount(),
                std::chrono::duration<double, std::milli>(staged - start).count(),
                std::chrono::duration<double, std::milli>(finish - staged).count(), Context::elapsed(finish) * 1e-6);
        }

        template <class Leaf, class Rows, class Rule>
        void leaves(int p, Frame frame, int K, std::vector<std::vector<Leaf>>& squares, EmptyTable::Counts& n,
                    const Rows& rows, Rule& rule, const BundleReach::OfPiece& of) const {
            squares.resize(K * K);
            for (int k = 0; k < K * K; ++k) {
                int i = starts[p] + k;
                if (!w.invalid.empty() && w.invalid[i]) {
                    std::vector<FaceRef> list;
                    of.square(k, &list);
                    rule.nodes(k % K, k / K, list, &squares[k]);
                    for (auto& leaf : squares[k])
                        leaf.direction = face_square_direction(frame, leaf.point, true);
                    continue;
                }
                auto& s = w.stats[i];
                n.visits += s.visits;
                n.decision_lines += s.lines;
                n.decision_finds += s.finds;
                bool skip = rows.done(p, k);
                if (!skip)
                    squares[k].reserve(positions[i + 1] - positions[i]);
                for (int j = positions[i]; j < positions[i + 1]; ++j) {
                    int code = w.code(j);
                    const auto& r = records[code / 2];
                    if (code & 1) {
                        ++n.at_cap;
                        n.cap_weight += r.weight;
                    }
                    if (skip)
                        continue;
                    const auto& a = r.geometry;
                    squares[k].push_back({r.weight, a.point, a, r.node.divided, a.direction(frame, 0)});
                }
            }
            n.decision_centroids = n.decision_lines != 0;
        }
    };
}  // namespace bolt::assembly2
