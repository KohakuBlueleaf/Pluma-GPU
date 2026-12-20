#pragma once
#include "settings.hpp"
#include "sums.hpp"
#include <chrono>
#include "device.hpp"
#include "../empty/overlap_batch.hpp"
#include <atomic>
#include <cstdio>
#include <exception>
#include <mutex>

namespace bolt::assembly2 {
    // Face order is Interface::face_index. Grid offsets and polygon offsets
    // have sentinels so a device query never follows a host vector.
    struct Geometry {
        assembly_gpu::Receivers receivers;
        std::vector<Face> faces;
        std::vector<Real> units;
        // For a single axis-aligned rectangle the closed test is exactly
        // its range test. A unique closed piece always wins find_entry.
        // The adaptive rule needs its area, never its angular entry.
        int entry(const Interface& itf, int r, int f, Vec3 pos, Vec3 d) const {
            const auto& face = faces[itf.face_index(r, f)];
            const auto st = face.coords(pos);
            if (!(st.x >= 0 && st.x <= 1 && st.y >= 0 && st.y <= 1) || dot(d, face.n) == 0)
                return -1;
            int i = face.grid + interval_of(st.x, face.nu) + face.nu * interval_of(st.y, face.nv);
            if (offsets[i + 1] == offsets[i] + 1) {
                int p = ids[offsets[i]];
                const auto& b = receivers.pieces[p];
                if (units[p] > 0 && b.lo.x <= st.x && st.x <= b.hi.x && b.lo.y <= st.y && st.y <= b.hi.y)
                    return itf.piece_entry_start[p];
            }
            return find_entry(itf, r, f, st, d);
        }
        std::vector<Vec3> corners;
        std::vector<int> offsets{0}, ids;
        Scene view() const {
            const auto& r = receivers;
            const auto& n = numerics();
            return {{r.pieces.data(), r.polygons.data(), r.vertices.data()},
                    faces.data(),
                    corners.data(),
                    offsets.data(),
                    ids.data(),
                    n.polygon_vertex_merge,
                    n.landing_fragment_sliver,
                    n.landing_touch_overlap};
        }
        Geometry(const Interface& itf, const ReceiverIndex& index) : receivers(itf, index, false) {
            for (const auto& piece : itf.pieces) {
                bool rect = piece.polygons.size() == 1 && piece.polygons.front().size() == 4;
                if (rect) {
                    const auto& v = piece.polygons.front();
                    for (int j = 0; j < 4; ++j) {
                        auto e = v[(j + 1) % 4] - v[j];
                        rect = rect && ((e.x == 0) != (e.y == 0)) && cross(e, v[(j + 2) % 4] - v[j]) > 0;
                    }
                }
                units.push_back(rect ? std::sqrt(piece.area) : 0);
            }
            for (int c = 0; c < int(itf.regions.size()); ++c)
                for (int f = 0; f < itf.face_count(c); ++f) {
                    int fi = itf.face_index(c, f);
                    const auto& r = itf.regions[c];
                    auto g = r.face(f);
                    int first = int(corners.size());
                    if (r.is_box()) {
                        for (Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}})
                            corners.push_back(g.point(st));
                    } else
                        for (Vec3 x : r.polygon(f))
                            corners.push_back(x);
                    faces.push_back({g.origin, g.eu, g.ev, g.normal, first, int(corners.size()) - first,
                                     int(offsets.size()) - 1, itf.face_nu[fi], itf.face_nv[fi]});
                    for (const auto& cell : itf.grid[fi]) {
                        ids.insert(ids.end(), cell.begin(), cell.end());
                        offsets.push_back(int(ids.size()));
                    }
                }
        }
    };
    struct Context {
        std::unique_ptr<Geometry> geometry;
        bool residual = false;
        std::atomic<long> batches{}, queries{}, retries{};
        std::atomic<long long> causes[RETRY_TYPES]{}, cost[RETRY_TYPES]{};
        std::atomic<long long> prep_ns{}, execute_ns{}, retry_ns{};
        using Clock = std::chrono::steady_clock;
        static long long elapsed(Clock::time_point start) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        }
        std::exception_ptr failure;
        std::mutex mutex;
#ifdef BOLT_CUDA_ASSEMBLY
        std::unique_ptr<Device, decltype(&release)> device{nullptr, release};
#endif
        Context(const Interface& itf, const ReceiverIndex& index, bool cover, bool fast) {
            if (!fast)
                return;
            if (sizeof(Real) != sizeof(float))
                throw std::runtime_error("Assembly2 requires FP32");
            if (cover)
                return;
            auto stamp = Clock::now();
            geometry = std::make_unique<Geometry>(itf, index);
            if (flag("BOLT_GPU_ASSEMBLY2_PROFILE"))
                std::fprintf(stderr, "ASSEMBLY2_GEOMETRY host_ms=%.3f\n", elapsed(stamp) * 1e-6);
            if (host())
                return;
#ifdef BOLT_CUDA_ASSEMBLY
            auto& g = *geometry;
            auto& r = g.receivers;
            device.reset(upload(g.view(),
                                {r.pieces.size(), r.polygons.size(), r.vertices.size(), g.faces.size(),
                                 g.corners.size(), g.offsets.size(), g.ids.size()},
                                omp_get_max_threads()));
#else
            throw std::runtime_error("BOLT_GPU_ASSEMBLY2=1 requires BOLT_WITH_CUDA_ASSEMBLY=ON");
#endif
        }
        void report() const {
            if (failure)
                std::rethrow_exception(failure);
            if (geometry) {
                constexpr const char* name[] = {"unspecified", "source", "shadow",  "receivers", "fragments",
                                                "cut",         "groups", "overlap", "hits"};
                std::fprintf(stderr, "ASSEMBLY2_RETRY");
                for (int i = 0; i < RETRY_TYPES; ++i)
                    std::fprintf(stderr, " %s=%lld %s_thread_ms=%.3f", name[i], causes[i].load(), name[i],
                                 cost[i].load() / 1e6);
                std::fprintf(stderr, "\n");
            }
            if (enabled())
                std::fprintf(stderr,
                             "ASSEMBLY2 backend=%s batches=%ld directions=%ld retries=%ld prepare_thread_ms=%.3f "
                             "evaluate_thread_ms=%.3f retry_thread_ms=%.3f\n",
                             geometry ? (host() ? "host" : "cuda") : "cover_cpu", batches.load(), queries.load(),
                             retries.load(), prep_ns.load() / 1e6, execute_ns.load() / 1e6, retry_ns.load() / 1e6);
        }
    };

    template <class Leaf> struct Batch {
        std::vector<std::vector<Leaf>> squares;
        std::vector<Query> queries;
        std::vector<Candidate> faces;
        Sender src{};
        std::vector<Result> results;
        std::vector<Hit> output;
        std::vector<Group> groups;
        std::size_t next = 0;
        // All squares of this piece share geometry. The original adaptive
        // subdivision and projection cache still see squares in increasing k.
        template <class Rule, class Centroid>
        void prepare(Context& ctx, const Interface& itf, int p, const BundleReach::OfPiece& reach, Rule& rule,
                     Vec2 median, Centroid centroid) {
            if (!ctx.geometry)
                return;
            const auto start = Context::Clock::now();
            const auto& piece = itf.pieces[p];
            int K = itf.K_of(piece.cell);
            bool ready_leaves = !squares.empty();
            squares.resize(K * K);
            std::vector<FaceRef> list;
            Frame frame = itf.regions[piece.cell].frame(piece.face);
            for (int k = 0; k < K * K; k++) {
                if (ready_leaves && squares[k].empty())
                    continue;
                reach.square(k, &list);
                if (!ready_leaves)
                    rule.nodes(k % K, k / K, list, &squares[k]);
                // One ordered range per square. Every leaf shares these
                // receiver bounds instead of repeating the candidate search.
                const int begin = int(faces.size());
                auto pos = reach.candidates().begin();
                for (auto f : list) {
                    while (pos != reach.candidates().end() && (pos->face.cell != f.cell || pos->face.face != f.face))
                        ++pos;
                    if (pos == reach.candidates().end())
                        throw std::logic_error("invalid assembly square reach");
                    faces.push_back({pos->H.lo, pos->H.hi, pos->n, itf.face_index(f.cell, f.face)});
                }
                for (const auto& leaf : squares[k]) {
                    const Vec3 d =
                        BOLT_RASTER_CONSTRUCTION ? face_square_direction(frame, leaf.point, true) : leaf.direction;
                    queries.push_back({d, begin, int(faces.size())});
                }
            }
            if (queries.empty())
                return;
            Vec2 centre{};
            Real weight = 0;
            for (const auto& poly : piece.polygons) {
                Vec2 c;
                auto a = centroid(poly, &c);
                centre = centre + a * c;
                weight += a;
            }
            if (weight > 0)
                centre = (1.f / weight) * centre;
            src = {p, itf.face_index(piece.cell, piece.face), centre, median, frame, numerics().channel_pad};
            results.resize(queries.size());
            ctx.prep_ns += Context::elapsed(start);
            const auto ready = Context::Clock::now();
#ifdef BOLT_CUDA_ASSEMBLY
            if (ctx.device && !ctx.residual) {
                try {
                    execute(ctx.device.get(), omp_get_thread_num(), src, queries, faces, results, output, groups);
                } catch (...) {
                    // Propagate on the caller after the OpenMP barrier.
                    std::lock_guard lock(ctx.mutex);
                    if (!ctx.failure)
                        ctx.failure = std::current_exception();
                    for (auto& r : results) {
                        r.reason = OK;
                        r.count = -1;
                    }
                }
            } else
#endif
            {
                auto scene = ctx.geometry->view();
                Hit tmp[hits];
                Group g[classes];
                HitList list{tmp, tmp + HitList::common, 1, nullptr, 0, {}};
                for (std::size_t i = 0; i < queries.size(); i++) {
                    auto& r = results[i];
                    if (!evaluate(scene, src, queries[i], faces.data(), r, list, g))
                        r.count = -1;
                    else {
                        r.groupStart = int(groups.size());
                        groups.insert(groups.end(), g, g + r.groups);
                        r.start = int(output.size());
                        output.insert(output.end(), tmp, tmp + r.count);
                    }
                }
            }
            ctx.execute_ns += Context::elapsed(ready);
            ctx.queries += long(queries.size());
            ++ctx.batches;
        }
        Landing storage;
        const Landing& consume(Context& ctx, const Interface& itf, const ReceiverIndex& index, int p, Vec2 median) {
            auto& r = results[next];
            auto q = queries[next++];
            if (r.count < 0) {
                const auto retry = Context::Clock::now();
                ++ctx.retries;
                std::vector<FaceRef> list;
                const Cone cone(src.frame, q.d, src.pad);
                for (int i = q.begin; i < q.end; i++) {
                    if (!cone.keeps(faces[i]))
                        continue;
                    int fi = faces[i].face;
                    int c = int(std::upper_bound(itf.face_start.begin(), itf.face_start.end(), fi) -
                                itf.face_start.begin()) -
                            1;
                    list.push_back({c, fi - itf.face_start[c]});
                }
                storage = land(itf, index, list, p, q.d, &median, false);
                auto elapsed = Context::elapsed(retry);
                ctx.retry_ns += elapsed;
                ++ctx.causes[r.reason];
                ctx.cost[r.reason] += elapsed;
                return storage;
            }
            auto& l = storage;
            l.entries.clear();
            l.shares.clear();
            l.pos.clear();
            l.faces_tested = r.tested;
            l.receivers = r.receivers;
            l.receivers_idle = r.idle;
            l.splits = r.splits;
            l.splits_idle = r.empty;
            l.piece_tests = r.tests;
            l.sink = r.sink;
            l.lost = r.lost;
            l.sink_pos = {r.sink_pos.x, r.sink_pos.y};
            l.lost_pos = {r.lost_pos.x, r.lost_pos.y};
            l.landed_mass = r.mass;
            l.depth_mass = r.depth;
            l.classes.resize(r.groups);
            for (int j = 0; j < r.groups; j++) {
                l.classes[j].face = groups[r.groupStart + j].face;
                std::copy_n(groups[r.groupStart + j].quarter, 4, l.classes[j].share.begin());
            }

            int last = -1, n = 0;
            std::pair<int, Real> held[4];
            for (int j = 0; j < r.count; j++) {
                const auto& hit = output[r.start + j];
                const auto& piece = itf.pieces[hit.piece];
                int fi = itf.face_index(piece.cell, piece.face);
                if (last != fi) {
                    n = squares_holding_into(itf.regions[piece.cell].frame(piece.face), q.d, itf.K_of(piece.cell),
                                             held);
                    last = fi;
                }
                for (int h = 0; h < n; h++) {
                    Real w = held[h].second * hit.mass;
                    add(l, itf.entry(hit.piece, SIDE_IN, held[h].first), w, w * hit.offset);
                }
            }
            return l;
        }
    };
}  // namespace bolt::assembly2
