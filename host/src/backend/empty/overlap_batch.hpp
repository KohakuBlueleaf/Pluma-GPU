// Stage one direction square at a time. The CPU owns all ordering, sliver
// decisions and sums. The same fixed-capacity overlap routine can be exercised
// without a CUDA device on the opt-in CPU path.
#pragma once

#include "src/kept/table/device.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <memory>
#include <omp.h>
#include <stdexcept>

namespace bolt::assembly_gpu {
    inline Point point(Vec2 a) {
        return {static_cast<float>(a.x), static_cast<float>(a.y)};
    }

    struct Receivers {
        std::vector<Piece> pieces;
        std::vector<std::size_t> polygons{0};
        std::vector<Point> vertices;
#ifdef BOLT_CUDA_ASSEMBLY
        std::unique_ptr<Device, decltype(&release)> device{nullptr, release};
#endif
        Receivers(const Interface& itf, const ReceiverIndex& index, bool gpu) {
            for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
                const auto& piece = itf.pieces[p];
                const auto begin = polygons.size() - 1;
                for (const auto& poly : piece.polygons) {
                    for (const Vec2 v : poly)
                        vertices.push_back(point(v));
                    polygons.push_back(vertices.size());
                }
                pieces.push_back({point(index.piece_lo(p)), point(index.piece_hi(p)), begin, polygons.size() - 1,
                                  static_cast<float>(area(piece.polygons)), itf.parts[piece.part].shared});
            }
#ifdef BOLT_CUDA_ASSEMBLY
            if (gpu)
                device.reset(upload(pieces, polygons, vertices, omp_get_max_threads()));
#else
            if (gpu)
                throw std::runtime_error("BOLT_GPU_ASSEMBLY requires an FP32 build with BOLT_WITH_CUDA_ASSEMBLY");
#endif
        }
    };

    struct Batch {
        struct Fragment {
            Real share;
            Vec2 moment, centroid;
            std::pair<int, Real> squares[4];
            int count;
            std::size_t end;
        };
        struct Direction {
            Landing landing;
            std::size_t first;
            bool retry = false;
        };
        std::vector<Direction> directions;
        std::vector<Projection> projections;
        std::vector<Fragment> fragments;
        std::vector<Query> queries;
        std::vector<Result> results;
        void clear() {
            directions.clear();
            projections.clear();
            fragments.clear();
            queries.clear();
        }

        // A zero-size projection represents a loss, ordered between two
        // overlap sums even when its share is below the sliver threshold.
        void lost(Real share, Vec2 moment) {
            projections.emplace_back();
            auto& f = fragments.emplace_back();
            f.share = share;
            f.moment = moment;
            f.end = queries.size();
        }

        void append(const Polygon& there, Real there_area, Vec2 lo, Vec2 hi, Vec2 x0, Vec2 xu, Vec2 xv, Vec2 y0,
                    Vec2 yu, Vec2 yv, Real det, Real share, Vec2 moment, Vec2 cs,
                    const std::vector<std::pair<int, Real>>& squares) {
            if (there.size() > capacity || squares.size() > 4) {
                directions.back().retry = true;
                return;
            }
            Projection& f = projections.emplace_back();
            f = {point(lo),
                 point(hi),
                 point(x0),
                 point(xu),
                 point(xv),
                 point(y0),
                 point(yu),
                 point(yv),
                 static_cast<float>(det),
                 static_cast<float>(there_area),
                 static_cast<int>(there.size()),
                 {}};
            for (std::size_t i = 0; i < there.size(); ++i)
                f.vertices[i] = point(there[i]);
            Fragment& fragment = fragments.emplace_back();
            fragment.share = share;
            fragment.moment = moment;
            fragment.centroid = cs;
            fragment.count = static_cast<int>(squares.size());
            std::copy(squares.begin(), squares.end(), fragment.squares);
        }

        void evaluate_all(const Receivers& r) {
            results.resize(queries.size());
#ifdef BOLT_CUDA_ASSEMBLY
            if (r.device) {
                run(r.device.get(), omp_get_thread_num(), projections, queries, results.data());
                return;
            }
#endif
            const Geometry geometry{r.pieces.data(), r.polygons.data(), r.vertices.data()};
            for (std::size_t i = 0; i < queries.size(); ++i) {
                const Query q = queries[i];
                results[i] = evaluate(geometry, projections[q.projection], q.piece);
            }
        }

        // Iterate in the exact fragment, grid, piece and square order used by land.
        // On overflow the caller discards this direction's partial result.
        template <typename Sums> bool finish(const Interface& itf, const Receivers& r, std::size_t i, Sums& shares) {
            if (directions[i].retry)
                return false;
            Landing& out = directions[i].landing;
            const auto end = i + 1 == directions.size() ? fragments.size() : directions[i + 1].first;
            for (std::size_t j = directions[i].first; j < end; ++j) {
                const Fragment& f = fragments[j];
                if (projections[j].size == 0) {
                    out.lost += f.share;
                    out.lost_pos[0] += f.moment.x;
                    out.lost_pos[1] += f.moment.y;
                    continue;
                }
                const Real there_area = projections[j].area;
                Vec2 landed_moment{};
                Real landed = 0;
                for (std::size_t k = j ? fragments[j - 1].end : 0; k < f.end; ++k) {
                    const auto& hit = results[k];
                    if (hit.tested < 0)
                        return false;
                    out.piece_tests += hit.tested;
                    if (hit.area == 0)
                        continue;
                    const int pid = queries[k].piece;
                    const Real own = r.pieces[pid].area;
                    if (hit.area <= numerics().landing_touch_overlap * std::min(own, there_area))
                        continue;
                    landed += hit.area;
                    const Real fraction = f.share * (hit.area / there_area);
                    const Vec2 offset = (1.0 / hit.area) * Vec2{hit.moment.x, hit.moment.y} - f.centroid;
                    landed_moment = landed_moment + fraction * offset;
                    for (int h = 0; h < f.count; ++h) {
                        const auto [square, w] = f.squares[h];
                        shares.add(itf.entry(pid, SIDE_IN, square),
                                   {w * fraction, w * fraction * offset.x, w * fraction * offset.y});
                    }
                }
                out.lost += f.share * (1.0 - landed / there_area);
                out.lost_pos[0] += f.moment.x - landed_moment.x;
                out.lost_pos[1] += f.moment.y - landed_moment.y;
            }
            return true;
        }
    };
}  // namespace bolt::assembly_gpu
