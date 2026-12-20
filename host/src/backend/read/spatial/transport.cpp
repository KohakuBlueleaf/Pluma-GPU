#include "../read2.hpp"
#include "flight_batch.hpp"
#include <unordered_map>
#include "transport.hpp"
#include "fit.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/sum.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include <map>

namespace bolt {
    namespace {
        Real largest(Colour a) {
            return std::max({a.x, a.y, a.z});
        }
    }  // namespace

    void SpatialSample::decide(const SpatialSample& other) {
        pilot = key() == other.key() && !other.branched && 8 * largest(other.direct) <= largest(field) ? Pilot::FIELD
                                                                                                       : Pilot::MIXED;
    }

    namespace {
        // A fixed step in world units, independent of the visible extent and sample density.
        Real spacing(const UnifiedCell& cell) {
            Real step = 0;
            for (const auto& f : cell.geometry.faces) {
                if (f.polygon.empty()) {
                    continue;
                }
                Vec2 lo = f.polygon.front(), hi = lo;
                for (Vec2 p : f.polygon) {
                    lo.x = std::min(lo.x, p.x);
                    lo.y = std::min(lo.y, p.y);
                    hi.x = std::max(hi.x, p.x);
                    hi.y = std::max(hi.y, p.y);
                }
                step = std::max({step, (hi.x - lo.x) * length(f.eu) / std::max(1, f.grid.nu),
                                 (hi.y - lo.y) * length(f.ev) / std::max(1, f.grid.nv)});
            }
            return step;
        }

        // The common factor (image plane step squared) cancels on a single pinhole lattice.
        Real area(const SpatialSample& s, Vec3 eye, Vec3 forward) {
            Real squared = 0, f = 0, n = 0;
            for (int i = 0; i < 3; ++i) {
                const Real x = Real(s.position[i]) - eye[i];
                squared += x * x;
                f += x * forward[i];
                n += x * s.normal[i];
            }
            n = std::abs(n);
            if (!(n > numerics().spatial_min_cosine * std::sqrt(squared)) || !(f > 0)) {
                return 0;
            }
            return f * f * f / n;
        }

        bool compatible(Colour a, Colour b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        bool nonnegative(Colour a) {
            return a.x >= 0 && a.y >= 0 && a.z >= 0 && std::isfinite(largest(a));
        }

        // Keep the discrete-path excess at the query. Never use F minus a direct sample.
        Colour broad(const SpatialSample& s) {
            const Real peak = largest(s.continuation), scale = largest(s.field);
            return s.branched && peak > scale ? (scale / peak) * s.continuation : s.continuation;
        }

        bool compose_group(std::span<SpatialSample*> group, const UnifiedCell& cell, const CarryCamera& camera,
                           bool hybrid, ReadStats& stats) {
            const Real step = spacing(cell);
            if (!(step > 0)) {
                return false;
            }
            const Vec3 forward = normalize(camera.forward);
            std::vector<FitSample> fit(group.size());
            CompensatedSum pilots, dissent;
            for (std::size_t i = 0; i < group.size(); ++i) {
                const auto& s = *group[i];
                if (!compatible(s.reflectance, group.front()->reflectance) || !nonnegative(s.field) ||
                    (hybrid && (!nonnegative(s.continuation) || !nonnegative(s.direct)))) {
                    return false;
                }
                const Real m = area(s, camera.position, forward);
                if (!(m > 0) || !std::isfinite(m)) {
                    return false;
                }
                fit[i].mass = m;
                if (s.pilot != SpatialSample::Pilot::NONE) {
                    pilots += m;
                }
                if (s.pilot == SpatialSample::Pilot::MIXED) {
                    dissent += m;
                }
            }
            const bool field = !hybrid || (pilots.value() > 0 && 8 * dissent.value() <= pilots.value());
            const Real h = field ? step : step * Real(3) / 5;
            for (std::size_t i = 0; i < group.size(); ++i) {
                const auto& s = *group[i];
                const Vec3 offset = s.position - cell.placement.origin;
                fit[i].position = {offset.x / h, offset.y / h, offset.z / h};
                fit[i].value = field ? s.field : broad(s);
            }
            FitWork work;
            const bool done = fit_spatial(fit, work);
            stats.spatial_nodes += work.nodes;
            stats.spatial_links += work.links;
            stats.spatial_rotations += work.rotations;
            stats.spatial_operations += work.operations;
            if (!done) {
                return false;
            }
            (field ? stats.spatial_field : stats.spatial_mixed) += static_cast<OpCount>(group.size());
            for (std::size_t i = 0; i < group.size(); ++i) {
                auto& s = *group[i];
                s.result = fit[i].value;
                if (field) {
                    s.tally.carried = {};
                } else {
                    s.result = s.result + (s.direct + (s.continuation - broad(s)));
                }
            }
            return true;
        }
    }  // namespace

    void BroadNode::add(Real a, const Colour& continuation, const Colour& field) {
        mass_ += a;
        mass2_ += a * a;
        for (int i = 0; i < 3; ++i) {
            field_[i] += a * field[i];
            const Real d = a * (continuation[i] - field[i]);
            difference_[i] += d;
            square_[i] += d * d;
        }
    }

    Real BroadNode::response(int i) const {
        // A single independent sample cannot estimate a shared bias. Use the residual second moment to shrink noisy
        // observations to zero.
        Real power = 0, noise = 0;
        for (int c = 0; c < 3; ++c) {
            const Real d = difference_[c].value();
            power += d * d;
            noise += square_[c].value();
        }
        const Real mass = mass_.value();
        const Real trust = power > noise && mass * mass > mass2_.value() ? (power - noise) / power : 0;
        const Real field = field_[i].value();
        return field > 0 ? trust * difference_[i].value() / field : 0;
    }

    BroadLayout::BroadLayout(const Carrier& carrier) : pitch(carrier.count()), barriers(carrier.count()) {
        for (int i = 0; i < carrier.count(); ++i) {
            const auto& cell = carrier.cell(i);
            pitch[i] = spacing(cell);
            if (cell.abilities.receiver_barriers && pitch[i] > 0) {
                for (auto& [id, metric] : cell.abilities.receiver_barriers(pitch[i])) {
                    barriers[i].emplace(id, std::move(metric));
                }
            }
        }
    }

#include "flight_batch.inc"

    // Estimate the low-frequency defect on connected receiver charts. For each
    // nodal test function, replace only the broad integral, distributing the
    // correction in proportion to the existing nonnegative angular response.
    void compose_broad(const BroadLayout& layout, const CarryCamera& camera, std::span<SpatialSample> samples,
                       ReadStats& stats) {
        if (read2::enabled() && !samples.empty() && samples.size() <= (1u << 21)) {
            read2::correct(layout, camera, samples, stats);
            return;
        }
        using Key = std::array<int, 5>;
        std::map<Key, BroadNode> nodes;
        const auto front = normalize(camera.forward);
        const auto& pitch = layout.pitch;
        const auto& barriers = layout.barriers;
        const auto visit = [&](const SpatialSample& s, auto f) {
            const auto& maps = barriers[s.cell];
            const auto found = maps.find(s.chart);
            const Vec3 x = found == maps.end() ? (Real(1) / pitch[s.cell]) * s.local
                                               : found->second.lattice(s.local, pitch[s.cell]);
            int j[3];
            Real fraction[3];
            for (int d = 0; d < 3; ++d) {
                if (!(std::abs(x[d]) < std::numeric_limits<int>::max() / 2))
                    return;
                j[d] = int(std::floor(x[d]));
                fraction[d] = x[d] - j[d];
            }
            for (int k = 0; k < 8; ++k) {
                Key key{s.cell, s.chart, j[0], j[1], j[2]};
                Real w = 1;
                for (int d = 0; d < 3; ++d) {
                    if (k & (1 << d)) {
                        ++key[2 + d];
                        w *= fraction[d];
                    } else
                        w *= 1 - fraction[d];
                }
                if (w > 0)
                    f(nodes[key], w);
            }
        };
        for (auto& s : samples) {
            if (s.cell < 0)
                continue;
            const Real m = area(s, camera.position, front);
            if (!(m > 0 && pitch[s.cell] > 0) || !nonnegative(s.continuation)) {
                s.cell = -1;
                continue;
            }
            visit(s, [&](BroadNode& n, Real w) {
                n.add(m * w, s.continuation, s.field);
                ++stats.spatial_links;
                stats.spatial_operations += 28;
            });
        }
        stats.spatial_nodes += nodes.size();
        for (auto& s : samples)
            if (s.cell >= 0) {
                Real correction[3]{};
                visit(s, [&](const BroadNode& n, Real w) {
                    for (int i = 0; i < 3; ++i)
                        correction[i] += w * n.response(i);
                    stats.spatial_operations += 9;
                });
                const Colour delta{correction[0] * s.field.x, correction[1] * s.field.y, correction[2] * s.field.z};
                const Colour result = s.result + delta;
                if (nonnegative(result))
                    s.result = result;
            }
    }

    // No pilot or surface-wide switch. A direct-contrast budget controls how much
    // continuation noise is shared. The squared discrepancy is NOT incident light.
    void compose_mixed(const Reader& reader, const Carrier& carrier, const CarryCamera& camera,
                       std::span<SpatialSample> samples, ReadStats& stats) {
        stats.spatial_queries += samples.size();
        std::map<std::tuple<int, int, int, int>, std::vector<SpatialSample*>> groups;
        for (auto& s : samples)
            if (s.cell >= 0)
                groups[{s.cell, s.surface, s.side, std::max(-1, s.chart)}].push_back(&s);
        const auto front = normalize(camera.forward);
        for (auto& [key, g] : groups) {
            const auto& head = *g.front();
            const Real pitch = head.chart < 0 ? 0 : reader.surface_pitch(head.cell, head.chart);
            const Real h = (pitch > 0 ? pitch : spacing(carrier.cell(head.cell))) / std::sqrt(Real(3));
            std::vector<FitSample> fit;
            CompensatedSum power, discrepancy;
            for (auto* s : g) {
                const auto m = area(*s, camera.position, front);
                if (!(m > 0 && h > 0) || !nonnegative(s->direct) || !nonnegative(s->field) ||
                    !nonnegative(s->continuation) || !compatible(head.reflectance, s->reflectance))
                    break;
                for (int i = 0; i < 3; ++i) {
                    const Real d = s->direct[i], r = s->field[i] - d;
                    power += m * d * d;
                    discrepancy += m * r * r;
                }
                fit.push_back({(1 / h) * s->local, m, broad(*s)});
            }
            // An unavailable chart cannot anchor a mix. Keep the pointwise direct term.
            const Real alpha = pitch <= 0                             ? 1
                               : power.value() <= 0                   ? 0
                               : discrepancy.value() <= power.value() ? 1
                                                                      : power.value() / discrepancy.value();
            FitWork work;
            const bool ok = fit.size() == g.size() && (alpha == 0 || fit_spatial(fit, work));
            stats.spatial_nodes += work.nodes;
            stats.spatial_links += work.links;
            stats.spatial_rotations += work.rotations;
            stats.spatial_operations += work.operations;
            if (!ok) {
                for (auto* s : g)
                    s->retry = true;
                stats.spatial_rejected += g.size();
                continue;
            }
            (alpha > 0 ? stats.spatial_mixed : stats.spatial_field) += g.size();
            for (size_t i = 0; i < g.size(); i++) {
                auto& s = *g[i];
                const Colour mixed = s.direct + fit[i].value + (s.continuation - broad(s));
                s.result = (1 - alpha) * s.field + alpha * mixed;
                s.tally.carried = alpha * s.tally.carried;
            }
        }
    }

    void compose_spatial(const Carrier& carrier, const CarryCamera& camera, bool hybrid,
                         std::span<SpatialSample> samples, ReadStats& stats) {
        stats.spatial_queries += static_cast<OpCount>(samples.size());
        std::vector<SpatialSample*> ordered;
        for (auto& s : samples) {
            if (s.cell >= 0) {
                ordered.push_back(&s);
            }
        }
        // Stable order also fixes the order of reductions, independent of the worker schedule.
        std::stable_sort(ordered.begin(), ordered.end(), [](auto* a, auto* b) { return a->key() < b->key(); });
        std::span<SpatialSample*> remaining(ordered);
        while (!remaining.empty()) {
            const auto* first = remaining.front();
            std::size_t n = 1;
            while (n < remaining.size() && remaining[n]->key() == first->key()) {
                ++n;
            }
            if (!compose_group(remaining.first(n), carrier.cell(first->cell), camera, hybrid, stats)) {
                stats.spatial_rejected += static_cast<OpCount>(n);
                if (hybrid) {
                    for (auto* sample : remaining.first(n)) {
                        sample->retry = true;
                    }
                }
            }
            remaining = remaining.subspan(n);
        }
    }
}  // namespace bolt
