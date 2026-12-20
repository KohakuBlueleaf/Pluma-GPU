#include "area_sample.hpp"
#ifdef BOLT_CUDA_READ
#include "wave.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#endif
#include "read2.hpp"
#include <exception>
#include "bolt/backend/read/lights.hpp"
#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/triangle_coordinates.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace bolt {

    // The receiver's opaque triangles about one event, as the local shadows of its beams need them (7.2): made
    // once for the event and read by all its beams. A plain value owned by the call that asks (the direct term).
    struct EventShadows {
        // A triangle relative to the event's point, the unnormalised normals of its three edges and whether the
        // point lies on the side its winding faces.
        struct Triangle {
            Vec3 a, b, c, ab, bc, ca;
            bool positive;
        };
        bool made = false;
        std::vector<Triangle> triangles;
        // Whether no triangle that makes a cone rises above the plane of the point (7.2), and whether that is
        // known yet: made once for the event, by the first of its beams that needs it.
        bool support_tested = false, support_clear = false;
    };

    namespace {
        // Overflow means the list is incomplete, not that a fully covering opaque
        // plane ceased to block the segment. Only make a one-sided shadow proof.
        bool opaque_crossing(const PencilMap& map, const LookupResult& hit, Vec3 x, Vec3 target, Vec3 centre,
                             Real radius) {
            if (!hit.covered || map.cells.empty() || map.pencil.views[hit.view].kind != PencilKind::PARALLEL) {
                return false;
            }
            const auto& cell = map.cells[hit.view].at(hit.i, hit.j);
            if (!cell.overflow) {
                return false;
            }
            // Nearest-index lookup can clamp at a shifted border. Check both projected
            // endpoints belong to the cell for which coverage was certified.
            const auto& view = map.pencil.views[hit.view];
            const auto inside = [&](Vec3 pos) {
                const Vec3 rel = pos - view.origin;
                const Real a = dot(rel, view.ax) / dot(view.ax, view.ax);
                const Real b = dot(rel, view.ay) / dot(view.ay, view.ay);
                return std::abs(a - view.coord_a(static_cast<Real>(hit.i))) < view.half_a() &&
                       std::abs(b - view.coord_b(static_cast<Real>(hit.j))) < view.half_b();
            };
            if (!(radius > 0) || !inside(x) || !inside(target))
                return false;
            // Bound the rounding of the coplanar merge by the enclosing scene sphere.
            const Real bound = radius + std::max(length(centre), length(centre - view.origin));
            const Real scale = length(x) + length(target) + std::max(length(x), length(target)) + bound;
            for (int i = 0; i < cell.count; ++i) {
                const auto& plane = cell.plane[i];
                if (!plane.covered || plane.varies || plane.cover != 1) {
                    continue;
                }
                const Real margin = numerics().pencil_distance_round * (scale + std::abs(plane.offset));
                const Real a = dot(plane.normal, x) - plane.offset;
                const Real b = dot(plane.normal, target) - plane.offset;
                if ((a > margin && b < -margin) || (a < -margin && b > margin)) {
                    return true;
                }
            }
            return false;
        }

        constexpr std::size_t RUN = 16;
        using SupportBox = std::array<Vec3, 2>;

        std::vector<SupportBox> support_boxes(const std::vector<std::array<Vec3, 3>>& triangles) {
            std::vector<SupportBox> boxes;
            if (triangles.size() < RUN) {
                return boxes;
            }
            boxes.reserve((triangles.size() + RUN - 1) / RUN);
            for (std::size_t start = 0; start < triangles.size(); start += RUN) {
                Vec3 lo = triangles[start][0], hi = lo;
                bool valid = true;
                for (std::size_t i = start; i < std::min(start + RUN, triangles.size()); ++i) {
                    for (Vec3 p : triangles[i]) {
                        valid = valid && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                }
                if (!valid) {
                    const Real inf = std::numeric_limits<Real>::infinity();
                    lo = {-inf, -inf, -inf};
                    hi = {inf, inf, inf};
                }
                boxes.push_back({lo, hi});
            }
            return boxes;
        }
    }  // namespace

    void LightMaps::index_cost(ReadStats& stats) const {
        stats.index_vertices += support_boxes_.empty() ? 0 : 3 * opaque_support_.size();
        stats.index_boxes += support_boxes_.size();
        stats.index_bytes += support_boxes_.capacity() * sizeof(SupportBox) + sizeof(support_boxes_);
    }

    LightMaps::LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps, bool edge, int patch_split,
                         DirectOptions direct)
        : carrier_(carrier), maps_(static_cast<std::size_t>(carrier.count())),
          edges_(static_cast<std::size_t>(carrier.count())), mapped_(static_cast<std::size_t>(carrier.count()), 0),
          edge_ramp_(edge), patch_split_(std::max(0, patch_split)),
          pencil_base_(static_cast<std::size_t>(carrier.count()), 0), bins_(static_cast<std::size_t>(carrier.count())),
          direct_(direct) {
        direct_.lines = std::max(1, direct_.lines);
        direct_.queries = std::max(1, direct_.queries);
        // SHARE and MARCH read the edge of the pencil's map: its field is made for them too.
        const bool probes = direct_.form == DirectForm::SHARE || direct_.form == DirectForm::MARCH;
        std::size_t support_budget = 0;
        for (const ReadLightMap& m : maps) {
            if (m.cell >= 0 && m.cell < carrier.count() && m.map != nullptr) {
                maps_[static_cast<std::size_t>(m.cell)].push_back(m.map);
                if (edge_ramp_ && direct_.form == DirectForm::RAMP && !m.map->pencil.views.empty()) {
                    const auto& face = m.map->pencil.views.front();
                    support_budget = std::max(support_budget, static_cast<std::size_t>(face.width) * face.height);
                }
            }
        }
        for (int c = 0; c < carrier.count(); ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            const UnifiedCell& cell = carrier.cell(c);
            if (complete_support_ && cell.geometry.has_region() && !cell.abilities.has(Ability::EMPTY)) {
                const auto& mesh = cell.abilities.triangles;
                const auto room = support_budget - opaque_support_.size() - excluded_.size();
                if (!cell.abilities.has(Ability::LENDS_TRIANGLES) || !cell.abilities.has(Ability::PASSES_UNCHANGED) ||
                    (!mesh.empty() && room == 0)) {
                    complete_support_ = false;
                } else if (mesh.size() > room) {
                    Vec3 low = mesh.front().p[0], high = low;
                    for (const auto& t : mesh) {
                        if (t.cover_varies || t.cover != 1) {
                            complete_support_ = false;
                            break;
                        }
                        for (Vec3 p : t.p) {
                            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
                            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
                        }
                    }
                    if (complete_support_) {
                        const Vec3 centre = cell.placement.to_world(0.5 * (low + high));
                        Real radius = 0;
                        for (const auto& t : mesh) {
                            for (Vec3 p : t.p) {
                                const Vec3 d = cell.placement.to_world(p) - centre;
                                radius = std::max(radius, std::hypot(d.x, d.y, d.z));
                            }
                        }
                        excluded_.push_back({centre, radius});
                    }
                } else {
                    for (const auto& t : cell.abilities.triangles) {
                        if (t.cover_varies || t.cover != 1) {
                            complete_support_ = false;
                            break;
                        }
                        opaque_support_.push_back({cell.placement.to_world(t.p[0]), cell.placement.to_world(t.p[1]),
                                                   cell.placement.to_world(t.p[2])});
                    }
                }
            }
            // A source with a REST (the part of an emitter that is no pencil: `emit_rest`, `rest_power`) has light the
            // maps do not carry, and no connection could be made for the rest alone: every light of a source is
            // taken once, so such a cell is not mapped; its connection is the cell's own `toward` (the whole source).
            const bool has_rest =
                static_cast<bool>(cell.source.emit_rest) &&
                (cell.source.rest_power.x > 0.0 || cell.source.rest_power.y > 0.0 || cell.source.rest_power.z > 0.0);
            if (has_rest || cell.source.pencils.empty() || maps_[i].size() != cell.source.pencils.size()) {
                continue;
            }
            bool shapes = true;
            for (std::size_t k = 0; k < maps_[i].size(); ++k) {
                const PencilMap& map = *maps_[i][k];
                const bool parallel = cell.source.pencils[k].shape == SourcePencil::Shape::PARALLEL;
                shapes = shapes && !map.pencil.views.empty() &&
                         (map.pencil.views.front().kind == PencilKind::PARALLEL) == parallel;
            }
            if (shapes) {
                mapped_[i] = 1;
                cells_.push_back(c);
                // The edge field of each PARALLEL map whose pencil declares a width: for every lattice
                // cell the offset to the nearest cell that has a 4-neighbour with another first
                // meeting (the change of lit and shadow for a receiver in it), by two passes of the
                // 8-point sequential distance transform, made once a map.
                edges_[i].resize(maps_[i].size());
                const auto build_edges = [&](std::size_t k) {
                    const PencilMap& map = *maps_[i][k];
                    const SourcePencil& sp = cell.source.pencils[k];
                    const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
                    if (!(parallel ? sp.width > 0.0 : sp.spacing > 0.0)) {
                        return;
                    }
                    edges_[i][k].resize(map.pencil.views.size());
                    for (const PencilView& v : map.pencil.views) {
                        // The distance field holds offsets in 16 bits: a lattice wider than that cannot be held.
                        if (v.width >= 16000 || v.height >= 16000) {
                            throw std::invalid_argument("light map: a lattice side of 16000 or more");
                        }
                    }
                    // The views' fields are independent: made by the host team (one thread where this is already inside a team, or BOLT_READ_SERIAL_PREP=1).
                    const bool team = map.pencil.views.size() > 1 && !omp_in_parallel() && !std::getenv("BOLT_READ_SERIAL_PREP");
#pragma omp parallel for schedule(dynamic, 1) if(team)
                    for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                        EdgeField& f = edges_[i][k][vw];
                        const PencilView& v = map.pencil.views[vw];
                        f.width = v.width;
                        f.height = v.height;
                        const int w = f.width, h = f.height;
                        // The distance field holds offsets in 16 bits: a lattice wider than that cannot be held.
                        if (w >= 16000 || h >= 16000) {
                            throw std::invalid_argument("light map: a lattice side of 16000 or more");
                        }
                        const std::size_t n = static_cast<std::size_t>(w) * h;
                        const std::int16_t far = 16000;
                        f.dx.assign(n, far);
                        f.dy.assign(n, far);
                        f.partner.assign(n, -1);
                        const auto changes = [&](int x, int y, int ox, int oy) {
                            return surface_changes(v, map.at(vw, x, y), x, y, map.at(vw, ox, oy), ox, oy);
                        };
                        for (int y = 0; y < h; ++y) {
                            for (int x = 0; x < w; ++x) {
                                const int nx[4] = {x - 1, x + 1, x, x}, ny[4] = {y, y, y - 1, y + 1};
                                for (int q = 0; q < 4; ++q) {
                                    if (nx[q] < 0 || nx[q] >= w || ny[q] < 0 || ny[q] >= h) {
                                        continue;
                                    }
                                    if (changes(x, y, nx[q], ny[q])) {
                                        const std::size_t at = static_cast<std::size_t>(y) * w + x;
                                        f.dx[at] = 0;
                                        f.dy[at] = 0;
                                        f.partner[at] = ny[q] * w + nx[q];
                                        break;
                                    }
                                }
                            }
                        }
                        const auto relax = [&](int x, int y, int ox, int oy) {
                            const int sx = x + ox, sy = y + oy;
                            if (sx < 0 || sx >= w || sy < 0 || sy >= h) {
                                return;
                            }
                            const std::size_t from = static_cast<std::size_t>(sy) * w + sx;
                            if (f.dx[from] == far) {
                                return;
                            }
                            const int cx = f.dx[from] + ox, cy = f.dy[from] + oy;
                            const std::size_t at = static_cast<std::size_t>(y) * w + x;
                            const long mine = f.dx[at] == far ? std::numeric_limits<long>::max()
                                                              : static_cast<long>(f.dx[at]) * f.dx[at] +
                                                                    static_cast<long>(f.dy[at]) * f.dy[at];
                            if (static_cast<long>(cx) * cx + static_cast<long>(cy) * cy < mine) {
                                f.dx[at] = static_cast<std::int16_t>(cx);
                                f.dy[at] = static_cast<std::int16_t>(cy);
                                f.partner[at] = f.partner[from];
                            }
                        };
                        for (int y = 0; y < h; ++y) {
                            for (int x = 0; x < w; ++x) {
                                relax(x, y, -1, 0);
                                relax(x, y, 0, -1);
                                relax(x, y, -1, -1);
                                relax(x, y, 1, -1);
                            }
                            for (int x = w - 1; x >= 0; --x) {
                                relax(x, y, 1, 0);
                            }
                        }
                        for (int y = h - 1; y >= 0; --y) {
                            for (int x = w - 1; x >= 0; --x) {
                                relax(x, y, 1, 0);
                                relax(x, y, 0, 1);
                                relax(x, y, -1, 1);
                                relax(x, y, 1, 1);
                            }
                            for (int x = 0; x < w; ++x) {
                                relax(x, y, -1, 0);
                            }
                        }
                    }
                };
                if (edge || patch_split_ > 0 || probes) {
                    const std::size_t n = maps_[i].size();
                    if (n > 1 && !std::getenv("BOLT_READ_SERIAL_PREP")) {
                        std::vector<std::exception_ptr> errors(n);
#pragma omp parallel for schedule(dynamic, 1)
                        for (std::size_t k = 0; k < n; ++k) {
                            try {
                                build_edges(k);
                            } catch (...) {
                                errors[k] = std::current_exception();
                            }
                        }
                        for (const auto& error : errors)
                            if (error)
                                std::rethrow_exception(error);
                    } else {
                        for (std::size_t k = 0; k < n; ++k)
                            build_edges(k);
                    }
                }
                make_bins(cell, bins_[i]);
            }
        }
        // Is the direct light fixed for an event (`fixed_direct`)? A finite emitter may draw another point whatever
        // the first draw gave, so this is decided by the declarations, never by what was observed.
        for (int i = 0; i < carrier.count(); ++i) {
            const UnifiedCell& cell = carrier.cell(i);
            if (!(cell.abilities.has(Ability::EMPTY) || cell.abilities.has(Ability::FIXED_TRANSMISSION))) {
                fixed_direct_ = false;
            }
            if (mapped(i)) {
                for (const SourcePencil& sp : cell.source.pencils) {
                    if (sp.shape != SourcePencil::Shape::PARALLEL) {
                        fixed_direct_ = false;
                    }
                }
            }
        }
        // The sky's beams that the bulk proofs are made for (7.3): a PARALLEL pencil with a width, in the field,
        // whose edge ramp is made.
        sky_index_.resize(static_cast<std::size_t>(carrier.count()));
        for (const int c : cells_) {
            const UnifiedCell& cell = carrier.cell(c);
            auto& index = sky_index_[static_cast<std::size_t>(c)];
            index.assign(cell.source.pencils.size(), -1);
            for (std::size_t k = 0; k < index.size(); ++k) {
                const SourcePencil& sp = cell.source.pencils[k];
                if (edge_ramp_ && sp.shape == SourcePencil::Shape::PARALLEL && sp.width > 0.0 && sp.in_field &&
                    !edges_[static_cast<std::size_t>(c)][k].empty()) {
                    index[k] = static_cast<int>(sky_beams_.size());
                    sky_beams_.push_back({maps_[static_cast<std::size_t>(c)][k], sp.width,
                                          cell.placement.to_world(sp.centre), sp.radius});
                }
            }
        }
        if (complete_support_ && edge_ramp_ && direct_.form == DirectForm::RAMP && opaque_support_.size() >= RUN) {
            const auto reachable = [&](int c) {
                const auto i = static_cast<std::size_t>(c);
                const auto& pencils = carrier.cell(c).source.pencils;
                for (std::size_t k = 0; k < bins_[i].size(); ++k) {
                    if (!bins_[i][k].shaped || pencils[k].shape != SourcePencil::Shape::HEMISPHERE) {
                        continue;
                    }
                    const auto& face = maps_[i][k]->pencil.views.front();
                    if (opaque_support_.size() + excluded_.size() <=
                        static_cast<std::size_t>(face.width) * face.height) {
                        return true;
                    }
                }
                return false;
            };
            if (std::any_of(cells_.begin(), cells_.end(), reachable)) {
                support_boxes_ = support_boxes(opaque_support_);
            }
        }
        if (patch_split_ > 0) {
            triangle_of_.resize(static_cast<std::size_t>(carrier.count()));
            // A cell's table is its own: the cells' tables are made by the host team (BOLT_READ_SERIAL_PREP=1: one thread).
            const bool team = carrier.count() > 1 && !omp_in_parallel() && !std::getenv("BOLT_READ_SERIAL_PREP");
#pragma omp parallel for schedule(dynamic, 1) if(team)
            for (int c = 0; c < carrier.count(); ++c) {
                if (!carrier.cell(c).abilities.has(Ability::LENDS_TRIANGLES)) {
                    continue;
                }
                const auto& triangles = carrier.cell(c).abilities.triangles;
                triangle_of_[c].reserve(triangles.size());
                for (std::size_t q = 0; q < triangles.size(); ++q) {
                    triangle_of_[static_cast<std::size_t>(c)][triangles[q].key] = static_cast<int>(q);
                }
            }
            for (const int c : cells_) {
                pencil_base_[static_cast<std::size_t>(c)] = pencil_total_;
                pencil_total_ += carrier.cell(c).source.pencils.size();
            }
            shards_ = std::make_unique<PatchShard[]>(PATCH_SHARDS);
        }
    }

    // ------------------------------------------------------------------------------------------------
    // The direct term of an area lamp as a sum over the lamp's bins (header: DirectForm).
    // ------------------------------------------------------------------------------------------------

    namespace {

        // The share of a triangle's area where the linear function with the values f0, f1, f2 at its
        // corners is positive (exact).
        Real positive_fraction(Real f0, Real f1, Real f2) {
            Real v[3] = {f0, f1, f2};
            std::sort(v, v + 3, [](Real p, Real q) { return p > q; });
            const Real a = v[0], b = v[1], c = v[2];
            if (!(a > 0.0)) {
                return 0.0;
            }
            if (c >= 0.0) {
                return 1.0;
            }
            if (b <= 0.0) {
                return a * a / ((a - b) * (a - c));
            }
            return 1.0 - c * c / ((a - c) * (b - c));
        }

        // A transmittance that is 0 or 1 in all three channels (an opaque answer).
        bool is_hard(const Colour& t) {
            return t.x == t.y && t.y == t.z && (t.x == 0.0 || t.x == 1.0);
        }

        void add_lookup(ReadStats* stats, const PencilLookupCounts& counts) {
            stats->map_asked += counts.asked;
            stats->map_seen += counts.seen;
            stats->map_hidden += counts.hidden;
            stats->map_unsure += counts.unsure;
            stats->map_reasons.resize(UNSURE_KINDS, 0);
            for (int q = 0; q < UNSURE_KINDS; ++q) {
                stats->map_reasons[static_cast<std::size_t>(q)] += counts.by_reason[q];
            }
        }

    }  // namespace

    const char* direct_form_name(DirectForm form) {
        switch (form) {
            case DirectForm::POINT:
                return "point";
            case DirectForm::RAMP:
                return "ramp";
            case DirectForm::SHARE:
                return "share";
            case DirectForm::MARCH:
                return "march";
            case DirectForm::LINES:
                return "lines";
        }
        return "ramp";
    }

    bool direct_form_from_name(const std::string& name, DirectForm* form) {
        for (const DirectForm f :
             {DirectForm::POINT, DirectForm::RAMP, DirectForm::SHARE, DirectForm::MARCH, DirectForm::LINES}) {
            if (name == direct_form_name(f)) {
                *form = f;
                return true;
            }
        }
        return false;
    }

    // The bins of a cell's pencils. An emitter group's pencils are the centres of the p^2 congruent
    // triangles of its piece's edge subdivision, in the generator's order: for i, for j with i + j < p,
    // the triangle "up" (i, j) (corners (i, j), (i + 1, j), (i, j + 1) in the lattice of the piece's
    // edge vectors divided by p) and, when i + j + 1 < p, the triangle "down" (i, j) (corners
    // (i + 1, j), (i, j + 1), (i + 1, j + 1)). Two triangles share an edge when they are up (i, j) and
    // down (i, j), down (i, j - 1) or down (i - 1, j). The lattice's vectors are read from the centres
    // of up (0, 0), up (1, 0), up (0, 1) (the centre of up (i, j) is the corner (i, j) plus a third of
    // each vector). A group whose count is not p^2 has bins with no triangle and no neighbour.
    void LightMaps::make_bins(const UnifiedCell& cell, std::vector<Bin>& out) {
        const std::vector<SourcePencil>& pencils = cell.source.pencils;
        out.assign(pencils.size(), Bin{});
        for (std::size_t gi = 0; gi < cell.source.emitter_groups.size(); ++gi) {
            const EmitterGroup& g = cell.source.emitter_groups[gi];
            if (g.count == 0 || g.first + g.count > pencils.size()) {
                continue;
            }
            for (std::size_t q = 0; q < g.count; ++q) {
                out[g.first + q].group = static_cast<int>(gi);
            }
            const int n = static_cast<int>(g.count);
            const int p = static_cast<int>(std::lround(std::sqrt(static_cast<Real>(n))));
            if (p < 1 || p * p != n) {
                continue;
            }
            std::vector<int> up(static_cast<std::size_t>(p) * p, -1), down(static_cast<std::size_t>(p) * p, -1);
            int next = 0;
            for (int i = 0; i < p; ++i) {
                for (int j = 0; i + j < p; ++j) {
                    up[static_cast<std::size_t>(i) * p + j] = next++;
                    if (i + j + 1 < p) {
                        down[static_cast<std::size_t>(i) * p + j] = next++;
                    }
                }
            }
            if (p == 1 && g.points) {
                const auto split = g.points(2);
                if (split.size() == 4) {
                    const Vec3 u = cell.placement.to_world_direction(2 * (split[3].origin - split[0].origin));
                    const Vec3 w = cell.placement.to_world_direction(2 * (split[2].origin - split[0].origin));
                    const Vec3 base = cell.placement.to_world(pencils[g.first].origin) - (1.0 / 3.0) * (u + w);
                    out[g.first].vertex = {base, base + u, base + w};
                    out[g.first].shaped = length(cross(u, w)) > 0;
                }
            }
            if (next != n || p < 2) {
                continue;
            }
            const auto world = [&](int local) {
                return cell.placement.to_world(pencils[g.first + static_cast<std::size_t>(local)].origin);
            };
            const Vec3 o00 = world(up[0]);
            const Vec3 u = world(up[static_cast<std::size_t>(p)]) - o00;
            const Vec3 w = world(up[1]) - o00;
            const Vec3 p0 = o00 - (1.0 / 3.0) * (u + w);
            const auto corner = [&](int i, int j) { return p0 + static_cast<Real>(i) * u + static_cast<Real>(j) * w; };
            const auto link = [&](int a, int b) {
                Bin& A = out[g.first + static_cast<std::size_t>(a)];
                Bin& B = out[g.first + static_cast<std::size_t>(b)];
                for (int& slot : A.neighbour) {
                    if (slot < 0) {
                        slot = static_cast<int>(g.first) + b;
                        break;
                    }
                }
                for (int& slot : B.neighbour) {
                    if (slot < 0) {
                        slot = static_cast<int>(g.first) + a;
                        break;
                    }
                }
            };
            for (int i = 0; i < p; ++i) {
                for (int j = 0; i + j < p; ++j) {
                    const int a = up[static_cast<std::size_t>(i) * p + j];
                    Bin& A = out[g.first + static_cast<std::size_t>(a)];
                    A.shaped = true;
                    A.vertex = {corner(i, j), corner(i + 1, j), corner(i, j + 1)};
                    if (i + j + 1 < p) {
                        const int d = down[static_cast<std::size_t>(i) * p + j];
                        Bin& D = out[g.first + static_cast<std::size_t>(d)];
                        D.shaped = true;
                        D.vertex = {corner(i + 1, j), corner(i, j + 1), corner(i + 1, j + 1)};
                        link(a, d);
                    }
                    if (j >= 1) {
                        link(a, down[static_cast<std::size_t>(i) * p + (j - 1)]);
                    }
                    if (i >= 1) {
                        link(a, down[static_cast<std::size_t>(i - 1) * p + j]);
                    }
                }
            }
        }
    }

    namespace {

        // The first recorded surface from the sky can hide an entire second layer
        // in the receiving cell. Project that layer from the receiver itself. In
        // coordinates (u,v,1) a direction is L + u*U + v*V; a triangle subtends
        // three linear half spaces in these coordinates, at any positive depth.
        // What does not depend on the beam (the triangles relative to the point, the normals of their edges)
        // is made once for the event, by the first beam that asks.
        using SkyCone = std::array<Vec3, 4>;

        // The side of the mask of the footprint's directions (7.2): a row is one word of 16 bits, so that a
        // cone's interval in a row is made by two shifts and the mask is 16 words, 32 bytes.
        constexpr int MASK_SIDE = 16;

        // The footprint's directions as MASK_SIDE x MASK_SIDE samples at the centres of the squares, and the
        // samples that the cones put into it have taken: a cone is put in as it is made, none is kept.
        struct ShadowMask {
            std::array<std::uint16_t, MASK_SIDE> rows{};
            long long cones = 0;

            // The cone's half spaces `p.x u + p.y v + p.z > 0` leave one interval of columns in the row of
            // height v; the cone's samples are the intervals' union over the rows.
            void add(const SkyCone& cone, OwnShadowCounts& counts) {
                ++cones;
                for (int row = 0; row < MASK_SIDE; ++row) {
                    if (rows[static_cast<std::size_t>(row)] == std::numeric_limits<std::uint16_t>::max()) {
                        continue;
                    }
                    ++counts.mask_rows;
                    const Real v = sample_at(row);
                    int lo = 0, hi = MASK_SIDE;
                    for (const Vec3 p : cone) {
                        const Real q = p.z + v * p.y;
                        if (p.x == 0) {
                            if (q <= 0) {
                                hi = 0;
                            }
                        } else {
                            // The column at which the half space begins (p.x > 0) or ends (p.x < 0).
                            const Real cut =
                                std::clamp((-q / p.x + Real(0.5)) * MASK_SIDE - Real(0.5), Real(-1), Real(MASK_SIDE));
                            if (p.x > 0) {
                                lo = std::max(lo, static_cast<int>(std::floor(cut)) + 1);
                            } else {
                                hi = std::min(hi, static_cast<int>(std::ceil(cut)));
                            }
                        }
                        if (lo >= hi) {
                            break;
                        }
                    }
                    if (hi > lo) {
                        rows[static_cast<std::size_t>(row)] |= static_cast<std::uint16_t>((1u << hi) - (1u << lo));
                    }
                }
            }

            // The coordinate in [-1/2, 1/2] of the centre of row or column i.
            static Real sample_at(int i) { return (Real(i) + Real(0.5)) / MASK_SIDE - Real(0.5); }
        };

        // A triangle that a cone may be made of: opaque with one constant cover, and not the receiving
        // triangle (by identity, even when round-off moves the point off its plane).
        bool may_shadow(const LentTriangle& t, const Answer& event) {
            return !(t.key == event.visibility.key || t.cover_varies || t.cover != 1);
        }

        // The point (the origin) lies in the plane of the triangle a, b, c to within the rounding of its position:
        // the triangle subtends no area. `side` is the offset of the plane's normal from the point, positive when
        // the point lies on the side the winding faces.
        bool in_plane(Vec3 a, Vec3 b, Vec3 c, Real& side) {
            const Vec3 n = cross(b - a, c - a);
            side = dot(a, n);
            const Real slack = numerics().gather_in_face * length(n) * (length(a) + length(b - a) + length(c - a));
            return std::abs(side) <= slack;
        }

        // The support plane (7.2): whether every vertex v of every triangle that a cone may be made of lies on
        // or below the plane of the point x, n . (v - x) <= -support_round sum |(v - x)_i n_i|. A triangle
        // through the point's plane that local_shadows skips does not count against it. Made once for the event.
        bool support_below(const UnifiedCell& cell, const Answer& event, EventShadows& shadows,
                           OwnShadowCounts& counts) {
            if (shadows.support_tested) {
                return shadows.support_clear;
            }
            shadows.support_tested = shadows.support_clear = true;
            ++counts.support_events;
            const Vec3 x = event.point;
            const Vec3 n = event.visibility.geometric_normal;
            for (const LentTriangle& t : cell.abilities.triangles) {
                if (!may_shadow(t, event)) {
                    continue;
                }
                ++counts.support_triangles;
                bool below = true;
                for (const Vec3 v : t.p) {
                    const Vec3 d = v - x;
                    const Real size = std::abs(d.x * n.x) + std::abs(d.y * n.y) + std::abs(d.z * n.z);
                    below = below && dot(d, n) <= -numerics().support_round * size;
                }
                Real side = 0;
                if (!below && !in_plane(t.p[0] - x, t.p[1] - x, t.p[2] - x, side)) {
                    shadows.support_clear = false;
                    break;
                }
            }
            counts.support_events_clear += shadows.support_clear;
            return shadows.support_clear;
        }

        // The cones of the receiver's triangles for the beam of the footprint L + u U + v V, put into the mask.
        void local_shadows(const UnifiedCell& cell, const PencilView& pv, const Answer& event, Real width,
                           EventShadows& shadows, ShadowMask& mask, OwnShadowCounts& counts) {
            const Vec3 L = cell.placement.to_local_direction(-1 * pv.forward);
            const Vec3 U = width * cell.placement.to_local_direction(normalize(pv.ax));
            const Vec3 V = width * cell.placement.to_local_direction(normalize(pv.ay));
            // Only subtract directions on the receiver's outgoing geometric
            // hemisphere. The other side keeps the original map estimate.
            const Vec3 normal = event.visibility.geometric_normal;
            const Vec3 horizon{dot(U, normal), dot(V, normal), dot(L, normal)};
            if (!(horizon.z > 0)) {
                ++counts.away;
                return;
            }
            if (support_below(cell, event, shadows, counts)) {
                ++counts.support_clear;
                return;
            }
            if (!shadows.made) {
                shadows.made = true;
                const Vec3 x = event.point;
                for (const LentTriangle& t : cell.abilities.triangles) {
                    if (!may_shadow(t, event)) {
                        continue;
                    }
                    const Vec3 a = t.p[0] - x, b = t.p[1] - x, c = t.p[2] - x;
                    Real h = 0;
                    if (in_plane(a, b, c, h)) {
                        continue;
                    }
                    shadows.triangles.push_back({a, b, c, cross(a, b), cross(b, c), cross(c, a), h > 0});
                }
            }
            const auto excluded = [](Vec3 p) { return p.z + Real(0.5) * (std::abs(p.x) + std::abs(p.y)) <= 0; };
            for (const EventShadows::Triangle& t : shadows.triangles) {
                if (std::max({dot(t.a, L), dot(t.b, L), dot(t.c, L)}) <= 0) {
                    continue;
                }
                const auto plane = [&](Vec3 edge) {
                    const Vec3 p{dot(U, edge), dot(V, edge), dot(L, edge)};
                    return t.positive ? p : -1 * p;
                };
                // The cone goes at the first edge that excludes it.
                const Vec3 first = plane(t.ab);
                if (excluded(first)) {
                    continue;
                }
                const Vec3 second = plane(t.bc);
                if (excluded(second)) {
                    continue;
                }
                const Vec3 third = plane(t.ca);
                if (!excluded(third)) {
                    mask.add({first, second, third, horizon}, counts);
                }
            }
        }

        // Linearized parallel pencil: a square footprint at the nearest shadow edge's
        // blocker depth. Find the nearest edge in the square's maximum norm, then
        // integrate all lit cells under the footprint, not just that edge's half-plane.
        // This remains a single-depth approximation when several blockers overlap.
        // The cells of the map it reads, by the ring search of the nearest change and by the integral over
        // the footprint, are added to the statistics when the call ends.
        struct EdgeReads {
            ReadStats* stats;
            long long search = 0, area = 0;
            bool searching = true;
            ~EdgeReads() {
                if (stats != nullptr) {
                    stats->edge_search_reads += search;
                    stats->edge_area_reads += area;
                }
            }
        };

        Real ramp_by_edge(const PencilMap& map, std::size_t vw, Real fi, Real fj, Real depth, Real cell_size,
                          Real width, Real nearest, bool point_lit, int w, int h, Vec3 xw, Vec3 normal,
                          const UnifiedCell& receiver, int receiver_id, const Answer& event, bool classify_only,
                          ReadStats* stats, EventShadows* shadows) {
            EdgeReads reads{stats};
            const PencilView& pv = map.pencil.views[vw];
            // The distance along the line of cell (x, y) to the receiver's PLANE (through the point,
            // with its normal): a cell whose first meeting is nearer than that is a blocker; the
            // receiver's own surface, tilted against the lines, is nearer in some cells and farther
            // in others and is not. Without a usable normal the plane is the point's depth.
            const Real across_normal = dot(pv.forward, normal);
            const bool planar = std::abs(across_normal) > numerics().edge_normal_usable;
            const auto plane_depth = [&](int x, int y) -> Real {
                if (!planar) {
                    return depth;
                }
                const Vec3 start = pv.start(x, y);
                return dot(xw - start, normal) / across_normal;
            };
            const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(depth));
            if (!(cell_size > 0 && depth > 0 && width > 0)) {
                return -1.0;
            }
            const Real reach = Real(0.5) * depth * width;
            // The edge field stores Euclidean distances; include the corners.
            if ((nearest - 1.5) * cell_size >= std::sqrt(Real(2)) * reach) {
                return -1.0;
            }
            const int i = static_cast<int>(std::floor(fi + 0.5)), j = static_cast<int>(std::floor(fj + 0.5));
            const int limit = static_cast<int>(std::min(Real(std::max(w, h)), std::ceil(reach / cell_size) + 2));
            // The point's own cell must hold the state the point has (an unsure cell resolved by a
            // line against the map's meeting is not one continuous surface with its neighbours).
            if (i < 0 || i >= w || j < 0 || j >= h ||
                (map.at(vw, i, j).distance >= plane_depth(i, j) - tol) != point_lit) {
                return -1.0;
            }
            const auto lit_for = [&](int x, int y) {
                ++(reads.searching ? reads.search : reads.area);
                return map.at(vw, x, y).distance >= plane_depth(x, y) - tol;
            };
            Real best = std::numeric_limits<Real>::infinity(), best_blocker = 0.0;
            for (int r = 0; r <= limit; ++r) {
                if (static_cast<Real>(r) - 1.5 > best) {
                    break;
                }
                for (int oy = -r; oy <= r; ++oy) {
                    const int y = j + oy;
                    if (y < 0 || y >= h) {
                        continue;
                    }
                    const bool edge_row = oy == -r || oy == r;
                    for (int ox = -r; ox <= r; ox += (edge_row || r == 0) ? 1 : 2 * r) {
                        const int x = i + ox;
                        if (x < 0 || x >= w) {
                            continue;
                        }
                        const bool here = lit_for(x, y);
                        // The boundary with the right neighbour (vertical, at x + 1/2) and with the
                        // lower one (horizontal, at y + 1/2).
                        for (int side = 0; side < 2; ++side) {
                            const int nx = x + (side == 0 ? 1 : 0), ny = y + (side == 1 ? 1 : 0);
                            if (nx >= w || ny >= h) {
                                continue;
                            }
                            const bool other = lit_for(nx, ny);
                            if (other == here) {
                                continue;
                            }
                            // The distance from the point to the boundary's segment.
                            const Real bx = side == 0 ? x + 0.5 : x, by = side == 0 ? y : y + 0.5;
                            Real d1, d2;
                            if (side == 0) {
                                d1 = std::abs(fi - bx);
                                d2 = std::max<Real>(0.0, std::abs(fj - by) - 0.5);
                            } else {
                                d1 = std::abs(fj - by);
                                d2 = std::max<Real>(0.0, std::abs(fi - bx) - 0.5);
                            }
                            const Real dist = std::max(d1, d2);
                            if (dist < best) {
                                best = dist;
                                const int sx = here ? nx : x, sy = here ? ny : y;
                                best_blocker = plane_depth(sx, sy) - map.at(vw, sx, sy).distance;
                            }
                        }
                    }
                }
            }
            reads.searching = false;
            if (!std::isfinite(best)) {
                return -1.0;
            }
            const Real half = (Real(0.5) * best_blocker * width) / cell_size;
            // Outside the recorded footprint the map has no visibility samples.
            // Return the original point answer rather than renormalize a partial box.
            if (!(best < half && fi - half >= -0.5 && fj - half >= -0.5 && fi + half <= w - 0.5 &&
                  fj + half <= h - 0.5)) {
                return -1.0;
            }
            const auto overlap = [half](Real delta) {
                return std::max(Real(0), std::min(half, delta + Real(0.5)) - std::max(-half, delta - Real(0.5)));
            };
            const int x0 = std::max(0, static_cast<int>(std::floor(fi - half + 0.5)));
            const int x1 = std::min(w, static_cast<int>(std::ceil(fi + half + 0.5)));
            const int y0 = std::max(0, static_cast<int>(std::floor(fj - half + 0.5)));
            const int y1 = std::min(h, static_cast<int>(std::ceil(fj + half + 0.5)));
            Real lit = 0, area = 0;
            for (int y = y0; y < y1; ++y) {
                const Real dy = overlap(y - fj);
                Real row = 0, extent = 0;
                for (int x = x0; x < x1; ++x) {
                    const Real dx = overlap(x - fi);
                    extent += dx;
                    if (lit_for(x, y)) {
                        row += dx;
                    }
                }
                lit += row * dy;
                area += extent * dy;
            }
            const Real share = area > 0 ? lit / area : Real(-1);
            const auto& abilities = receiver.abilities;
            // A classification probe uses the patch centre, not event.point.
            // Leave it fractional so that the actual event is evaluated.
            if (classify_only || point_lit || map.at(vw, i, j).cell < 0 || !(share > 0 && share < 1) ||
                event.kind != Answer::Kind::EVENT || !abilities.has(Ability::LENDS_TRIANGLES) ||
                !abilities.has(Ability::PASSES_UNCHANGED) ||
                abilities.triangles.size() > static_cast<std::size_t>(w) * h) {
                return share;
            }
            OwnShadowCounts spare;
            OwnShadowCounts& counts = stats != nullptr ? stats->own_shadow : spare;
            ++counts.requests;
            ShadowMask mask;
            EventShadows own;
            local_shadows(receiver, pv, event, width, shadows != nullptr ? *shadows : own, mask, counts);
            if (mask.cones == 0) {
                return share;
            }
            ++counts.with_cones;
            counts.cones += mask.cones;
            // The mask's samples are the footprint's directions that the receiver's own triangles block. When
            // the map's first meeting is the receiver itself, the map has that layer in its share already: the
            // share is bounded by the part left open. Else the lit part of the blocked samples, the only ones
            // read in the map, is taken from the share.
            const bool same = map.at(vw, i, j).cell == receiver_id;
            int blocked = 0;
            for (int row = 0; row < MASK_SIDE; ++row) {
                const std::uint16_t bits = mask.rows[static_cast<std::size_t>(row)];
                if (same) {
                    blocked += std::popcount(bits);
                    continue;
                }
                const int y = std::clamp(
                    static_cast<int>(std::floor(fj + 2 * half * ShadowMask::sample_at(row) + Real(0.5))), 0, h - 1);
                for (std::uint16_t rest = bits; rest != 0; rest &= static_cast<std::uint16_t>(rest - 1)) {
                    const Real u = ShadowMask::sample_at(std::countr_zero(rest));
                    const int x = std::clamp(static_cast<int>(std::floor(fi + 2 * half * u + Real(0.5))), 0, w - 1);
                    ++counts.mask_reads;
                    blocked += lit_for(x, y);
                }
            }
            const Real taken = Real(blocked) / (MASK_SIDE * MASK_SIDE);
            if (same) {
                return std::min(share, 1 - taken);
            }
            // An area is not negative: the share is the exact integral over the map's squares and the part
            // taken is sampled at MASK_SIDE^2 places, so it can exceed the share (docs/implementation.md 7.2).
            if (taken > share) {
                ++counts.floored;
                counts.floor_excess.add(taken - share);
                return 0;
            }
            return share - taken;
        }

    }  // namespace

    // The share of the pencil's directions that see the point (1 lit, 0 shadow): the pencil's node
    // stands for a width of directions, and turning the direction by delta moves a shadow's edge on
    // the receiver by d_b delta (d_b the blocker's distance from the point), so a point at the signed
    // distance t from one axis-aligned edge sees clamp(1/2 + t / (d_b width), 0, 1) of the node.
    // For a parallel pencil, multiple edges instead divide the same footprint. The edge and the
    // blocker's depth are the map's: the nearest cell whose first meeting changes (the field of the
    // constructor), and its depth. Where no change is within the ramp, or the nearest change is not a
    // blocker of this point, the map's own answer.
    Real LightMaps::ramp(const std::vector<EdgeField>& fields, const PencilMap& map, const SourcePencil& sp, Vec3 xw,
                         Real t, int receiver, const Answer& event, bool classify_only, ReadStats* stats,
                         EventShadows* shadows) const {
        // The view that holds the point, its lattice cell, the point's distance along its line and
        // the length of one lattice cell in the units the width is given in: PARALLEL across the
        // lines (the width an angle, the blocker's depth multiplies it); a point's cube in angle at
        // the cell (the width a length on the emitter; the shift of the angular position of the
        // blocker's edge against the point's is spacing x (1 / d_b - 1 / d_x)).
        const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
        std::size_t vw = fields.size();
        int i = 0, j = 0;
        Real depth = 0.0, cell_size = 0.0;
        for (std::size_t k = 0; k < fields.size() && vw == fields.size(); ++k) {
            const PencilView& v = map.pencil.views[k];
            if (parallel) {
                const Vec3 foot = xw - dot(xw - v.origin, v.forward) * v.forward - v.origin;
                const Real a = dot(foot, v.ax) / dot(v.ax, v.ax), b = dot(foot, v.ay) / dot(v.ay, v.ay);
                i = static_cast<int>(std::floor(v.index_i(a) + 0.5));
                j = static_cast<int>(std::floor(v.index_j(b) + 0.5));
                depth = dot(xw - v.origin, v.forward);
                cell_size = v.step_a() * length(v.ax);
            } else {
                const Vec3 d = xw - v.origin;
                const Real f = dot(d, v.forward);
                if (!(f > 0.0)) {
                    continue;
                }
                const Real a = dot(d, v.ax) / (f * dot(v.ax, v.ax)), b = dot(d, v.ay) / (f * dot(v.ay, v.ay));
                if (!v.in_face(a, b)) {
                    continue;
                }
                i = static_cast<int>(std::floor(v.index_i(a) + 0.5));
                j = static_cast<int>(std::floor(v.index_j(b) + 0.5));
                depth = length(d);
                // The angle one lattice cell spans at the point: its tangent-plane length over
                // 1 + the squared tangent-plane distance of the point.
                const Real ua = a * length(v.ax), ub = b * length(v.ay);
                cell_size = v.step_a() * length(v.ax) / (1.0 + ua * ua + ub * ub);
            }
            if (i >= 0 && i < v.width && j >= 0 && j < v.height) {
                vw = k;
            }
        }
        if (vw == fields.size()) {
            return t;
        }
        const EdgeField& f = fields[vw];
        if (parallel) {
            const PencilView& pv = map.pencil.views[vw];
            const Vec3 foot = xw - dot(xw - pv.origin, pv.forward) * pv.forward - pv.origin;
            const Real fi = pv.index_i(dot(foot, pv.ax) / dot(pv.ax, pv.ax));
            const Real fj = pv.index_j(dot(foot, pv.ay) / dot(pv.ay, pv.ay));
            const std::size_t at0 = static_cast<std::size_t>(j) * f.width + i;
            if (f.partner[at0] < 0) {
                return t;
            }
            const Real nearest =
                std::sqrt(static_cast<Real>(f.dx[at0]) * f.dx[at0] + static_cast<Real>(f.dy[at0]) * f.dy[at0]);
            const UnifiedCell& cell = carrier_.cell(receiver);
            const Vec3 normal = cell.placement.to_world_direction(event.visibility.geometric_normal);
            const Real share = ramp_by_edge(map, vw, fi, fj, depth, cell_size, sp.width, nearest, t > 0.5, f.width,
                                            f.height, xw, normal, cell, receiver, event, classify_only, stats, shadows);
            return share < 0.0 ? t : share;
        }
        const std::size_t at = static_cast<std::size_t>(j) * f.width + i;
        if (f.partner[at] < 0) {
            return t;
        }
        const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(depth));
        const PencilHit& own = map.at(vw, i, j);
        const PencilView& view = map.pencil.views[vw];
        // The cell across the nearest change: the nearest source cell itself when its first
        // meeting differs from this cell's, else its partner.
        const int sx = i + f.dx[at], sy = j + f.dy[at];
        const PencilHit& at_src = map.at(vw, sx, sy);
        const bool src_differs = surface_changes(view, own, i, j, at_src, sx, sy);
        const PencilHit& across = src_differs ? at_src : map.at(vw, f.partner[at] % f.width, f.partner[at] / f.width);
        const Real cells = std::sqrt(static_cast<Real>(f.dx[at]) * f.dx[at] + static_cast<Real>(f.dy[at]) * f.dy[at]) +
                           (src_differs ? Real(-0.5) : Real(0.5));
        const Real away = std::max<Real>(0.0, cells) * cell_size;
        // The blocker: for a lit point the nearer first meeting across the change, for a shadowed
        // point its own cell's first meeting (the change must then be to a cell that is lit for it).
        const bool across_lit = across.distance >= depth - tol;
        Real blocker;
        if (t > 0.5) {
            if (across_lit) {
                return t;
            }
            blocker = across.distance;
        } else {
            if (!across_lit || own.distance >= depth - tol) {
                return t;
            }
            blocker = own.distance;
        }
        // First order holds while the blocker is farther from the point's origin than the patch the
        // point stands for is wide (numerics().edge_first_order spacings): a blocker nearer than that moves
        // its edge by more than the linear law covers, and the map's hard edge is kept.
        if (!parallel && blocker < numerics().edge_first_order * sp.spacing) {
            return t;
        }
        const Real span = parallel ? (depth - blocker) * sp.width : sp.spacing * (1.0 / blocker - 1.0 / depth);
        if (!(span > 0.0) || away >= 0.5 * span) {
            return t;
        }
        const Real signed_t = t > 0.5 ? away : -away;
        return std::clamp<Real>(0.5 + signed_t / span, 0.0, 1.0);
    }

    Colour LightMaps::visibility(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                 PencilLookupCounts* counts, ReadStats* stats, bool classify_only, SkyVerdict sky,
                                 EventShadows* shadows) const {
        const SourcePencil& sp = carrier_.cell(s).source.pencils[k];
        const auto& pencil = *maps_[static_cast<std::size_t>(s)][k];
        Colour transmittance{};
        if (sky.centre != 0) {
            // Proven for the point (7.3): what the look-up gives, SEEN with no factor or HIDDEN.
            if (sky.centre > 0) {
                transmittance = {1.0, 1.0, 1.0};
            }
        } else {
            const PencilTriangleId own{e, a.visibility.key};
            const LookupResult hit = visible(pencil, carrier_, xw, &own);
            ++counts->asked;
            if (hit.sight == Sight::SEEN) {
                ++counts->seen;
                transmittance = {hit.factor, hit.factor, hit.factor};
            } else if (hit.sight == Sight::HIDDEN) {
                ++counts->hidden;
            } else if (classify_only) {
                // A centre test must not certify a whole patch.
                ++counts->unsure;
                return {};
            } else {
                const auto view = hit.covered ? hit.view : 0;
                const auto& v = pencil.pencil.views[view];
                const Vec3 target = pencil_target(v, xw);
                if (opaque_crossing(pencil, hit, xw, target, carrier_.cell(s).placement.to_world(sp.centre),
                                    sp.radius)) {
                    ++counts->hidden;
                } else {
                    ++counts->unsure;
                    ++counts->by_reason[static_cast<int>(hit.why)];
                    const int target_cell =
                        v.kind == PencilKind::PERSPECTIVE ? pencil.origin_cell[view] : carrier_.inside(target);
                    transmittance = general_transmittance(carrier_, e, xw, target, target_cell, key);
                }
            }
        }
        const auto& field = edges_[static_cast<std::size_t>(s)];
        const auto& bins = bins_[static_cast<std::size_t>(s)];
        const bool ramped = direct_.form == DirectForm::RAMP || k >= bins.size() || bins[k].group < 0;
        // No change of what the lines meet is within the ramp's reach of the point (7.3): the ramp gives t.
        if (!sky.clear && edge_ramp_ && ramped && k < field.size() && !field[k].empty() &&
            transmittance.x == transmittance.y && transmittance.y == transmittance.z &&
            (transmittance.x == 0.0 || transmittance.x == 1.0)) {
            const Real share = ramp(field[k], *maps_[static_cast<std::size_t>(s)][k], sp, xw, transmittance.x, e, a,
                                    classify_only, stats, shadows);
            transmittance = {share, share, share};
        }
        return transmittance;
    }

    // The beams entered for the event: those that face the surface (the direction toward the light is on the
    // side of the geometric normal), carry light, and that the per-patch list leaves to the look-up.
    void LightMaps::sky_enter(int e, const Answer& a, Vec3 xw, std::uint64_t key, ReadStats* stats,
                              std::uint64_t* entered) const {
        const UnifiedCell& E = carrier_.cell(e);
        if (!E.rays.kernel) {
            return;
        }
        const Vec3 normal = E.placement.to_world_direction(a.visibility.geometric_normal);
        const int axis = normal.x != 0 ? 0 : (normal.y != 0 ? 1 : 2);
        for (const int s : cells_) {
            const UnifiedCell& S = carrier_.cell(s);
            for (std::size_t k = 0; k < S.source.pencils.size(); ++k) {
                const int beam = sky_index_[static_cast<std::size_t>(s)][k];
                if (beam < 0) {
                    continue;
                }
                const SourcePencil& sp = S.source.pencils[k];
                const Vec3 toward = S.placement.to_world_direction(-1.0 * sp.axis);
                const bool dark = sp.strength.x <= 0 && sp.strength.y <= 0 && sp.strength.z <= 0;
                if (dark || !(toward[axis] * normal[axis] > 0)) {
                    continue;
                }
                const PatchState state =
                    patch_split_ > 0 ? patch_state(s, k, e, a, xw, key, stats) : PatchState::UNKNOWN;
                if (state != PatchState::LIT && state != PatchState::SHADOW) {
                    entered[static_cast<std::size_t>(beam / 64)] |= std::uint64_t(1) << (beam % 64);
                }
            }
        }
    }

    LightMaps::PatchState LightMaps::patch_state(int s, std::size_t k, int e, const Answer& a, Vec3 xw,
                                                 std::uint64_t key, ReadStats* stats) const {
        const auto& field = edges_[static_cast<std::size_t>(s)];
        if (k >= field.size() || field[k].empty()) {
            return PatchState::MIXED;
        }
        const UnifiedCell& E = carrier_.cell(e);
        if (!E.abilities.has(Ability::LENDS_TRIANGLES)) {
            return PatchState::MIXED;
        }
        const auto found = triangle_of_[static_cast<std::size_t>(e)].find(a.visibility.key);
        if (found == triangle_of_[static_cast<std::size_t>(e)].end()) {
            return PatchState::MIXED;
        }
        const LentTriangle& lt = E.abilities.triangles[static_cast<std::size_t>(found->second)];
        const Vec3 w0 = E.placement.to_world(lt.p[0]), w1 = E.placement.to_world(lt.p[1]),
                   w2 = E.placement.to_world(lt.p[2]);
        // The point's barycentric coordinates in the triangle, and the patch they fall in.
        const Vec3 e1 = w1 - w0, e2 = w2 - w0, d = xw - w0;
        const auto coords = triangle_coordinates(e1, e2, d);
        if (!coords || coords->x < 0 || coords->y < 0 || coords->x + coords->y > 1) {
            return PatchState::MIXED;
        }
        const Real b1 = coords->x, b2 = coords->y;
        const int n = patch_split_;
        const Real u = b1 * n, v = b2 * n;
        const int i = std::clamp(static_cast<int>(std::floor(u)), 0, n - 1);
        const int j = std::clamp(static_cast<int>(std::floor(v)), 0, n - 1);
        const bool down = (u - i) + (v - j) > 1.0;
        const std::uint32_t tile = static_cast<std::uint32_t>((i * n + j) * 2 + (down ? 1 : 0));
        const PatchKey pk{e, a.visibility.key, tile};
        std::atomic<std::uint8_t>* states = nullptr;
        {
            PatchShard& shard = shards_[PatchKeyHash{}(pk) % PATCH_SHARDS];
            std::lock_guard<std::mutex> lock(shard.mutex);
            auto it = shard.tiles.find(pk);
            if (it == shard.tiles.end()) {
                std::unique_ptr<std::atomic<std::uint8_t>[]> made(new std::atomic<std::uint8_t>[pencil_total_]);
                for (std::size_t q = 0; q < pencil_total_; ++q) {
                    made[q].store(0, std::memory_order_relaxed);
                }
                it = shard.tiles.emplace(pk, std::move(made)).first;
            }
            states = it->second.get();
        }
        const std::size_t g = pencil_base_[static_cast<std::size_t>(s)] + k;
        const std::uint8_t known = states[g].load(std::memory_order_relaxed);
        if (known != 0) {
            return static_cast<PatchState>(known);
        }
        // The probes: the patch's corners, edge middles and centre, in the barycentric lattice.
        // Up: (i, j), (i + 1, j), (i, j + 1). Down: (i + 1, j + 1), (i, j + 1), (i + 1, j).
        Real pu[3], pv[3];
        if (!down) {
            pu[0] = i;
            pv[0] = j;
            pu[1] = i + 1.0;
            pv[1] = j;
            pu[2] = i;
            pv[2] = j + 1.0;
        } else {
            pu[0] = i + 1.0;
            pv[0] = j + 1.0;
            pu[1] = i;
            pv[1] = j + 1.0;
            pu[2] = i + 1.0;
            pv[2] = j;
        }
        std::array<Vec3, 7> probes;
        {
            std::array<Vec3, 3> corner;
            for (int q = 0; q < 3; ++q) {
                corner[q] = w0 + (pu[q] / n) * e1 + (pv[q] / n) * e2;
            }
            probes[0] = corner[0];
            probes[1] = corner[1];
            probes[2] = corner[2];
            probes[3] = 0.5 * (corner[0] + corner[1]);
            probes[4] = 0.5 * (corner[1] + corner[2]);
            probes[5] = 0.5 * (corner[2] + corner[0]);
            probes[6] = (1.0 / 3.0) * (corner[0] + corner[1] + corner[2]);
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const SourcePencil& sp = carrier_.cell(s).source.pencils[k];
        const bool parallel = sp.shape == SourcePencil::Shape::PARALLEL;
        // ONE look-up, at the patch's centre (by the look-up and the ramp as a point is); the other
        // probes are read from the map's own cells (no look-up): the lattice cell of each probe holds
        // the same state against the plane of the receiver's triangle.
        PatchState state = PatchState::UNKNOWN;
        {
            PencilLookupCounts counts;
            const Colour t = visibility(s, k, e, a, probes[6], key, &counts, stats, true);
            stats->map_asked += counts.asked;
            stats->map_seen += counts.seen;
            stats->map_hidden += counts.hidden;
            stats->patch_unsure += counts.unsure;
            ++stats->patch_probes;
            state = counts.unsure > 0                          ? PatchState::MIXED
                    : (t.x == 1.0 && t.y == 1.0 && t.z == 1.0) ? PatchState::LIT
                    : (t.x == 0.0 && t.y == 0.0 && t.z == 0.0) ? PatchState::SHADOW
                                                               : PatchState::MIXED;
        }
        std::size_t vw = map.pencil.views.size();
        Real fi[7], fj[7], depth_max = 0.0;
        if (state != PatchState::MIXED) {
            const Vec3 normal = normalize(cross(e1, e2));
            for (int q = 6; q >= 0 && state != PatchState::MIXED; --q) {
                bool placed = false;
                for (std::size_t w = 0; w < map.pencil.views.size() && !placed; ++w) {
                    if (q < 6 && w != vw) {
                        continue;
                    }
                    const PencilView& pv = map.pencil.views[w];
                    Real a_, b_, depth;
                    if (parallel) {
                        const Vec3 foot = probes[q] - dot(probes[q] - pv.origin, pv.forward) * pv.forward - pv.origin;
                        a_ = dot(foot, pv.ax) / dot(pv.ax, pv.ax);
                        b_ = dot(foot, pv.ay) / dot(pv.ay, pv.ay);
                        depth = dot(probes[q] - pv.origin, pv.forward);
                    } else {
                        const Vec3 dd = probes[q] - pv.origin;
                        const Real f = dot(dd, pv.forward);
                        if (!(f > 0.0)) {
                            continue;
                        }
                        a_ = dot(dd, pv.ax) / (f * dot(pv.ax, pv.ax));
                        b_ = dot(dd, pv.ay) / (f * dot(pv.ay, pv.ay));
                        depth = length(dd);
                    }
                    if (!pv.in_face(a_, b_)) {
                        continue;
                    }
                    vw = w;
                    fi[q] = pv.index_i(a_);
                    fj[q] = pv.index_j(b_);
                    depth_max = std::max(depth_max, depth);
                    placed = true;
                    if (q < 6) {
                        // The probe's cell against the plane of the receiver's triangle: the same
                        // state as the centre's.
                        const int ci = std::clamp(static_cast<int>(std::floor(fi[q] + 0.5)), 0, pv.width - 1);
                        const int cj = std::clamp(static_cast<int>(std::floor(fj[q] + 0.5)), 0, pv.height - 1);
                        const Vec3 start = parallel ? pv.start(ci, cj) : pv.origin;
                        const Vec3 along = parallel ? pv.forward : pv.direction(ci, cj);
                        const Real across_normal = dot(along, normal);
                        if (std::abs(across_normal) < numerics().edge_normal_usable) {
                            state = PatchState::MIXED;
                            break;
                        }
                        const Real plane_depth = dot(w0 - start, normal) / across_normal;
                        const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(plane_depth));
                        const bool lit = map.at(w, ci, cj).distance >= plane_depth - tol;
                        if (lit != (state == PatchState::LIT)) {
                            state = PatchState::MIXED;
                        }
                    }
                }
                if (!placed) {
                    state = PatchState::MIXED;
                }
            }
        }
        if (state != PatchState::MIXED) {
            // No change of what the lines meet within the footprint, and beyond it the ramp's reach
            // and a cell and a half.
            const EdgeField& f = field[k][vw];
            const PencilView& pv = map.pencil.views[vw];
            Real ci = 0.0, cj = 0.0;
            for (int q = 0; q < 7; ++q) {
                ci += fi[q] / 7.0;
                cj += fj[q] / 7.0;
            }
            Real spread = 0.0;
            for (int q = 0; q < 7; ++q) {
                spread = std::max(spread, std::hypot(fi[q] - ci, fj[q] - cj));
            }
            const int ii = std::clamp(static_cast<int>(std::floor(ci + 0.5)), 0, f.width - 1);
            const int jj = std::clamp(static_cast<int>(std::floor(cj + 0.5)), 0, f.height - 1);
            const std::size_t at = static_cast<std::size_t>(jj) * f.width + ii;
            if (f.partner[at] >= 0) {
                const Real nearest =
                    std::sqrt(static_cast<Real>(f.dx[at]) * f.dx[at] + static_cast<Real>(f.dy[at]) * f.dy[at]);
                // The ramp's reach in cells: PARALLEL half the diagonal of the model square,
                // a point's cube half of the spacing's angle at the nearest
                // blocker seen in the change.
                Real reach;
                const Real cell_size = pv.step_a() * length(pv.ax);
                if (parallel) {
                    reach = std::sqrt(Real(2)) * Real(0.5) * depth_max * sp.width / cell_size;
                } else {
                    const int sx = std::clamp(ii + f.dx[at], 0, f.width - 1),
                              sy = std::clamp(jj + f.dy[at], 0, f.height - 1);
                    const Real blocker =
                        std::min(map.at(vw, sx, sy).distance,
                                 map.at(vw, f.partner[at] % f.width, f.partner[at] / f.width).distance);
                    reach =
                        std::isfinite(blocker) && blocker > 0.0 ? 0.5 * sp.spacing / blocker * 3.0 / cell_size : 0.0;
                }
                if (!(nearest > spread + 1.5 + reach)) {
                    state = PatchState::MIXED;
                }
            }
        }
        if (state == PatchState::UNKNOWN) {
            state = PatchState::MIXED;
        }
        states[g].store(static_cast<std::uint8_t>(state), std::memory_order_relaxed);
        return state;
    }

    // The edge of the map of pencil k of cell s as the point xw sees it (see EdgeProbe). The cells of
    // the view that holds the point are lit for it when what their line first meets is not nearer than
    // the point's plane (the receiver's, through the point with its normal; the point's own distance
    // where the plane is not usable), shadow when nearer. The edge is the boundary between a lit and
    // a shadow cell, half way between their centres: the nearest piece of it is found by rings from the
    // point's cell, the boundary's pieces near it are fitted by a straight line (the staircase of the
    // cells averages out), and the signed distance from the point to that line, in cells, is turned to
    // an angle at the point (the cell's angular size along the line's normal). The shadow cell next to
    // the nearest piece gives the blocker's distance d_b, AT THE EDGE; nothing of the point's own depth
    // or the receiver's enters the edge or the blocker, so both sides of an edge find the same one.
    LightMaps::EdgeProbe LightMaps::probe_edge(int s, std::size_t k, Vec3 xw, Vec3 normal) const {
        EdgeProbe out;
        const UnifiedCell& S = carrier_.cell(s);
        const SourcePencil& sp = S.source.pencils[k];
        const auto& fields = edges_[static_cast<std::size_t>(s)];
        if (k >= fields.size() || fields[k].empty() || !(sp.spacing > 0.0)) {
            return out;
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const Bin& bin = bins_[static_cast<std::size_t>(s)][k];
        const Numerics& num = numerics();
        const Real first = num.edge_first_order;
        const Real nearest_blocker = first * sp.spacing;
        if (!(nearest_blocker > 0.0)) {
            return out;
        }
        // The view that holds the point and its lattice coordinates.
        const std::size_t nv = map.pencil.views.size();
        std::size_t vw = nv;
        Real a = 0.0, b = 0.0;
        for (std::size_t q = 0; q < nv && vw == nv; ++q) {
            const PencilView& v = map.pencil.views[q];
            if (v.kind != PencilKind::PERSPECTIVE) {
                continue;
            }
            const Vec3 d = xw - v.origin;
            const Real f = dot(d, v.forward);
            if (!(f > 0.0)) {
                continue;
            }
            const Real qa = dot(d, v.ax) / (f * dot(v.ax, v.ax)), qb = dot(d, v.ay) / (f * dot(v.ay, v.ay));
            if (!v.in_face(qa, qb)) {
                continue;
            }
            const int i = static_cast<int>(std::floor(v.index_i(qa) + 0.5));
            const int j = static_cast<int>(std::floor(v.index_j(qb) + 0.5));
            if (i >= 0 && i < v.width && j >= 0 && j < v.height) {
                vw = q;
                a = qa;
                b = qb;
            }
        }
        if (vw == nv) {
            return out;
        }
        const PencilView& pv = map.pencil.views[vw];
        const EdgeField& f = fields[k][vw];
        const int w = pv.width, h = pv.height;
        const Real fi = pv.index_i(a), fj = pv.index_j(b);
        const int ci = std::clamp(static_cast<int>(std::floor(fi + 0.5)), 0, w - 1);
        const int cj = std::clamp(static_cast<int>(std::floor(fj + 0.5)), 0, h - 1);
        if (f.partner.empty() || f.partner[static_cast<std::size_t>(cj) * w + ci] < 0) {
            return out;
        }
        // The angular size of a step of the lattice in the direction (di, dj) of the index plane at the
        // point, and the unit vector of that angular displacement.
        const Vec3 direction = pv.forward + a * pv.ax + b * pv.ay;
        const Real direction_length = length(direction);
        const Vec3 unit = (1.0 / direction_length) * direction;
        const auto angular = [&](Real di, Real dj, Vec3* axis) -> Real {
            const Vec3 moved = (pv.step_a() * di) * pv.ax + (pv.step_b() * dj) * pv.ay;
            const Vec3 turned = moved - dot(moved, unit) * unit;
            const Real len = length(turned);
            if (axis != nullptr && len > 0.0) {
                *axis = (1.0 / len) * turned;
            }
            return len / direction_length;
        };
        const Real lambda_min = std::min(angular(1.0, 0.0, nullptr), angular(0.0, 1.0, nullptr));
        if (!(lambda_min > 0.0)) {
            return out;
        }
        // The half extent of the bin across (the farthest corner from its centre).
        const Vec3 centre = S.placement.to_world(sp.origin);
        Real extent = 0.5 * sp.spacing;
        if (bin.shaped) {
            extent = 0.0;
            for (const Vec3& vtx : bin.vertex) {
                extent = std::max(extent, length(vtx - centre));
            }
        }
        // The widest band any blocker the first-order law admits can have, in cells: a window of the
        // search. A change of any kind farther than it is no edge of this bin's.
        const int limit =
            std::min(static_cast<int>(std::ceil(extent / nearest_blocker / lambda_min)) + 2, std::max(w, h));
        const Real nearest = std::sqrt(static_cast<Real>(f.dx[static_cast<std::size_t>(cj) * w + ci]) *
                                           f.dx[static_cast<std::size_t>(cj) * w + ci] +
                                       static_cast<Real>(f.dy[static_cast<std::size_t>(cj) * w + ci]) *
                                           f.dy[static_cast<std::size_t>(cj) * w + ci]);
        if (nearest - 1.5 >= static_cast<Real>(limit)) {
            return out;
        }
        // Lit or shadow for the point.
        const Vec3 rel = xw - pv.origin;
        const Real depth_x = length(rel);
        const Real tol = numerics().edge_depth_tolerance * std::max<Real>(1.0, std::abs(depth_x));
        const Real rel_normal = dot(rel, normal);
        const auto plane_depth = [&](int x, int y) -> Real {
            const Real across_normal = dot(pv.direction(x, y), normal);
            return std::abs(across_normal) > num.edge_normal_usable ? rel_normal / across_normal : depth_x;
        };
        const auto lit_for = [&](int x, int y) { return map.at(vw, x, y).distance >= plane_depth(x, y) - tol; };
        // The nearest boundary piece: the pair of its lit and its shadow cell, and its nearest point.
        Real best = std::numeric_limits<Real>::infinity(), px = 0.0, py = 0.0;
        int lit_x = 0, lit_y = 0, dark_x = 0, dark_y = 0;
        for (int r = 0; r <= limit; ++r) {
            if (static_cast<Real>(r) - 1.5 > best) {
                break;
            }
            for (int oy = -r; oy <= r; ++oy) {
                const int y = cj + oy;
                if (y < 0 || y >= h) {
                    continue;
                }
                const bool edge_row = oy == -r || oy == r;
                for (int ox = -r; ox <= r; ox += (edge_row || r == 0) ? 1 : 2 * r) {
                    const int x = ci + ox;
                    if (x < 0 || x >= w) {
                        continue;
                    }
                    const bool here = lit_for(x, y);
                    for (int side = 0; side < 2; ++side) {
                        const int nx = x + (side == 0 ? 1 : 0), ny = y + (side == 1 ? 1 : 0);
                        if (nx >= w || ny >= h || lit_for(nx, ny) == here) {
                            continue;
                        }
                        // The nearest point of the boundary's piece (a unit segment half way between
                        // the two cells' centres) to the point (fi, fj).
                        const Real qx = side == 0 ? x + 0.5 : std::clamp<Real>(fi, x - 0.5, x + 0.5);
                        const Real qy = side == 0 ? std::clamp<Real>(fj, y - 0.5, y + 0.5) : y + 0.5;
                        const Real dist = std::hypot(fi - qx, fj - qy);
                        if (dist < best) {
                            best = dist;
                            px = qx;
                            py = qy;
                            lit_x = here ? x : nx;
                            lit_y = here ? y : ny;
                            dark_x = here ? nx : x;
                            dark_y = here ? ny : y;
                        }
                    }
                }
            }
        }
        if (!std::isfinite(best)) {
            return out;
        }
        // The straight line through the boundary pieces near the nearest one (total least squares of
        // their middles), its normal turned toward the lit cell; else the nearest piece's own axis.
        const Real axis_i = static_cast<Real>(lit_x - dark_x), axis_j = static_cast<Real>(lit_y - dark_y);
        Real ni = axis_i, nj = axis_j;
        Real across = (fi - 0.5 * (lit_x + dark_x)) * axis_i + (fj - 0.5 * (lit_y + dark_y)) * axis_j;
        {
            const int x_lo = std::max(0, static_cast<int>(std::floor(px - num.edge_fit_radius)) - 1);
            const int x_hi = std::min(w - 1, static_cast<int>(std::ceil(px + num.edge_fit_radius)) + 1);
            const int y_lo = std::max(0, static_cast<int>(std::floor(py - num.edge_fit_radius)) - 1);
            const int y_hi = std::min(h - 1, static_cast<int>(std::ceil(py + num.edge_fit_radius)) + 1);
            const auto each_piece = [&](const auto& visit) {
                for (int y = y_lo; y <= y_hi; ++y) {
                    for (int x = x_lo; x <= x_hi; ++x) {
                        const bool here = lit_for(x, y);
                        if (x + 1 < w && lit_for(x + 1, y) != here &&
                            std::hypot(x + 0.5 - px, static_cast<Real>(y) - py) <= num.edge_fit_radius) {
                            visit(x + 0.5, static_cast<Real>(y));
                        }
                        if (y + 1 < h && lit_for(x, y + 1) != here &&
                            std::hypot(static_cast<Real>(x) - px, y + 0.5 - py) <= num.edge_fit_radius) {
                            visit(static_cast<Real>(x), y + 0.5);
                        }
                    }
                }
            };
            long count = 0;
            Real sum_i = 0.0, sum_j = 0.0;
            each_piece([&](Real mi, Real mj) {
                ++count;
                sum_i += mi;
                sum_j += mj;
            });
            if (count >= 3) {
                const Real mean_i = sum_i / static_cast<Real>(count), mean_j = sum_j / static_cast<Real>(count);
                Real sii = 0.0, sij = 0.0, sjj = 0.0;
                each_piece([&](Real mi, Real mj) {
                    sii += (mi - mean_i) * (mi - mean_i);
                    sij += (mi - mean_i) * (mj - mean_j);
                    sjj += (mj - mean_j) * (mj - mean_j);
                });
                sii /= static_cast<Real>(count);
                sij /= static_cast<Real>(count);
                sjj /= static_cast<Real>(count);
                const Real spread = 0.5 * (sii + sjj) + std::hypot(0.5 * (sii - sjj), sij);
                const Real turn = 0.5 * std::atan2(2.0 * sij, sii - sjj);
                Real fit_i = -std::sin(turn), fit_j = std::cos(turn);
                const Real axis_length = std::hypot(axis_i, axis_j);
                if (dot(Vec2{fit_i, fit_j}, Vec2{axis_i, axis_j}) < 0.0) {
                    fit_i = -fit_i;
                    fit_j = -fit_j;
                }
                if (spread >= num.edge_fit_spread &&
                    dot(Vec2{fit_i, fit_j}, Vec2{axis_i, axis_j}) >= num.edge_fit_agree * axis_length) {
                    ni = fit_i;
                    nj = fit_j;
                    across = (fi - mean_i) * fit_i + (fj - mean_j) * fit_j;
                }
            }
        }
        // (the axis of a pair of neighbouring cells and the fitted normal are unit vectors)
        // THE EDGE'S IMAGE. The lattice index (i, j) goes to the angular displacement at the point by the
        // linear map J = [ja jb] (ja, jb the angular vectors of one step along i and along j, in the plane
        // across the point's direction). A tangent t of the edge in the index plane goes to J t; the
        // edge's NORMAL does not go to J n (a map that is not a similarity bends angles) but to the
        // inverse transpose, n' = J (J^T J)^{-1} n, the vector of the angular plane with J^T n' = n. Then
        //     n' . (J t) = (J^T n') . t = n . t = 0,
        // so n' is perpendicular to the image of the edge. The edge in the angular plane is the line
        // n' . phi = const; the signed distance of the point (phi = 0) from it is across / |n'| (the
        // distance across the lattice's cells, `across`, is n . (point - edge) in the index plane), and
        // the unit normal in the angular plane, lit side positive, is lit_ward = n' / |n'|. With J a
        // similarity of scale lambda, |n'| = 1 / lambda and this is across x lambda along J n.
        const Vec3 step_i = pv.step_a() * pv.ax, step_j = pv.step_b() * pv.ay;
        const Vec3 ja = (1.0 / direction_length) * (step_i - dot(step_i, unit) * unit);
        const Vec3 jb = (1.0 / direction_length) * (step_j - dot(step_j, unit) * unit);
        const Real g_aa = dot(ja, ja), g_ab = dot(ja, jb), g_bb = dot(jb, jb);
        const Real gram = g_aa * g_bb - g_ab * g_ab;
        const Real blocker = map.at(vw, dark_x, dark_y).distance;
        out.kind = EdgeProbe::Kind::UNDECIDED;
        if (!(gram > 0.0)) {
            return out;
        }
        const Vec3 image = (g_bb * ni - g_ab * nj) / gram * ja + (g_aa * nj - g_ab * ni) / gram * jb;
        const Real image_length = length(image);
        if (!(image_length > 0.0)) {
            return out;
        }
        const Vec3 lit_ward = (1.0 / image_length) * image;
        const Real lambda = 1.0 / image_length;
        if (!(lambda > 0.0) || !std::isfinite(blocker) || blocker < nearest_blocker || !(depth_x - blocker > tol)) {
            return out;
        }
        out.theta = across * lambda;  // across / |n'|
        out.lit_ward = lit_ward;
        out.blocker = blocker;
        out.kappa = 1.0 / blocker - 1.0 / depth_x;
        // THE BAND: the lamp point moved across the bin moves the edge by up to kappa x extent in angle.
        // Where the point is inside it, the cells along the normal through the point must change state
        // once (one edge); a second change within the band is a second edge (a slit, a thin blocker),
        // and a band that leaves the view is one the view cannot say.
        const Real band = out.kappa * extent / lambda;
        if (std::abs(across) < band + 1.0) {
            const int reach = std::min(static_cast<int>(std::ceil(band)) + 1, 2 * limit + 2);
            int changes = 0;
            bool before = false;
            for (int q = -reach; q <= reach; ++q) {
                const int x = static_cast<int>(std::floor(fi + q * ni + 0.5));
                const int y = static_cast<int>(std::floor(fj + q * nj + 0.5));
                if (x < 0 || x >= w || y < 0 || y >= h) {
                    return out;
                }
                const bool state = lit_for(x, y);
                if (q > -reach && state != before) {
                    ++changes;
                }
                before = state;
            }
            if (changes > 1) {
                return out;
            }
        }
        out.kind = EdgeProbe::Kind::EDGE;
        return out;
    }

    Colour LightMaps::centre_transmittance(int s, std::size_t q, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                           ReadStats* stats, BinWork& work) const {
        if (work.have[q]) {
            return work.t[q];
        }
        Colour t{};
        const PatchState state = patch_split_ > 0 ? patch_state(s, q, e, a, xw, key, stats) : PatchState::UNKNOWN;
        if (state == PatchState::LIT) {
            t = {1.0, 1.0, 1.0};
        } else if (state != PatchState::SHADOW) {
            PencilLookupCounts counts;
            t = visibility(s, q, e, a, xw, key, &counts, stats);
            add_lookup(stats, counts);
        }
        work.t[q] = t;
        work.have[q] = 1;
        return t;
    }

    // The m x m regular lines from the event's point to the bin's points (the centres of the m^2
    // congruent triangles of the bin's own edge subdivision, each the same area), each the general
    // path's transmittance of its segment as a connection takes it; the mean of them.
    Colour LightMaps::bin_lines(int s, std::size_t k, int e, Vec3 xw, std::uint64_t key, BinTally& tally) const {
        const Bin& bin = bins_[static_cast<std::size_t>(s)][k];
        if (!bin.shaped) {
            return {1.0, 1.0, 1.0};
        }
        const PencilMap& map = *maps_[static_cast<std::size_t>(s)][k];
        const int target_cell = map.origin_cell.empty() ? -1 : map.origin_cell.front();
        const int m = direct_.lines;
        const Vec3 e1 = bin.vertex[1] - bin.vertex[0], e2 = bin.vertex[2] - bin.vertex[0];
        Colour sum{};
        long count = 0;
        const auto send = [&](Real u, Real v) {
            const Vec3 target = bin.vertex[0] + (u / static_cast<Real>(m)) * e1 + (v / static_cast<Real>(m)) * e2;
            sum = sum + general_transmittance(carrier_, e, xw, target, target_cell, key);
            ++count;
        };
        for (int i = 0; i < m; ++i) {
            for (int j = 0; i + j < m; ++j) {
                send(i + 1.0 / 3.0, j + 1.0 / 3.0);
                if (i + j + 1 < m) {
                    send(i + 2.0 / 3.0, j + 2.0 / 3.0);
                }
            }
        }
        tally.lines += count;
        return (1.0 / static_cast<Real>(count)) * sum;
    }

    Colour LightMaps::bin_transmittance(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                        ReadStats* stats, BinWork& work, BinTally& tally) const {
        const Numerics& num = numerics();
        const UnifiedCell& S = carrier_.cell(s);
        const Bin& bin = bins_[static_cast<std::size_t>(s)][k];
        const Colour t0 = centre_transmittance(s, k, e, a, xw, key, stats, work);
        if (!is_hard(t0)) {
            return t0;
        }
        const bool seen0 = t0.x > 0.5;
        const Vec3 centre = S.placement.to_world(S.source.pencils[k].origin);
        const Vec3 normal = carrier_.cell(e).placement.to_world_direction(a.visibility.geometric_normal);
        // Whether a neighbouring bin's map disagrees with this one's about the point.
        const auto disagrees = [&]() {
            for (const int q : bin.neighbour) {
                if (q < 0) {
                    continue;
                }
                const Colour tq = centre_transmittance(s, static_cast<std::size_t>(q), e, a, xw, key, stats, work);
                if (is_hard(tq) && (tq.x > 0.5) != seen0) {
                    return true;
                }
            }
            return false;
        };
        // A bin resolved by lines, in every form alike (the form `lines` and the undecided bins of the
        // others): counted undecided, its lines counted, and cut when the share that arrives is
        // fractional. A bin with no triangle keeps its centre.
        const auto by_lines = [&]() -> Colour {
            if (!bin.shaped) {
                return t0;
            }
            ++tally.undecided;
            const Colour mean = bin_lines(s, k, e, xw, key, tally);
            if (mean.x > 0.0 && mean.x < 1.0) {
                ++tally.cut;
            }
            return mean;
        };
        const auto share = [&](Real v) -> Colour {
            v = std::clamp<Real>(v, 0.0, 1.0);
            if (v > 0.0 && v < 1.0) {
                ++tally.cut;
            }
            return {v, v, v};
        };
        switch (direct_.form) {
            case DirectForm::SHARE: {
                const EdgeProbe pr = probe_edge(s, k, xw, normal);
                if (pr.kind == EdgeProbe::Kind::NONE) {
                    return t0;
                }
                if (pr.kind == EdgeProbe::Kind::UNDECIDED) {
                    return by_lines();
                }
                // The shadow edge on the bin's plane is the line (y - y_k) . n = -theta / kappa, n the
                // unit normal of the edge's image in the angular plane across the point's direction
                // (probe_edge: the inverse transpose of the lattice's map, n' . (J t) = 0 for a tangent t
                // of the edge, theta = across / |n'|). The lamp point moved by delta changes the angle of
                // the point from the edge by kappa n . delta (the point's direction turns by delta / d_x,
                // the blocker's by delta / d_b). The bin sees the point where that angle is positive.
                if (bin.shaped) {
                    const Real offset = pr.theta / pr.kappa;
                    return share(positive_fraction(dot(bin.vertex[0] - centre, pr.lit_ward) + offset,
                                                   dot(bin.vertex[1] - centre, pr.lit_ward) + offset,
                                                   dot(bin.vertex[2] - centre, pr.lit_ward) + offset));
                }
                // A bin of which only the spacing is known: a band of that width across the edge.
                return share(0.5 + pr.theta / (pr.kappa * S.source.pencils[k].spacing));
            }
            case DirectForm::MARCH: {
                if (!bin.shaped || !disagrees()) {
                    return t0;
                }
                const EdgeProbe pk = probe_edge(s, k, xw, normal);
                if (pk.kind != EdgeProbe::Kind::EDGE) {
                    return by_lines();
                }
                // Each centre's signed distance: positive where its map sees the point.
                const auto signed_angle = [](const EdgeProbe& p, bool seen) {
                    return seen ? std::abs(p.theta) : -std::abs(p.theta);
                };
                const Real here = signed_angle(pk, seen0);
                // The frame of the lamp's plane at the bin.
                const Vec3 b1 = normalize(bin.vertex[1] - bin.vertex[0]);
                const Vec3 rest = bin.vertex[2] - bin.vertex[0];
                const Vec3 b2 = normalize(rest - dot(rest, b1) * b1);
                // The linear field of the centres: the slope through the bin's centre and its
                // neighbours' (least squares, least norm where the neighbours do not span the plane).
                // The model has two unknowns (the gradient): it is fitted only from at least two
                // neighbours whose differences span the plane; with fewer it is not determined (a
                // minimum-norm slope knows one projection of the gradient and cannot keep an arbitrary
                // straight edge): the bin is undecided and goes to lines.
                Real mxx = 0.0, mxy = 0.0, myy = 0.0, rx = 0.0, ry = 0.0;
                int used = 0;
                for (const int q : bin.neighbour) {
                    if (q < 0) {
                        continue;
                    }
                    const std::size_t qi = static_cast<std::size_t>(q);
                    const Colour tq = centre_transmittance(s, qi, e, a, xw, key, stats, work);
                    if (!is_hard(tq)) {
                        continue;
                    }
                    const bool seen_q = tq.x > 0.5;
                    const EdgeProbe pq = probe_edge(s, qi, xw, normal);
                    if (pq.kind != EdgeProbe::Kind::EDGE) {
                        if (seen_q != seen0) {
                            return by_lines();
                        }
                        continue;
                    }
                    const Vec3 r = S.placement.to_world(S.source.pencils[qi].origin) - centre;
                    const Real dx = dot(r, b1), dy = dot(r, b2), dv = signed_angle(pq, seen_q) - here;
                    mxx += dx * dx;
                    mxy += dx * dy;
                    myy += dy * dy;
                    rx += dx * dv;
                    ry += dy * dv;
                    ++used;
                }
                const Real trace = mxx + myy;
                const Real det = mxx * myy - mxy * mxy;
                if (used < 2 || !(trace > 0.0) || !(det > num.march_singular * trace * trace)) {
                    return by_lines();
                }
                const Real gx = (myy * rx - mxy * ry) / det;
                const Real gy = (mxx * ry - mxy * rx) / det;
                const auto field = [&](const Vec3& corner) {
                    const Vec3 d = corner - centre;
                    return here + gx * dot(d, b1) + gy * dot(d, b2);
                };
                return share(positive_fraction(field(bin.vertex[0]), field(bin.vertex[1]), field(bin.vertex[2])));
            }
            case DirectForm::LINES: {
                if (!bin.shaped || !disagrees()) {
                    return t0;
                }
                return by_lines();
            }
            case DirectForm::POINT:
            case DirectForm::RAMP:
                break;
        }
        return t0;
    }

    namespace {
        // A triangle gains at most one vertex per half-plane cut (furnace.md).
        int clip_bin(const Vec3* vertices, int count, Vec3 origin, Vec3 normal, Real offset, Vec3* out) {
            int n = 0;
            for (int i = 0; i < count; ++i) {
                const Vec3 p = vertices[i], q = vertices[(i + 1) % count];
                const Real a = dot(p - origin, normal) + offset, b = dot(q - origin, normal) + offset;
                if (a >= 0) {
                    out[n++] = p;
                }
                if ((a < 0 && b > 0) || (a > 0 && b < 0)) {
                    out[n++] = p + (a / (a - b)) * (q - p);
                }
            }
            return n;
        }

        using LitPolygon = std::vector<Vec3>;

        // Subtract the union of opaque shadows from the emitter bin (furnace.md).
        bool lit_pieces(const std::array<Vec3, 3>& bin, Vec3 x, const std::vector<std::array<Vec3, 3>>& support,
                        std::size_t budget, std::vector<LitPolygon>& pieces, ReadStats* stats,
                        const std::vector<SupportBox>& boxes) {
            // Publish only a complete subtraction. A rejected attempt must not
            // leave fragments for a later moment or uncertain-area split.
            pieces.clear();
            if (support.size() > budget) {
                return false;
            }
            // One triangular input per face sample across *all* piece visits.
            // Each input visits at most four planes, each adding at most one vertex.
            std::size_t vertices = 3 * budget;
            Vec3 lo = x, hi = x;
            for (Vec3 p : bin) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
            std::vector<LitPolygon> live;
            live.emplace_back(bin.begin(), bin.end());
            const Real round = numerics().gather_in_face;
            for (std::size_t next = 0; next < support.size() && !live.empty();) {
                // A strict gap implies the existing scalar gap for every member.
                // No sorting, no consumption of the clipping budget on box rejects.
                if (!boxes.empty() && next % RUN == 0) {
                    const auto& box = boxes[next / RUN];
                    if (stats) {
                        ++stats->box_tests;
                    }
                    if (box[1].x < lo.x || box[0].x > hi.x || box[1].y < lo.y || box[0].y > hi.y || box[1].z < lo.z ||
                        box[0].z > hi.z) {
                        const auto skip = std::min(RUN, support.size() - next);
                        if (stats) {
                            stats->box_skipped += skip;
                        }
                        next += skip;
                        continue;
                    }
                }
                const auto& t = support[next++];
                if (stats != nullptr) {
                    ++stats->support_triangles;
                }
                // Every possible connection lies in conv(x, bin). A strict
                // coordinate gap needs no plane arithmetic, even at grazing angles.
                const auto gap = [&](int j) {
                    return (t[0][j] < lo[j] && t[1][j] < lo[j] && t[2][j] < lo[j]) ||
                           (t[0][j] > hi[j] && t[1][j] > hi[j] && t[2][j] > hi[j]);
                };
                if (gap(0) || gap(1) || gap(2)) {
                    continue;
                }
                const Vec3 n = cross(t[1] - t[0], t[2] - t[0]);
                const Real h = dot(n, t[0] - x);
                const Real slack = round * length(n) * (length(t[0] - x) + length(t[1] - t[0]) + length(t[2] - t[0]));
                if (std::abs(h) <= slack) {
                    continue;
                }
                const Real sign = h > 0 ? 1 : -1;
                const Vec3 planes[] = {sign * n, sign * cross(t[0] - x, t[1] - x), sign * cross(t[1] - x, t[2] - x),
                                       sign * cross(t[2] - x, t[0] - x)};
                bool outside = false;
                for (int i = 0; i < 4; ++i) {
                    const Vec3 origin = i == 0 ? t[0] : x;
                    if (std::none_of(bin.begin(), bin.end(),
                                     [&](Vec3 y) { return dot(y - origin, planes[i]) > (i == 0 ? slack : Real(0)); })) {
                        outside = true;
                        break;
                    }
                }
                if (outside) {
                    continue;
                }
                std::vector<LitPolygon> remaining;
                for (auto& piece : live) {
                    if (piece.size() > vertices) {
                        return false;
                    }
                    vertices -= piece.size();
                    // A later cone plane can exclude this entire convex piece.
                    // Check before splitting it at an earlier, irrelevant plane.
                    bool apart = false;
                    for (int i = 1; i < 4 && !apart; ++i) {
                        apart =
                            std::all_of(piece.begin(), piece.end(), [&](Vec3 p) { return dot(p - x, planes[i]) < 0; });
                    }
                    if (apart) {
                        remaining.push_back(std::move(piece));
                        if (remaining.size() > budget) {
                            return false;
                        }
                        continue;
                    }
                    for (int i = 0; i < 4 && piece.size() >= 3; ++i) {
                        const Vec3 origin = i == 0 ? t[0] : x;
                        const int count = static_cast<int>(piece.size());
                        bool negative = false, positive = false;
                        for (Vec3 p : piece) {
                            const Real d = dot(p - origin, planes[i]);
                            negative = negative || d < 0;
                            positive = positive || d > 0;
                        }
                        if (!positive) {
                            remaining.push_back(std::move(piece));
                            if (remaining.size() > budget) {
                                return false;
                            }
                            break;
                        }
                        if (!negative) {
                            continue;
                        }
                        if (stats != nullptr) {
                            stats->shadow_clip_edges += 2LL * count;
                        }
                        LitPolygon lit(2 * count), inside(2 * count);
                        lit.resize(clip_bin(piece.data(), count, origin, -1 * planes[i], 0, lit.data()));
                        inside.resize(clip_bin(piece.data(), count, origin, planes[i], 0, inside.data()));
                        if (lit.size() >= 3) {
                            remaining.push_back(std::move(lit));
                            if (remaining.size() > budget) {
                                return false;
                            }
                        }
                        piece.swap(inside);
                    }
                }
                live.swap(remaining);
            }
            pieces.swap(live);
            return true;
        }

        // First solid-angle moment of the visible bin on one side of the tangent plane.
        Vec3 bin_moment(const Vec3* visible, int count, Vec3 x, Vec3 normal) {
            // Clip in the receiver frame so world-space rounding cannot
            // erase a horizon intersection's offset before integration.
            Vec3 relative[4], poly[5];
            for (int i = 0; i < count; ++i) {
                relative[i] = visible[i] - x;
            }
            const int n = clip_bin(relative, count, {}, normal, 0, poly);
            if (n < 3) {
                return {};
            }
            Vec3 m{};
            for (int i = 0; i < n; ++i) {
                const Vec3 p = poly[i], q = poly[(i + 1) % n];
                const Vec3 axis = cross(p, q);
                const Real size = length(axis);
                if (size > 0) {
                    m = m + (0.5 * std::atan2(size, dot(p, q)) / size) * axis;
                }
            }
            return dot(m, poly[0]) < 0 ? -1 * m : m;
        }

        using Triangle3 = std::array<Vec3, 3>;
        struct AreaPartition {
            struct Fan {
                Triangle3 vertices;
                Real end;
            };
            std::vector<Fan> fan;
            Real area = 0;  // twice physical area until normalized by the bin
            const Triangle3& choose(Real u) const {
                for (const auto& t : fan) {
                    if (u * area < t.end) {
                        return t.vertices;
                    }
                }
                return fan.back().vertices;
            }
        };

        // The ball contains all vertices of the one omitted cell. It need not
        // be solid. A tangent plane through x certifies only the outside;
        // everything on the ball side remains a general visibility query.
        bool split_support(const Triangle3& bin, Vec3 x, Vec3 centre, Real radius,
                           const std::vector<LitPolygon>& pieces, std::size_t budget, AreaPartition& clear,
                           AreaPartition& rest, ReadStats* stats) {
            const Vec3 c = centre - x;
            const Real d = length(c);
            const Real scale = std::max({d, length(bin[0] - x), length(bin[1] - x), length(bin[2] - x)});
            // Include world endpoint rounding in the gap; otherwise a clear
            // interior sample can cross the tangent after x + delta rounds.
            const Real slack = numerics().gather_in_face * (scale + length(x));
            const Real enlarged = radius + 2 * slack;
            if (!(d > enlarged && slack > 0)) {
                return false;
            }
            const Vec3 axis = (1 / d) * c;
            const Vec3 middle = (Real(1) / 3) * ((bin[0] - x) + (bin[1] - x) + (bin[2] - x));
            const Vec3 ortho = middle - dot(middle, axis) * axis;
            const Real ratio = enlarged / d;
            if (!(length(ortho) > slack && ratio < 1)) {
                return false;
            }
            const Vec3 normal = std::sqrt(1 - ratio * ratio) * normalize(ortho) - ratio * axis;
            if (!(dot(c, normal) + (radius + slack) * length(normal) < 0)) {
                return false;
            }
            const Vec3 face = cross(bin[1] - bin[0], bin[2] - bin[0]);
            const Real full = length(face);
            // Do not change the proposal if a world-space visibility endpoint
            // cannot resolve even the shortest bin altitude. Clip relative to x.
            const Real span = std::max({length(bin[1] - bin[0]), length(bin[2] - bin[0]), length(bin[2] - bin[1])});
            const Real precision = std::sqrt(std::numeric_limits<Real>::epsilon());
            if (!(span > 0 && std::isnormal(dot(face, face)) && full / span > precision * std::max(scale, length(x)) &&
                  std::abs(dot(face, bin[0] - x)) > full * slack)) {
                return false;
            }
            for (const auto& p : pieces) {
                LitPolygon relative;
                relative.reserve(p.size());
                for (Vec3 y : p) {
                    relative.push_back(y - x);
                }
                if (stats) {
                    stats->shadow_clip_edges += 2LL * p.size();
                }
                for (int side = 0; side < 2; ++side) {
                    auto& part = side == 0 ? clear : rest;
                    LitPolygon clipped(2 * p.size());
                    const int n = clip_bin(relative.data(), static_cast<int>(p.size()), {},
                                           side == 0 ? normal : -1 * normal, 0, clipped.data());
                    for (int i = 2; i < n; ++i) {
                        const Triangle3 tri{clipped[0], clipped[i - 1], clipped[i]};
                        const Vec3 cross_area = cross(tri[1] - tri[0], tri[2] - tri[0]);
                        const Real a = length(cross_area);
                        if (!(std::isnormal(dot(cross_area, cross_area)) &&
                              a > std::numeric_limits<Real>::epsilon() * full) ||
                            budget == 0) {
                            return false;
                        }
                        if (side == 0) {
                            for (Vec3 y : tri) {
                                if (!(dot(y - c, normal) > (radius + slack) * length(normal))) {
                                    return false;
                                }
                            }
                        }
                        --budget;
                        part.area += a;
                        part.fan.push_back({tri, part.area});
                    }
                }
            }
            if (!(clear.area > 0 && rest.area > 0 &&
                  clear.area + rest.area <= (1 + numerics().gather_in_face) * full)) {
                return false;
            }
            clear.area /= full;
            rest.area /= full;
            for (auto* part : {&clear, &rest}) {
                for (auto& t : part->fan) {
                    t.end /= full;
                }
            }
            return true;
        }

        // For a Lambert pair the density of the unoccluded contribution on the plane is
        // proportional to (n . direction)+ / distance^3. Its integral in projected solid
        // angle is n . moment. Sample that same measure on the surviving polygons; only
        // transmission remains random. Constant transmission then has zero variance.
        struct ProjectedDraw {
            Vec3 point;
            Real measure;
            Real clear;
        };

        // Clip only against planes with a strict gap to the omitted cell. The remaining
        // cone is an outer bound (the ball need not be solid). Use the emitter normal to
        // orient it, independently of the triangle diagonal. Invalid planes do nothing.
        std::vector<Vec3> cone_planes(Vec3 c, Real radius, Real slack, Vec3 axis) {
            const Real d = length(c);
            const Real enlarged = radius + 2 * slack;
            if (!(d > enlarged && slack > 0)) {
                return {};
            }
            const Vec3 unit = (1 / d) * c;
            const Vec3 across = cross(unit, axis);
            if (!(length(across) > 0)) {
                return {};
            }
            const Vec3 u = normalize(across), v = cross(unit, u);
            const Real sine = enlarged / d;
            std::vector<Vec3> planes;
            // The two axes of the projected cross section and their bisectors.
            for (const Vec3 a : {u, v, u + v, u - v}) {
                for (const Real sign : {Real(-1), Real(1)}) {
                    const Vec3 n = (sign * std::sqrt(1 - sine * sine)) * normalize(a) - sine * unit;
                    if (dot(c, n) + (radius + slack) * length(n) < 0) {
                        planes.push_back(n);
                    }
                }
            }
            return planes;
        }

        // A single uniform grid cannot select every positive sliver. Compare successive
        // blocks of the binary expansion only when the current block straddles p.
        bool projected_pick(Real p, std::uint64_t seed, int s, std::size_t k, std::uint64_t purpose) {
            constexpr int bits = std::numeric_limits<Real>::digits;
            while (p > 0) {
                const Real u = keyed_uniform(seed, s, k, purpose);
                if (u >= p) {
                    return false;
                }
                p = std::ldexp(p - u, bits);
                if (p >= 1) {
                    return true;
                }
                seed = mix64(seed);
            }
            return false;
        }

        std::optional<ProjectedDraw> projected_draw(const std::vector<LitPolygon>& pieces, Vec3 x, Vec3 normal,
                                                    Vec3 geometric, Vec3 axis, std::uint64_t key, int s, std::size_t k,
                                                    std::size_t budget, ReadStats* stats,
                                                    const std::vector<Vec3>& planes) {
            AreaPartition domain;
            Vec3 whole{}, moment{};
            Real height = std::numeric_limits<Real>::max();
            LitPolygon live, next;
            for (const auto& piece : pieces) {
                live.clear();
                for (Vec3 p : piece) {
                    live.push_back(p - x);
                }
                const auto keep_positive = [&](Vec3 plane) {
                    next.resize(2 * live.size());
                    if (stats) {
                        stats->shadow_clip_edges += live.size();
                    }
                    next.resize(clip_bin(live.data(), static_cast<int>(live.size()), {}, plane, 0, next.data()));
                    live.swap(next);
                };
                // Clip the domain itself, not just its moment. Both the clear complement
                // and the sampled fan must obey the diffuse point's two hemispheres.
                keep_positive(normal);
                if (geometric.x != normal.x || geometric.y != normal.y || geometric.z != normal.z) {
                    keep_positive(geometric);
                }
                if (live.size() < 3) {
                    continue;
                }
                for (std::size_t j = 2; j < live.size(); ++j) {
                    const Triangle3 tri{live[0], live[j - 1], live[j]};
                    whole = whole + bin_moment(tri.data(), 3, {}, normal);
                }
                for (Vec3 plane : planes) {
                    if (live.size() < 3) {
                        break;
                    }
                    keep_positive(-1 * plane);
                }
                for (std::size_t j = 2; j < live.size(); ++j) {
                    const Triangle3 tri{live[0], live[j - 1], live[j]};
                    const Vec3 a = cross(tri[1] - tri[0], tri[2] - tri[0]);
                    const Real area = std::hypot(a.x, a.y, a.z);
                    if (!std::isnormal(area)) {
                        const auto same = [](Vec3 p, Vec3 q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
                        if (same(tri[0], tri[1]) || same(tri[1], tri[2]) || same(tri[2], tri[0])) {
                            continue;
                        }
                        return std::nullopt;
                    }
                    domain.fan.push_back({tri, area});
                    moment = moment + bin_moment(tri.data(), 3, {}, normal);
                    for (Vec3 v : tri) {
                        height = std::min(height, -dot(axis, v));
                    }
                }
            }
            const Real measure = dot(normal, moment), full = dot(normal, whole);
            if (!(full > 0 && std::isfinite(full))) {
                return std::nullopt;
            }
            if (domain.fan.empty()) {
                return std::nullopt;
            }
            if (!(std::isnormal(measure) && measure > 0 && height > 0 && full >= measure)) {
                return std::nullopt;
            }
            // Reservoir probabilities: introduce smaller fans last so that their
            // probability, not one minus their probability, is represented explicitly.
            std::sort(domain.fan.begin(), domain.fan.end(), [](const auto& a, const auto& b) { return a.end > b.end; });
            for (auto& fan : domain.fan) {
                domain.area += fan.end;
                fan.end /= domain.area;
                if (!(fan.end > 0)) {
                    return std::nullopt;
                }
            }
            // The distance to the emitter plane bounds every distance from below.
            // Each attempt draws the whole domain anew. On exhaustion use the existing
            // independent full-support estimator, never a zero or the last rejected point.
            constexpr std::uint64_t tag = 0x50524f4a00000000ULL;
            for (std::size_t j = 0; j < budget; ++j) {
                const auto offset = tag + 4 * j;
                std::size_t index = domain.fan.size() - 1;
                const auto seed = mix64(key ^ offset);
                while (index > 0 && !projected_pick(domain.fan[index].end, seed, s, k, index)) {
                    --index;
                }
                const auto& t = domain.fan[index].vertices;
                const Real u = std::sqrt(keyed_uniform(key, s, k, offset + 1));
                const Real v = keyed_uniform(key, s, k, offset + 2);
                const Vec3 delta = (1 - u) * t[0] + (u * (1 - v)) * t[1] + (u * v) * t[2];
                const Real r = length(delta);
                const Real ratio = height / r;
                const Real accept = (dot(normal, delta) / r) * ratio * ratio * ratio;
                if (stats) {
                    ++stats->area_proposals;
                }
                const Vec3 point = x + delta;
                const Vec3 ray = point - x;
                if (dot(geometric, delta) > 0 && dot(normal, ray) > 0 && dot(geometric, ray) > 0 &&
                    dot(axis, ray) < 0 && projected_pick(accept, key, s, k, offset + 3)) {
                    if (stats) {
                        ++stats->area_accepted;
                    }
                    return ProjectedDraw{point, measure, full - measure};
                }
            }
            return std::nullopt;
        }

        // A rounded zero is not a half-space certificate. Require strict separation
        // at all vertices before dropping an emitter or one side of the receiver.
        bool wholly_positive(const Triangle3& vertices, Vec3 x, Vec3 axis) {
            return std::all_of(vertices.begin(), vertices.end(), [&](Vec3 v) {
                const Real scale = (length(v) + length(x)) * length(axis);
                return dot(axis, v - x) > 32 * std::numeric_limits<Real>::epsilon() * scale &&
                       scale >= std::numeric_limits<Real>::min();
            });
        }

        using read2::area_base;
        using read2::area_point;
        using read2::AreaBase;
    }  // namespace

    // Every shadow segment is inside conv(x, bin). Reject an enclosing ball only on a
    // strict separating axis; failure to prove separation returns to the original map.
    bool LightMaps::separated(const std::array<Vec3, 3>& bin, Vec3 x, ReadStats* stats) const {
        for (const auto& b : excluded_) {
            if (stats) {
                ++stats->support_bounds;
            }
            const Vec3 c = b.centre;
            const Real scale =
                b.radius + std::max({length(c - x), length(c - bin[0]), length(c - bin[1]), length(c - bin[2])});
            const Real radius = b.radius + numerics().gather_in_face * scale;
            const auto apart = [&](Vec3 axis) {
                // A triple-cross axis can have a subnormal squared norm even
                // while its projections are nonzero. Never certify in that case.
                const Real axis2 = dot(axis, axis);
                if (!std::isnormal(axis2)) {
                    return false;
                }
                const Real r = radius * std::sqrt(axis2);
                if (!std::isnormal(r)) {
                    return false;
                }
                if (dot(x - c, axis) < 0) {
                    axis = -1 * axis;
                }
                return dot(x - c, axis) > r && dot(bin[0] - c, axis) > r && dot(bin[1] - c, axis) > r &&
                       dot(bin[2] - c, axis) > r;
            };
            bool ok = apart(x - c) || apart(cross(bin[1] - bin[0], bin[2] - bin[0]));
            for (int j = 0; j < 3 && !ok; ++j) {
                const Vec3 edge = bin[j] - x;
                ok = apart(cross(edge, bin[(j + 1) % 3] - x)) || apart(cross(edge, cross(c - x, edge)));
            }
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    Colour LightMaps::direct(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, ReadStats* stats,
                             const SkyEvent* sky) const {
        const UnifiedCell& E = carrier_.cell(e);
        Colour total{};
        if (!E.rays.kernel) {
            return total;
        }
        // One event took the sources' emission term by the maps (counted here, wherever the event is: a camera's, a
        // reader's, a fragment's, a box's).
        if (stats != nullptr) {
            stats->arrival_map += 1;
        }
        const bool formed =
            direct_.form == DirectForm::SHARE || direct_.form == DirectForm::MARCH || direct_.form == DirectForm::LINES;
        BinTally tally;
        // The mean of the draws of a clipped bin's term (the key `dq`): the first with the event's key, each other
        // with a key of its own, so that the draws are independent; one draw is the term as it always was.
        const auto averaged = [&](const auto& draw) -> Colour {
            Colour sum = draw(key);
            for (int j = 1; j < direct_.queries; ++j) {
                sum = sum + draw(mix64(key ^ (0x445241570000ULL + static_cast<std::uint64_t>(j))));
            }
            return direct_.queries == 1 ? sum : (Real(1) / static_cast<Real>(direct_.queries)) * sum;
        };
        // What the beams of this event share of the receiver's opaque triangles (7.2, local shadows).
        EventShadows shadows;
        for (const int s : cells_) {
            const UnifiedCell& S = carrier_.cell(s);
            BinWork work;
            if (formed) {
                work.t.assign(S.source.pencils.size(), Colour{});
                work.have.assign(S.source.pencils.size(), 0);
            }
            for (std::size_t k = 0; k < S.source.pencils.size(); ++k) {
                const SourcePencil& sp = S.source.pencils[k];
                const auto& bin = bins_[static_cast<std::size_t>(s)][k];
                const bool finite = bin.shaped && sp.shape == SourcePencil::Shape::HEMISPHERE;
                const bool recover = finite && edge_ramp_ && direct_.form == DirectForm::RAMP;
                const Vec3 xl = S.placement.to_local(xw);
                Vec3 target;
                Colour radiance{};
                if (sp.shape == SourcePencil::Shape::PARALLEL) {
                    // The point beyond the scene's sphere along the direction the light comes
                    // from; the radiance the irradiance on a surface across the lines.
                    const Vec3 look = -1.0 * sp.axis;
                    target = xl + (2.0 * sp.radius + length(xl - sp.centre)) * look;
                    radiance = sp.strength;
                } else {
                    const Vec3 d = sp.origin - xl;
                    const Real r2 = dot(d, d);
                    if (!(r2 > 0.0) && !recover) {
                        continue;
                    }
                    Real law = 1.0;
                    if (sp.shape == SourcePencil::Shape::CONE && sp.law) {
                        law = sp.law(dot(sp.axis, (-1.0 / std::sqrt(r2)) * d));
                    } else if (sp.shape == SourcePencil::Shape::HEMISPHERE && r2 > 0) {
                        // The hemisphere about the axis to the horizon: nothing behind it.
                        const Real cosine = dot(sp.axis, (-1.0 / std::sqrt(r2)) * d);
                        law = cosine > 0.0 ? (sp.law ? sp.law(cosine) : cosine) : Real(0.0);
                    }
                    target = sp.origin;
                    radiance = r2 > 0 ? (law / r2) * sp.strength : Colour{};
                }
                const bool dark = radiance.x <= 0 && radiance.y <= 0 && radiance.z <= 0;
                if (dark) {
                    // The hemisphere is a contract; a zero of its angular law is not.
                    if (!recover || wholly_positive(bin.vertex, xw, S.placement.to_world_direction(sp.axis))) {
                        continue;
                    }
                }
                const Vec3 pw = S.placement.to_world(target);
                std::vector<LitPolygon> pieces;
                const auto& face = maps_[static_cast<std::size_t>(s)][k]->pencil.views.front();
                const std::size_t budget = static_cast<std::size_t>(face.width) * face.height;
                const bool clipped = finite && complete_support_ && edge_ramp_ && direct_.form == DirectForm::RAMP &&
                                     opaque_support_.size() + excluded_.size() <= budget &&
                                     lit_pieces(bin.vertex, xw, opaque_support_, budget, pieces, stats, support_boxes_);
                // Only the surviving convex polygons can see an omitted cell.
                // A rejected fragment invalidates the whole certificate; never
                // mix a partial moment with the original full-bin fallback.
                bool resolved = clipped;
                if (clipped && !pieces.empty() && !separated(bin.vertex, xw, stats)) {
                    std::size_t work = budget;
                    for (const auto& piece : pieces) {
                        for (std::size_t j = 2; j < piece.size(); ++j) {
                            if (excluded_.size() > work || !separated({piece[0], piece[j - 1], piece[j]}, xw, stats)) {
                                resolved = false;
                                break;
                            }
                            work -= excluded_.size();
                        }
                        if (!resolved) {
                            break;
                        }
                    }
                }
                if (stats && finite && edge_ramp_ && direct_.form == DirectForm::RAMP) {
                    ++stats->support_requests;
                    stats->support_success += resolved;
                }
                if (resolved && pieces.empty()) {
                    continue;
                }
                // Keep the moment of every nonzero side/channel. Only its complement
                // needs a sample; a response on the opposite side proves nothing.
                Colour missing[2]{};
                bool needs_draw = false;
                const Vec3 horizon = E.placement.to_world_direction(a.visibility.shading_normal);
                const auto integrate = [&](const Vec3* visible, int count) {
                    Colour integral{};
                    missing[0] = missing[1] = {};
                    needs_draw = false;
                    const auto& v = bin.vertex;
                    const Real area = 0.5 * length(cross(v[1] - v[0], v[2] - v[0]));
                    const Vec3 axis = S.placement.to_world_direction(sp.axis);
                    const Vec3 normal = E.placement.to_world_direction(a.visibility.shading_normal);
                    if (!(area > 0)) {
                        throw std::invalid_argument("LightMaps: degenerate finite emitter bin");
                    }
                    const int sides = length(normal) > 0 ? 2 : 1;
                    for (int side = 0; side < sides; ++side) {
                        const Vec3 ns = side == 0 ? normal : -1 * normal;
                        Vec3 m{};
                        if (resolved) {
                            for (const LitPolygon& piece : pieces) {
                                for (std::size_t j = 2; j < piece.size(); ++j) {
                                    const Vec3 tri[] = {piece[0], piece[j - 1], piece[j]};
                                    m = m + bin_moment(tri, 3, xw, ns);
                                }
                            }
                        } else {
                            m = bin_moment(visible, count, xw, ns);
                        }
                        const Real measure = length(m);
                        Colour part{};
                        if (measure > 0 && !dark) {
                            const Vec3 d = (1 / measure) * m;
                            const Real cosine = -dot(axis, d);
                            if (cosine > 0) {
                                const Real law = sp.law ? sp.law(cosine) / cosine : Real(1);
                                const Toward toward{false, E.placement.to_local_direction(d)};
                                part = (measure * law / area) * sp.strength * E.rays.kernel(a.handle, toward).value;
                                integral = integral + part;
                            }
                        }
                        if (!recover || (part.x != 0 && part.y != 0 && part.z != 0)) {
                            continue;
                        }
                        if (sides == 2 && wholly_positive(v, xw, -1 * ns)) {
                            continue;
                        }
                        Colour rho{1, 1, 1};
                        if (E.abilities.has(Ability::ANALYTIC_KERNEL) && E.abilities.albedo) {
                            rho = E.abilities.albedo(a.handle);
                        }
                        const auto absent = [&](int ch) -> Real {
                            return part[ch] == 0 && sp.strength[ch] != 0 && weight[ch] != 0 && rho[ch] != 0;
                        };
                        missing[side] = {absent(0), absent(1), absent(2)};
                        const auto mask = missing[side];
                        needs_draw = needs_draw || mask.x != 0 || mask.y != 0 || mask.z != 0;
                    }
                    return integral;
                };
                const auto sample = [&](const Triangle3& triangle, Vec3 origin, Real share, std::uint64_t seed,
                                        bool query) -> Colour {
#ifdef BOLT_READ2_RESIDENT
                    // Only the full, unresolved bin has one keyed cosine draw
                    // with unit share and no analytic complement to mix in.
                    if (read2::capture && read2::capture->event && query && direct_.queries == 1 && recover &&
                        !clipped && !resolved && !sp.law && share == 1) {
                        auto& lane = *read2::capture;
                        const auto& map = *maps_[s][k];
                        const int target_cell = map.origin_cell.empty() ? -1 : map.origin_cell.front();
                        lane.pairs.push_back({xw,
                                              {triangle[0], triangle[1]},
                                              total,
                                              {triangle[2], sp.strength},
                                              seed,
                                              e,
                                              target_cell,
                                              s,
                                              int(k),
                                              -1 - lane.pixel,
                                              0,
                                              S.placement.to_world_direction(sp.axis)});
                        if (stats) {
                            stats->area_proposals += 2;
                            ++stats->area_accepted;
                        }
                        ++tally.lines;
                        total = {};
                        return {};
                    }
#endif
                    const Triangle3 v{triangle[0] - origin, triangle[1] - origin, triangle[2] - origin};
                    const AreaBase base = area_base(v);
                    const Vec3 axis = S.placement.to_world_direction(sp.axis);
                    // A pair is the smallest choice that lets the actual kernel
                    // steer a single visibility query. Tags separate all draws.
                    constexpr std::uint64_t tag = 0x4152454100ULL;
                    Colour values[2]{};
                    Vec3 points[2];
                    for (int i = 0; i < 2; ++i) {
                        const auto at = tag + 3 * i;
                        const auto draw =
                            area_point(v, base, keyed_uniform(seed, s, k, at), keyed_uniform(seed, s, k, at + 1),
                                       keyed_uniform(seed, s, k, at + 2));
                        const Vec3 y = xw + draw.delta;
                        points[i] = y;
                        const Vec3 delta = y - xw;
                        const Real r2 = dot(delta, delta);
                        if (!(r2 > 0)) {
                            continue;
                        }
                        const Real cosine = -dot(axis, (1 / std::sqrt(r2)) * delta);
                        if (!(cosine > 0)) {
                            continue;
                        }
                        const Colour mask = resolved ? missing[dot(horizon, delta) < 0 ? 1 : 0] : Colour{1, 1, 1};
                        const Real law = sp.law ? sp.law(cosine) : cosine;
                        const Toward toward{true, E.placement.to_local(y)};
                        values[i] = (share * law / r2 / draw.relative_pdf) * (mask * sp.strength) *
                                    E.rays.kernel(a.handle, toward).value;
                    }
                    if (stats) {
                        stats->area_proposals += 2;
                        ++stats->area_accepted;  // one output per pair, including a zero pair
                    }
                    if (!query) {
                        return Real(0.5) * values[0] + Real(0.5) * values[1];
                    }
                    // Conditional on the pair, probabilities proportional to
                    // |weight * value| minimize the RGB second-moment bound for
                    // transmission in [0,1]. Divide by twice the probability:
                    // expectation is the mean of the two transmitted values.
                    const auto score = [&](Colour value) {
                        const Colour z = weight * value;
                        return std::hypot(z.x, z.y, z.z);
                    };
                    const Real first = score(values[0]), second = score(values[1]);
                    if (first == 0 && second == 0) {
                        return {};
                    }
                    const int small = first < second ? 0 : 1;
                    const Real ratio = std::min(first, second) / std::max(first, second);
                    // The key has a discrete uniform grid. Round the smaller
                    // probability up to whole grid points, and use that same
                    // probability in the denominator even for tiny lobes.
                    const Real step = std::numeric_limits<Real>::epsilon() / 2;
                    const Real p = std::ceil((ratio / (1 + ratio)) / step) * step;
                    const int chosen = keyed_uniform(seed, s, k, tag + 6) < p ? small : 1 - small;
                    const Real probability = chosen == small ? p : 1 - p;
                    const auto& map = *maps_[static_cast<std::size_t>(s)][k];
                    const int target_cell = map.origin_cell.empty() ? -1 : map.origin_cell.front();
                    ++tally.lines;
#ifdef BOLT_CUDA_READ
                    if (read2::capture && direct_.queries == 1 && recover && !clipped && !resolved) {
                        read2::capture->pairs.push_back({xw,
                                                         {points[0], points[1]},
                                                         total,
                                                         {values[0], values[1]},
                                                         seed,
                                                         e,
                                                         target_cell,
                                                         s,
                                                         int(k),
                                                         small,
                                                         p});
                        total = {};
                        return {};
                    }
#endif
                    const Colour trans = general_transmittance(carrier_, e, xw, points[chosen], target_cell, seed);
                    return (Real(0.5) / probability) * values[chosen] * trans;
                };
                if (recover && !resolved) {
                    // A centre ray (or patch of such rays) does not certify a finite
                    // light bin. Integrate the unproven support with real connections.
                    ++tally.summed;
                    ++tally.undecided;
                    if (stats) {
                        ++stats->area_draws;
                    }
                    const auto clipped_draw = [&](std::uint64_t key) -> Colour {
                        // This certificate and the default cosine pencil are both required:
                        // an arbitrary BSDF or angular emission law need not have this moment.
                        if (clipped && excluded_.size() == 1 && !sp.law &&
                            E.abilities.has(Ability::DIFFUSE_SURFACE_POINT) && E.abilities.diffuse_point) {
                            const auto diffuse = E.abilities.diffuse_point(a.handle);
                            const Vec3 axis = S.placement.to_world_direction(sp.axis);
                            const auto& v = bin.vertex;
                            if (diffuse && wholly_positive(v, xw, -1 * axis)) {
                                const Vec3 n = E.placement.to_world_direction(diffuse->law_normal);
                                const auto& ball = excluded_.front();
                                const Vec3 d = ball.centre - xw;
                                const Real scale =
                                    std::max({length(d), length(v[0] - xw), length(v[1] - xw), length(v[2] - xw)});
                                const Real slack = numerics().gather_in_face * (scale + length(xw));
                                const Vec3 face = cross(v[1] - v[0], v[2] - v[0]);
                                const Real full = length(face);
                                const Real span =
                                    std::max({length(v[1] - v[0]), length(v[2] - v[0]), length(v[2] - v[1])});
                                const Real precision = std::sqrt(std::numeric_limits<Real>::epsilon());
                                const bool stable = std::isnormal(dot(face, face)) && span > 0 &&
                                                    full / span > precision * std::max(scale, length(xw)) &&
                                                    std::abs(dot(face, v[0] - xw)) > full * slack;
                                std::optional<ProjectedDraw> draw;
                                if (stable) {
                                    const auto planes = cone_planes(d, ball.radius, slack, axis);
                                    const Vec3 geometric = E.placement.to_world_direction(diffuse->geometric_normal);
                                    draw = projected_draw(pieces, xw, n, geometric, axis, key, s, k, budget, stats,
                                                          planes);
                                }
                                if (draw) {
                                    const auto& map = *maps_[static_cast<std::size_t>(s)][k];
                                    const int target = map.origin_cell.empty() ? -1 : map.origin_cell.front();
                                    ++tally.lines;
                                    const auto trans = general_transmittance(carrier_, e, xw, draw->point, target, key);
                                    const Colour flux = draw->clear * Colour{1, 1, 1} + draw->measure * trans;
                                    return (2 / (PI * full)) * sp.strength * diffuse->reflectance * flux;
                                }
                            }
                        }
                        AreaPartition clear, rest;
                        if (clipped && excluded_.size() == 1 &&
                            split_support(bin.vertex, xw, excluded_[0].centre, excluded_[0].radius, pieces, budget,
                                          clear, rest, stats)) {
                            const auto& p = clear.choose(keyed_uniform(key, s, k, 0x434c454152ULL));
                            const auto& q = rest.choose(keyed_uniform(key, s, k, 0x52455354ULL));
                            const auto lit = sample(p, {}, clear.area, mix64(key ^ 0x434c454152ULL), false);
                            if (stats) {
                                ++stats->area_splits;
                            }
                            return lit + sample(q, {}, rest.area, key, true);
                        }
                        return sample(bin.vertex, xw, 1, key, true);
                    };
                    const auto contribution = averaged(clipped_draw);
                    total = total + weight * contribution;
                    continue;
                }
                // Dark before the material (7.3): a sky beam is not a finite light and has no draw to make, so
                // where its centre is proven dark and no penumbra reaches it, its transmittance is 0.
                const int sky_beam = sky_index_[static_cast<std::size_t>(s)][k];
                if (sky_beam >= 0 && sky != nullptr && sky->present()) {
                    const SkyVerdict dark_verdict = sky_verdict(*sky, sky_beam);
                    if (dark_verdict.clear && dark_verdict.centre < 0) {
                        if (stats != nullptr) {
                            ++stats->own_shadow.dark_skipped;
                        }
                        continue;
                    }
                }
                Colour term = finite ? integrate(bin.vertex.data(), 3)
                                     : E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)}).value * radiance;
                const auto residual = [&](std::uint64_t key) -> Colour {
                    if (!needs_draw) {
                        return {};
                    }
                    // Select a fan by area on proven support; otherwise use the
                    // original triangle, never the map's approximate half-plane.
                    const Triangle3* domain = &bin.vertex;
                    Triangle3 selected{};
                    Real share = 1;
                    if (resolved) {
                        const auto twice = [](Vec3 p, Vec3 q, Vec3 r) {
                            const auto n = cross(q - p, r - p);
                            return std::hypot(n.x, n.y, n.z);
                        };
                        Real area = 0;
                        std::uint64_t index = 0;
                        for (const auto& poly : pieces) {
                            for (std::size_t j = 2; j < poly.size(); ++j) {
                                const Real part = twice(poly[0], poly[j - 1], poly[j]);
                                if (!(part > 0)) {
                                    continue;
                                }
                                area += part;
                                if (keyed_uniform(key, s, k, 0x5a45524f0000ULL + index++) * area < part) {
                                    selected = {poly[0], poly[j - 1], poly[j]};
                                }
                            }
                        }
                        if (!(area > 0)) {
                            return {};
                        }
                        const auto& v = bin.vertex;
                        share = area / twice(v[0], v[1], v[2]);
                        domain = &selected;
                    }
                    if (stats) {
                        ++stats->area_draws;
                    }
                    return sample(*domain, xw, share, key, !resolved);
                };
                if (term.x <= 0.0 && term.y <= 0.0 && term.z <= 0.0) {
                    if (needs_draw) {
                        ++tally.summed;
                        total = total + weight * averaged(residual);
                    }
                    continue;
                }
                // A bin of an area lamp: its term is read (the form's share is taken below).
                const bool is_bin = bins_[static_cast<std::size_t>(s)][k].group >= 0;
                if (is_bin) {
                    ++tally.summed;
                }
                if (resolved) {
                    total = total + weight * (term + averaged(residual));
                    continue;
                }
                Colour transmittance;
                const PatchState state =
                    patch_split_ > 0 ? patch_state(s, k, e, a, xw, key, stats) : PatchState::UNKNOWN;
                if (state == PatchState::LIT) {
                    ++stats->patch_lit;
                    transmittance = {1.0, 1.0, 1.0};
                } else if (state == PatchState::SHADOW) {
                    ++stats->patch_shadow;
                    total = total + weight * averaged(residual);
                    continue;
                } else {
                    if (patch_split_ > 0) {
                        ++stats->patch_mixed;
                    }
                    if (formed && is_bin) {
                        transmittance = bin_transmittance(s, k, e, a, xw, key, stats, work, tally);
                    } else {
                        SkyVerdict verdict;
                        const int beam = sky_index_[static_cast<std::size_t>(s)][k];
                        if (beam >= 0) {
                            if (sky != nullptr && sky->present()) {
                                verdict = sky_verdict(*sky, beam);
                            }
                            if (stats != nullptr) {
                                ++stats->sky.asked;
                                stats->sky.asked_covered += sky != nullptr && sky->present();
                                stats->sky.asked_centre += verdict.centre != 0;
                                stats->sky.asked_clear += verdict.clear;
                                stats->sky.asked_both += verdict.centre != 0 && verdict.clear;
                            }
                        }
                        PencilLookupCounts counts;
                        transmittance = visibility(s, k, e, a, xw, key, &counts, stats, false, verdict, &shadows);
                        add_lookup(stats, counts);
                    }
                }
                if (needs_draw) {
                    total = total + weight * averaged(residual);
                }
                if (transmittance.x <= 0.0 && transmittance.y <= 0.0 && transmittance.z <= 0.0) {
                    continue;
                }
                total = total + weight * term * transmittance;
            }
        }
        if (stats != nullptr) {
            stats->bin_visibility += tally.lines;
        }
        if (tally.summed > 0) {
            tally_summed_ += tally.summed;
            tally_cut_ += tally.cut;
            tally_undecided_ += tally.undecided;
            tally_lines_ += tally.lines;
        }
#ifdef BOLT_CUDA_READ
        if (read2::capture && !read2::capture->pairs.empty()) {
            read2::capture->after = total;
            return {};
        }
#endif
        return total;
    }

}  // namespace bolt
