#include "bolt/core/gpu_fast.hpp"
#include "src/kept/maps/maps.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "follow.hpp"
#include "src/kept/maps/lamp_jobs.hpp"
#include "src/kept/lamp/lamp_device.hpp"
#include "src/kept/maps/reuse_lamp.hpp"
#if defined(BOLT_READ2_CUDA) && defined(BOLT_KEPT_RESIDENT)
#include "src/kept/maps/light_inputs.hpp"
#include "src/kept/relation/preload.hpp"
#define BOLT_LIGHT_WAVE
#endif

namespace bolt {

    void LampLedger::add(const LampLedger& o) {
        emitted = emitted + o.emitted;
        sink = sink + o.sink;
        absorbed = absorbed + o.absorbed;
        event_given = event_given + o.event_given;
        event_restored = event_restored + o.event_restored;
        cut = cut + o.cut;
        unresolved = unresolved + o.unresolved;
        unresolved_lines += o.unresolved_lines;
        lost = lost + o.lost;
        s_field = s_field + o.s_field;
        s_rows = s_rows + o.s_rows;
        s_exits = s_exits + o.s_exits;
        laid_in = laid_in + o.laid_in;
        entered = entered + o.entered;
        lines += o.lines;
        dispatched += o.dispatched;
        events += o.events;
        steps += o.steps;
        passes += o.passes;
        cut_by_weight += o.cut_by_weight;
        cut_by_count += o.cut_by_count;
        drawn += o.drawn;
        line_draws += o.line_draws;
        pencil_points += o.pencil_points;
        pencil_fallbacks += o.pencil_fallbacks;
        crossings += o.crossings;
        quads += o.quads;
        quad_splits += o.quad_splits;
        quad_points += o.quad_points;
        channel.add(o.channel);
    }

    void LampLedger::add_work(const LampLedger& o) {
        lines += o.lines;
        dispatched += o.dispatched;
        events += o.events;
        steps += o.steps;
        passes += o.passes;
        cut_by_weight += o.cut_by_weight;
        cut_by_count += o.cut_by_count;
        drawn += o.drawn;
        line_draws += o.line_draws;
        pencil_points += o.pencil_points;
        pencil_fallbacks += o.pencil_fallbacks;
        crossings += o.crossings;
        quads += o.quads;
        quad_splits += o.quad_splits;
        quad_points += o.quad_points;
        channel.add(o.channel);
    }

    int declared_lines_a_entry(const Carrier& carrier, const AssembledScene& scene,
                               const std::vector<std::shared_ptr<const BuiltFieldPart>>& built) {
        OpCount lines = 0, columns = 0;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (!cell.geometry.has_region()) {
                continue;
            }
            const std::size_t k = static_cast<std::size_t>(c);
            if (k < built.size() && built[k]) {
                lines += static_cast<OpCount>(built[k]->total_rays);
                columns += static_cast<OpCount>(built[k]->rays.size());
            } else if (cell.declaration.costs.lines_a_entry > 0 && k < scene.cell_entries.size()) {
                const OpCount in = static_cast<OpCount>(scene.cell_entries[k].in_count());
                lines += static_cast<OpCount>(cell.declaration.costs.lines_a_entry) * in;
                columns += in;
            }
        }
        return columns > 0
                   ? std::max(1, static_cast<int>(std::lround(static_cast<Real>(lines) / static_cast<Real>(columns))))
                   : 1;
    }

    std::vector<SourceCarrier> source_carriers(const Carrier& carrier, int mode) {
        std::vector<SourceCarrier> out(static_cast<std::size_t>(carrier.count()), SourceCarrier::NONE);
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const bool field = lamp_detail::field_form(cell);
            const bool rays = static_cast<bool>(cell.source.emit) || static_cast<bool>(cell.source.toward);
            SourceCarrier& k = out[static_cast<std::size_t>(c)];
            // The comparison setting moves every source that has a ray form to its lines; the field
            // setting every source that has a field form to the field. By default a source is carried
            // by its field form where it has one (an area lamp, the sky: they enter the solve as the
            // right-hand side b), unless the cell asks for its rays, or says that its two forms are
            // two parts of its light (the sky beside a sun: both carriers, each its own light).
            const SourceAsks asks = cell.declaration.source;
            if (mode == SOURCES_RAYS) {
                k = rays ? SourceCarrier::RAYS : field ? SourceCarrier::FIELD : SourceCarrier::NONE;
            } else if (mode == SOURCES_FIELD) {
                k = field ? SourceCarrier::FIELD : rays ? SourceCarrier::RAYS : SourceCarrier::NONE;
            } else if (field && rays) {
                k = asks == SourceAsks::RAYS    ? SourceCarrier::RAYS
                    : asks == SourceAsks::PARTS ? SourceCarrier::BOTH
                                                : SourceCarrier::FIELD;
            } else if (field) {
                k = SourceCarrier::FIELD;
            } else if (rays) {
                k = SourceCarrier::RAYS;
            }
        }
        return out;
    }

    // One scratch object per lamp rule. Pilot passes and the final pass
    // share the same scene numbering and never use a piece grid concurrently.
    struct LampTables {
        bool pilot_raster = false;
        bool pencil_only = false;
        std::vector<lamp_detail::SourcePlan> pilot_plans;
        LampSide* pilot = nullptr;
#ifdef BOLT_LIGHT_WAVE
        read2::LightTables light;
#endif
        std::future<read2::Raster> prepared;
        std::vector<std::unique_ptr<EntryLocator>> locators;
        std::vector<std::unique_ptr<SubCells>> sub;
    };

    static LampSide lamp_pass(const Carrier&, const AssembledScene&, const LampCounts&, const std::vector<LampPencil>&,
                              const Channels*, const std::vector<Real>*, const std::vector<Real>*, LampTables*);

    namespace {

        // The unknown of the assembly's numbering that a vector of a source's field form
        // names; the entries of the cell's own numbering of its IN, OUT or private set.
        std::size_t field_unknown(const AssembledScene& scene, int cell, const SetId& set, int index) {
            const EntryNumbering& n = scene.numbering;
            int g = -1;
            if (set.kind == SetKind::IN) {
                g = n.in_global.at(static_cast<std::size_t>(cell)).at(static_cast<std::size_t>(index));
            } else if (set.kind == SetKind::OUT) {
                g = n.out_global.at(static_cast<std::size_t>(cell)).at(static_cast<std::size_t>(index));
            } else if (set.kind == SetKind::PRIVATE) {
                if (static_cast<std::size_t>(cell) >= n.private_first.size() ||
                    static_cast<std::size_t>(set.index) >= n.private_first[static_cast<std::size_t>(cell)].size()) {
                    throw std::invalid_argument("lamp side: a source vector on a private set the scene has not "
                                                "numbered (number_private_unknowns)");
                }
                g = n.private_first[static_cast<std::size_t>(cell)][static_cast<std::size_t>(set.index)] + index;
            } else {
                throw std::invalid_argument("lamp side: a source vector is on in-entries, out-entries or a "
                                            "private set");
            }
            if (g < 0 || g >= n.unknown_count) {
                throw std::out_of_range("lamp side: a source vector out of range");
            }
            return static_cast<std::size_t>(g);
        }


        // The sky's field form (Source::sky, docs/implementation.md 4.1, 6.6): the flux a sky of
        // radiance L sends into the in-entry i of an exposed side, the integral over its piece and
        // its square of L V_inf cos, V_inf the line from the point against the direction reaching
        // infinity. The empty space's table holds it: the lines of the out-entry rev(i) (the same
        // piece, the reversed square) that leave to infinity are its `sink`, so the flux is
        // L(q) nu(i) sink(rev(i)), with L(q) the sky's mean over the directions of the square the
        // line leaves along (a lattice of SKY_LATTICE x SKY_LATTICE midpoints of the square, the
        // concentric map being uniform in the square). It is laid on the in-entry, as the light of
        // a field-carried source that enters a cell by a face is; no line is drawn.
        constexpr int SKY_LATTICE = 32;

        void lay_sky(const std::vector<const std::function<Colour(Vec3)>*>& skies, const AssembledScene& scene,
                     LampSide* out) {
            const Interface& itf = scene.faces;
            const Real weight = 1.0 / static_cast<Real>(SKY_LATTICE * SKY_LATTICE);
            // Sky radiance depends on direction, not on the position piece.
            // Escape fractions are position dependent and must not be cached here.
            std::map<std::array<int, 3>, Colour> radiance;
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& piece = itf.pieces[p];
                if (itf.parts[static_cast<std::size_t>(piece.part)].shared) {
                    continue;
                }
                const int K = itf.K_of(piece.cell);
                const Frame frame = itf.regions[static_cast<std::size_t>(piece.cell)].frame(piece.face);
                for (int q = 0; q < K * K; ++q) {
                    const int rev = reversed_square(q, K);
                    const int in = itf.entry(static_cast<int>(p), SIDE_IN, q);
                    const auto& escape =
                        scene.table.geometric_sink.empty() ? scene.table.sink : scene.table.geometric_sink;
                    const Real share = escape[static_cast<std::size_t>(itf.entry(static_cast<int>(p), SIDE_OUT, rev))];
                    if (!(share > 0.0)) {
                        continue;
                    }
                    const auto item = radiance.try_emplace({piece.cell, piece.face, rev}, Colour{});
                    Colour& mean = item.first->second;
                    if (item.second) {
                        for (int j = 0; j < SKY_LATTICE; ++j) {
                            for (int i = 0; i < SKY_LATTICE; ++i) {
                                const Vec2 u{Real((rev % K + (i + 0.5) / SKY_LATTICE) / K),
                                             Real((rev / K + (j + 0.5) / SKY_LATTICE) / K)};
                                const Vec3 direction = face_square_direction(frame, u, true);
                                for (const auto* sky : skies) {
                                    mean = mean + (*sky)(direction);
                                }
                            }
                        }
                        mean = weight * mean;
                    }
                    const Colour flux = (itf.measure(in) * share) * mean;
                    const std::size_t g = static_cast<std::size_t>(in);
                    out->laid_in[g] = out->laid_in[g] + flux;
                    // Capture the sky here, before other IN deposits and correction terms.
                    if (!out->first_boundary.empty())
                        out->first_boundary[g] = out->first_boundary[g] + flux;
                    out->ledger.laid_in = out->ledger.laid_in + flux;
                    out->ledger.emitted = out->ledger.emitted + flux;
                }
            }
        }

        // What a pencil's lattice must resolve (6.6, 7.2): the map answers lit or shadow for a
        // lattice cell, so a cell about the size of the pieces the pencil lights leaves the
        // answer unsure only where a silhouette crosses it. Scale free: the cell's area across
        // the lines is the median area of the exposed pieces (the receivers' bins, from the
        // interface), so a PARALLEL pencil over the disc of the scene's sphere needs
        // pi R^2 / A points, a point's sphere 4 pi R^2 / A, a cone its solid angle's share of
        // that (R the scene's half extent), and never fewer than pencil_lattice_side_min^2 points or
        // more than pencil_lattice_side_max^2.


        struct PieceScale {
            Real area = 0.0, radius = 0.0;
        };

        PieceScale piece_scale(const AssembledScene& scene) {
            const Interface& itf = scene.faces;
            std::vector<Real> areas;
            Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
            for (const PositionPiece& p : itf.pieces) {
                if (!itf.parts[static_cast<std::size_t>(p.part)].shared && p.area > 0.0) {
                    areas.push_back(p.area);
                }
            }
            for (const Region& r : itf.regions) {
                for (int f = 0; f < r.face_count(); ++f) {
                    for (const Vec3 v : r.polygon(f)) {
                        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
                        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
                    }
                }
            }
            PieceScale out;
            if (!areas.empty()) {
                std::nth_element(areas.begin(), areas.begin() + static_cast<long>(areas.size() / 2), areas.end());
                out.area = areas[areas.size() / 2];
                out.radius = 0.5 * length(hi - lo);
            }
            return out;
        }

        Real pencil_points_to_resolve(const SourcePencil& sp, const PieceScale& scale) {
            const Real floor_points = numerics().pencil_lattice_side_min * numerics().pencil_lattice_side_min;
            if (!(scale.area > 0.0)) {
                return floor_points;
            }
            const Real r2 = scale.radius * scale.radius;
            Real points = floor_points;
            if (sp.shape == SourcePencil::Shape::PARALLEL) {
                points = PI * sp.radius * sp.radius / scale.area;
            } else if (sp.shape == SourcePencil::Shape::SPHERE) {
                points = 4.0 * PI * r2 / scale.area;
            } else if (sp.shape == SourcePencil::Shape::HEMISPHERE) {
                // The hemisphere's one whole and four half faces hold the half sphere exactly.
                points = 2.0 * PI * r2 / scale.area;
            } else {
                points = 2.0 * PI * (1.0 - std::cos(sp.cone_angle)) * r2 / scale.area;
            }
            // ONE cap, the side a view: pencil_lattice_side_max squared points a view, so the points
            // of the whole pencil (the views' worth of lattice points it has) at most that times
            // the views (a sphere's cube six, a hemisphere's one whole and four half faces three).
            const Real views = sp.shape == SourcePencil::Shape::SPHERE       ? 6.0
                               : sp.shape == SourcePencil::Shape::HEMISPHERE ? 3.0
                                                                             : 1.0;
            return std::min(std::max(points, floor_points),
                            views * numerics().pencil_lattice_side_max * numerics().pencil_lattice_side_max);
        }

        // The share of the lit cells of a map that are BOUNDARY cells: a lit cell (its line meets
        // something) with a 4-neighbour of its view that is unlit or is not one continuous surface
        // with it (surface_changes). A lattice that aliases an edge has many of them: a cell
        // across an edge is wrong by up to one cell, so the lit fraction's error grows with the
        // share. 0 when nothing is lit.
        Real boundary_share(const PencilMap& map) {
            long lit = 0, boundary = 0;
            for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                const PencilView& v = map.pencil.views[vw];
#pragma omp parallel for schedule(static) reduction(+ : lit, boundary)
                for (int j = 0; j < v.height; ++j) {
                    for (int i = 0; i < v.width; ++i) {
                        const PencilHit& a = map.at(vw, i, j);
                        if (a.kind == PencilHit::Kind::NONE) {
                            continue;
                        }
                        ++lit;
                        const int ni[4] = {i - 1, i + 1, i, i}, nj[4] = {j, j, j - 1, j + 1};
                        for (int q = 0; q < 4; ++q) {
                            if (ni[q] < 0 || ni[q] >= v.width || nj[q] < 0 || nj[q] >= v.height) {
                                continue;
                            }
                            if (surface_changes(v, a, i, j, map.at(vw, ni[q], nj[q]), ni[q], nj[q])) {
                                ++boundary;
                                break;
                            }
                        }
                    }
                }
            }
            return lit > 0 ? static_cast<Real>(boundary) / static_cast<Real>(lit) : Real(0.0);
        }

        // THE IMAGE PENCILS OF FLAT MIRRORS (docs/implementation.md 7.2). A pencil whose lattice
        // meets a perfect flat mirror piece (an ability FLAT_MIRRORS piece, one reflected line with
        // no spread and the weight of its reflectance) has, beyond the mirror, the lines of the
        // IMAGE pencil: the pencil reflected across the plane (a point pencil's origin, a parallel
        // pencil's direction and rectangle), carrying the reflectance times the strength, a regular
        // lattice again. Its lines are the continuation of the original's lines through the piece:
        // only the lattice points whose line crosses the piece's triangle at a point the original
        // pencil sees (the original map's look-up of that point) carry light, its raster leaves
        // out the geometry on the far side of the plane, and the original's lines that meet the
        // piece are not followed (the image's carry them). Covered: perfect flat mirror pieces, a
        // pencil at a time. Not covered: curved (smooth shaded) and rough mirrors (their lines are
        // followed), the image of an image (a line of an image pencil that meets a mirror is
        // followed), a pencil whose origin lies in the mirror's plane.
        struct ImageSet {
            std::vector<std::unique_ptr<PencilDescription>> descriptions;
            std::vector<std::unique_ptr<PencilMap>> maps;
            std::vector<int> cells;
            // By original pencil (the order of the lamp end's maps): the pieces (cell, key) whose
            // lines it does not follow, because the piece has an image pencil of this pencil, and
            // their reflectance.
            std::vector<std::map<std::pair<int, std::uint64_t>, Colour>> skips;
            long pieces = 0;
        };

        bool in_triangle(Vec3 x, const std::array<Vec3, 3>& p) {
            const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
            const Real s0 = dot(cross(p[1] - p[0], x - p[0]), n), s1 = dot(cross(p[2] - p[1], x - p[1]), n),
                       s2 = dot(cross(p[0] - p[2], x - p[2]), n);
            return s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0;
        }

        ImageSet make_images(const Carrier& carrier, const std::vector<LampPencil>& originals,
                             const std::vector<LampSide::LightMap>& maps, PencilCounts* counts, std::uint64_t stream) {
            ImageSet set;
            set.skips.resize(maps.size());
            struct World {
                int cell;
                std::uint64_t key;
                std::array<Vec3, 3> p;
                Vec3 n;
                Colour rho;
            };
            std::vector<World> mirrors;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (!cell.abilities.has(Ability::FLAT_MIRRORS)) {
                    continue;
                }
                for (const FlatMirror& m : cell.abilities.mirrors) {
                    World w;
                    w.cell = c;
                    w.key = m.key;
                    for (std::size_t k = 0; k < 3; ++k) {
                        w.p[k] = cell.placement.to_world(m.p[k]);
                    }
                    w.n = normalize(cross(w.p[1] - w.p[0], w.p[2] - w.p[0]));
                    w.rho = m.reflectance;
                    mirrors.push_back(w);
                }
            }
            if (mirrors.empty()) {
                return set;
            }
            const std::size_t originals_count = maps.size();
            for (std::size_t q = 0; q < originals_count; ++q) {
                const LampPencil& lp = originals[maps[q].pencil];
                const PencilMap& map = maps[q].map;
                // The mirror pieces the pencil's lines meet.
                std::set<std::pair<int, std::uint64_t>> met;
                for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                    for (const PencilHit& h : map.hits[vw]) {
                        if (h.kind != PencilHit::Kind::NONE && h.cell >= 0 && h.key_known) {
                            met.insert({h.cell, h.key});
                        }
                    }
                }
                const bool parallel = lp.pencil.shape == PencilDescription::Shape::PARALLEL;
                for (const World& w : mirrors) {
                    if (met.find({w.cell, w.key}) == met.end()) {
                        continue;
                    }
                    // The side the pencil is on: the front normal n looks to it.
                    Vec3 n = w.n;
                    const Real side = parallel ? -dot(lp.pencil.axis, n) : dot(lp.pencil.origin - w.p[0], n);
                    if (!(std::abs(side) > 1e-9 * (1.0 + length(w.p[0])))) {
                        continue;
                    }
                    if (side < 0.0) {
                        n = -1.0 * n;
                    }
                    const auto reflect_point = [&](Vec3 x) { return x - 2.0 * dot(x - w.p[0], n) * n; };
                    const auto reflect_direction = [&](Vec3 d) { return d - 2.0 * dot(d, n) * n; };
                    PencilDescription img = lp.pencil;
                    img.origin = reflect_point(lp.pencil.origin);
                    img.centre = reflect_point(lp.pencil.centre);
                    img.axis = reflect_direction(lp.pencil.axis);
                    img.strength = Colour{lp.pencil.strength.x * w.rho.x, lp.pencil.strength.y * w.rho.y,
                                          lp.pencil.strength.z * w.rho.z};
                    // The image's lattice carries EXACTLY what the original's lines that meet the
                    // piece carried, times the reflectance: the power it declares is that sum (the
                    // lattice's powers are scaled to it), so the emitted power is the source's
                    // exactly and not in expectation. The original's lines are booked at their
                    // skip: what the mirror absorbs (1 - reflectance) of them.
                    const Colour scale_original = pencil_power_scale(lp.pencil, map.pencil);
                    Colour met_power{};
                    for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                        const PencilView& v = map.pencil.views[vw];
                        for (int j = 0; j < v.height; ++j) {
                            for (int i = 0; i < v.width; ++i) {
                                const PencilHit& h = map.at(vw, i, j);
                                if (h.kind != PencilHit::Kind::NONE && h.cell == w.cell && h.key_known &&
                                    h.key == w.key) {
                                    const Colour raw = pencil_point_power(lp.pencil, v, i, j);
                                    met_power = met_power + Colour{raw.x * scale_original.x, raw.y * scale_original.y,
                                                                   raw.z * scale_original.z};
                                }
                            }
                        }
                    }
                    if (!(met_power.x > 0.0 || met_power.y > 0.0 || met_power.z > 0.0)) {
                        continue;
                    }
                    img.power = Colour{met_power.x * w.rho.x, met_power.y * w.rho.y, met_power.z * w.rho.z};
                    img.border = true;
                    const std::uint64_t id = static_cast<std::uint64_t>(originals.size() + set.maps.size());
                    img.shift_a =
                        2.0 * keyed_uniform(stream, static_cast<std::uint64_t>(lp.cell), id, PURPOSE_PENCIL_SHIFT_A) -
                        1.0;
                    img.shift_b =
                        2.0 * keyed_uniform(stream, static_cast<std::uint64_t>(lp.cell), id, PURPOSE_PENCIL_SHIFT_B) -
                        1.0;
                    Pencil ip = make_pencil(img);
                    // The points that carry light: the line crosses the piece's triangle ahead of
                    // its start, at a point the original pencil sees.
                    bool any = false;
                    for (PencilView& v : ip.views) {
                        auto keep = std::make_shared<std::vector<char>>(
                            static_cast<std::size_t>(v.width) * static_cast<std::size_t>(v.height), 0);
                        for (int j = 0; j < v.height; ++j) {
                            for (int i = 0; i < v.width; ++i) {
                                const Vec3 s = v.start(i, j), d = v.direction(i, j);
                                const Real denominator = dot(d, n);
                                if (!(denominator > 1e-12)) {
                                    continue;
                                }
                                const Real t = dot(w.p[0] - s, n) / denominator;
                                if (!(t > 0.0)) {
                                    continue;
                                }
                                const Vec3 x = s + t * d;
                                if (!in_triangle(x, w.p)) {
                                    continue;
                                }
                                const Visible seen = visible_exact(map, carrier, x, w.cell, 0, nullptr, &w.key);
                                if (seen.transmittance.x > 0.0 || seen.transmittance.y > 0.0 ||
                                    seen.transmittance.z > 0.0) {
                                    (*keep)[static_cast<std::size_t>(j) * static_cast<std::size_t>(v.width) +
                                            static_cast<std::size_t>(i)] = 1;
                                    any = true;
                                }
                            }
                        }
                        v.keep = keep;
                    }
                    if (!any) {
                        continue;
                    }
                    const PencilClip clip{w.p[0], n};
                    auto made =
                        std::make_unique<PencilMap>(make_map(carrier, ip, PencilMode::RASTER, counts, true, &clip));
                    // The faces the lines crossed before the plane are not the lines' (they are in
                    // the image space): their crossings are dropped.
                    for (std::size_t vw = 0; vw < made->pencil.views.size() && vw < made->crossing_first.size(); ++vw) {
                        const PencilView& v = made->pencil.views[vw];
                        std::vector<int> first(made->crossing_first[vw].size(), 0);
                        std::vector<PencilCrossing> list;
                        const std::size_t points =
                            static_cast<std::size_t>(v.width) * static_cast<std::size_t>(v.height);
                        for (std::size_t point = 0; point < points; ++point) {
                            first[point] = static_cast<int>(list.size());
                            const int i = static_cast<int>(point % static_cast<std::size_t>(v.width)),
                                      j = static_cast<int>(point / static_cast<std::size_t>(v.width));
                            const Real denominator = dot(v.direction(i, j), n);
                            const Real t = denominator > 1e-12 ? dot(w.p[0] - v.start(i, j), n) / denominator : 0.0;
                            for (int k = made->crossing_first[vw][point]; k < made->crossing_first[vw][point + 1];
                                 ++k) {
                                const PencilCrossing& c = made->crossing_list[vw][static_cast<std::size_t>(k)];
                                if (c.distance > t) {
                                    list.push_back(c);
                                }
                            }
                        }
                        first[points] = static_cast<int>(list.size());
                        made->crossing_first[vw] = std::move(first);
                        made->crossing_list[vw] = std::move(list);
                    }
                    set.descriptions.push_back(std::make_unique<PencilDescription>(img));
                    set.maps.push_back(std::move(made));
                    set.cells.push_back(lp.cell);
                    set.skips[q][{w.cell, w.key}] = w.rho;
                    ++set.pieces;
                }
            }
            return set;
        }

        // THE ONE TEST of which of a cell's declared pencils the lamp end takes (its lattice, its lines
        // and its map are the lamp end's): the cell is not covered by a pencil given from outside, has
        // an `emit` and a ray-carried source, the pencil carries power and the lamp end has power to
        // draw, and its light is not in the field form (the comparison setting takes every pencil).
        // The lamp end decides by it and records the decision in the maps it makes
        // (LampSide::LightMap::source_pencil); the read's maps are made for the pencils it did not take.
        bool lamp_takes_pencil(const UnifiedCell& cell, SourceCarrier carrier, bool covered, const SourcePencil& sp,
                               bool comparison, Real all_power) {
            const Real power = sp.power.x + sp.power.y + sp.power.z;
            return !covered && !cell.source.pencils.empty() && static_cast<bool>(cell.source.emit) &&
                   carries_rays(carrier) && power > 0.0 && all_power > 0.0 && (comparison || !sp.in_field);
        }

        // WHAT THE MAPS ARE ABOUT TO HOLD (7.2), said before they are made, in one flushed line: the
        // number of maps, their sides, the bytes they will hold (a lattice point holds its hit and its
        // cell record, an upper bound: the cell records of the bands no triangle reaches are not
        // made), the largest of them, and, where the side is doubled (the comparison setting), the
        // old and the new map of the largest pencil held together. Nothing is lowered.
        void announce_maps(const char* what, const std::vector<PencilDescription>& descriptions, bool doubling, int cap,
                           int carrier_cells) {
            const Real per_point = static_cast<Real>(sizeof(PencilHit) + sizeof(PencilCell));
            const auto points_of = [](PencilDescription d) {
                d.border = true;
                return static_cast<OpCount>(make_pencil(d).lattice_points());
            };
            OpCount total = 0, largest = 0, doubled = 0;
            int side_min = 0, side_max = 0;
            for (const PencilDescription& d : descriptions) {
                const OpCount points = points_of(d);
                total += points;
                if (points >= largest) {
                    largest = points;
                    PencilDescription twice = d;
                    twice.size = std::min(cap, 2 * d.size);
                    doubled = points_of(twice);
                }
                side_min = side_min == 0 ? d.size : std::min(side_min, d.size);
                side_max = std::max(side_max, d.size);
            }
            std::printf("lamp end: %s: %zu maps by raster over %d cells, sides %d to %d, %.1f M lattice points, "
                        "%.2f GB held (%.0f bytes a point), the largest %.2f GB",
                        what, descriptions.size(), carrier_cells, side_min, side_max,
                        static_cast<double>(static_cast<Real>(total) / 1e6),
                        static_cast<double>(static_cast<Real>(total) * per_point / 1e9), static_cast<double>(per_point),
                        static_cast<double>(static_cast<Real>(largest) * per_point / 1e9));
            if (doubling) {
                std::printf("; at a doubling the old and the new map of the largest pencil together %.2f GB",
                            static_cast<double>(static_cast<Real>(largest + doubled) * per_point / 1e9));
            }
            std::printf("\n");
            std::fflush(stdout);
        }

        Real channel_mean(Colour c) {
            return (c.x + c.y + c.z) / 3.0;
        }

        // What a lamp end of `n` lines says of the rule's numbers: E_eff of its S, f_S, f_stay.
        // E_eff is (sum S)^2 / sum S^2 less the diagonal of the lines' own weights, which
        // lines of equal weight put into sum S^2: 1 / E_eff = sum S^2 / (sum S)^2 - 1 / (n f_S).
        // False when the lamp end holds nothing to measure, or when it is too small to resolve
        // the entries (E_eff not below the unknowns).
        struct RuleNumbers {
            bool nothing = false, resolved = false;
            Real entries = 0.0, power = 0.0, stay = 0.0;
        };

        // The rule's numbers from a pilot: E_eff by the lines the pilot DREW (`side.ledger.lines`:
        // the ordinary lines rounded up to their lattices and the pencils' lattice points, not the
        // count asked), f_S the share of the emitted power that reached S (what went to the sink is
        // already out of it), f_stay the share that stayed in the scene.
        RuleNumbers rule_numbers(const LampSide& side) {
            const long n = std::max(1L, side.ledger.lines);
            RuleNumbers r;
            const Real emitted = channel_mean(side.ledger.emitted);
            Real sum = 0.0, square = 0.0;
            for (const Colour& c : side.S) {
                const Real v = channel_mean(c);
                sum += v;
                square += v * v;
            }
            if (!(emitted > 0.0) || !(sum > 0.0)) {
                r.nothing = true;
                return r;
            }
            r.power = sum / emitted;
            r.stay = 1.0 - channel_mean(side.ledger.sink) / emitted;
            const Real inverse = square / (sum * sum) - 1.0 / (static_cast<Real>(n) * r.power);
            if (!(r.stay > 0.0)) {
                r.nothing = true;
                return r;
            }
            if (inverse > 0.0 && 1.0 / inverse < static_cast<Real>(side.S.size())) {
                r.entries = 1.0 / inverse;
                r.resolved = true;
            }
            return r;
        }

        // The lamp end with the count the rule gives (counts.lines 0): pilots of doubling size
        // measure E_eff, f_S and f_stay (f_stay is reported only); the lamp end of
        // N = lines_a_entry E_eff / f_S lines is made when no pilot has that many; the work of the pilots is added to
        // the ledger's counts (pilot_lines).
        LampSide lamp_side_by_rule(const Carrier& carrier, const AssembledScene& scene, const LampCounts& counts,
                                   const std::vector<LampPencil>& pencils, const Channels* channels,
                                   const std::vector<Real>* receiver, const std::vector<Real>* fine) {
            // The channels once for every lamp end of the rule.
            std::unique_ptr<Channels> own_channels;
            if (!channels) {
                own_channels = std::make_unique<Channels>(carrier, scene);
                channels = own_channels.get();
            }
            LampTables tables;
            tables.pilot_raster = counts.pencil_first == PencilFirst::RASTER;
            auto* reuse = read2::enabled() ? &tables : nullptr;
            LampCounts c = counts;
            long n = static_cast<long>(counts.lines_a_entry) * counts.direction_side * counts.direction_side;
            LampLedger work;
            PencilCounts work_maps;
            long pilots = 0;
            // The doubling is bounded: a pilot whose S is never resolved is the result after this many.
            for (int doubling = 0;; ++doubling) {
                c.lines = n;
                // A pilot is few lines: its lattice's first meetings are made by lines (a
                // triangle map is not made for a pilot: it costs the same whatever the lattice).
                c.pencil_first = counts.pencil_first == PencilFirst::RASTER ? PencilFirst::LINES : counts.pencil_first;
                LampSide side = lamp_pass(carrier, scene, c, pencils, channels, receiver, fine, reuse);
                const RuleNumbers r = rule_numbers(side);
                // A pilot's maps are by lines; the side returned has its maps by raster when the run
                // asks for raster (nothing is traced twice that the raster gives).
                const auto by_raster = [&](LampSide& made) {
                    if (counts.pencil_first == PencilFirst::RASTER && c.pencil_first != PencilFirst::RASTER) {
                        work.add_work(made.ledger);
                        work_maps.add(made.map_counts);
                        pilots += made.ledger.lines;
                        c.pencil_first = PencilFirst::RASTER;
                        tables.pilot = &made;
                        made = lamp_pass(carrier, scene, c, pencils, channels, receiver, fine, reuse);
                    }
                };
                const auto finish = [&](LampSide& made, long asked) {
                    made.ledger.pilot_dispatches += work.dispatched + work_maps.traced_points + work_maps.merged_lines;
                    made.ledger.add_work(work);
                    made.map_counts.add(work_maps);
                    made.ledger.pilot_lines = pilots;
                    made.ledger.asked_lines = asked;
                    made.ledger.effective_entries = r.entries;
                    made.ledger.power_share = r.power;
                    made.ledger.stay_share = r.stay;
                };
                // NOTHING TO DRAW: when every source is in the field form no line was drawn (and no
                // pencil: the lamp end's maps are made for pencils it draws), the rule's count is never
                // met and doubling would repeat the field laying; the first lamp end is the result.
                if (side.ledger.lines == 0) {
                    finish(side, n);
                    return side;
                }
                if (r.nothing || doubling >= static_cast<int>(numerics().lamp_rule_doublings)) {
                    by_raster(side);
                    finish(side, n);
                    return side;
                }
                if (r.resolved) {
                    // N = lines_a_entry E_eff / f_S: f_S is the share of the lines that reach S (the
                    // sunk ones are already out of it), so dividing by f_stay too would count them twice.
                    const Real want = static_cast<Real>(counts.lines_a_entry) * r.entries / r.power;
                    if (static_cast<Real>(side.ledger.lines) >= want) {
                        by_raster(side);
                        finish(side, n);
                        return side;
                    }
                    if (static_cast<Real>(side.ledger.lines) >= counts.pilot_fraction * want) {
                        work.add_work(side.ledger);
                        work_maps.add(side.map_counts);
                        pilots += side.ledger.lines;
                        c.lines = static_cast<long>(std::ceil(want));
                        c.pencil_first = counts.pencil_first;
                        tables.pilot = &side;
                        LampSide made = lamp_pass(carrier, scene, c, pencils, channels, receiver, fine, reuse);
                        finish(made, c.lines);
                        return made;
                    }
                }
                work.add_work(side.ledger);
                work_maps.add(side.map_counts);
                pilots += side.ledger.lines;
                n *= 2;
            }
        }

    }  // namespace

    LampSide lamp_side(const Carrier& carrier, const AssembledScene& scene, const LampCounts& counts,
                       const std::vector<LampPencil>& pencils, const Channels* given_channels,
                       const std::vector<Real>* receiver, const std::vector<Real>* fine) {
        lamp_device::CallScope call_scope;
        auto run = [&]() {
            if (counts.lines == 0 && counts.lines_a_entry >= 1 && counts.direction_side >= 1)
                return lamp_side_by_rule(carrier, scene, counts, pencils, given_channels, receiver, fine);
            LampTables tables;
            return lamp_pass(carrier, scene, counts, pencils, given_channels, receiver, fine,
                             read2::enabled() ? &tables : nullptr);
        };
        auto out = run();
        if (read2::checking()) {
            struct Reset {
                ~Reset() { read2::reference = false; }
            } reset;
            read2::reference = true;
            auto host = run();
            for (auto field : {&LampSide::S, &LampSide::laid_in, &LampSide::crossings, &LampSide::incident,
                               &LampSide::after_first, &LampSide::first_exit, &LampSide::first_boundary}) {
                const auto& x = out.*field;
                const auto& y = host.*field;
                if (x.size() != y.size()) {
                    ++read2::lamp_errors;
                    continue;
                }
                for (size_t i = 0; i < x.size(); ++i)
                    if (x[i].x != y[i].x || x[i].y != y[i].y || x[i].z != y[i].z)
                        ++read2::lamp_errors;
            }
            if (out.carriers != host.carriers || out.ledger.lines != host.ledger.lines ||
                out.ledger.pilot_lines != host.ledger.pilot_lines)
                ++read2::lamp_errors;
        }
        return out;
    }

    static LampSide lamp_pass(const Carrier& carrier, const AssembledScene& scene, const LampCounts& counts,
                              const std::vector<LampPencil>& pencils, const Channels* given_channels,
                              const std::vector<Real>* receiver, const std::vector<Real>* fine, LampTables* reuse) {
        read2::Timer time;
        double setup = 0, maps = 0, follow = 0, stages = 0;
        if (counts.lines < 1 || counts.direction_side < 1 || counts.max_events < 1 || counts.max_steps < 1 ||
            counts.sequence_length < 0) {
            throw std::invalid_argument("lamp side: lines, direction_side, max_events and max_steps are counts "
                                        "of 1 or more, sequence_length of 0 or more");
        }
        if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size()) {
            throw std::invalid_argument("lamp side: the scene was assembled from another list of cells");
        }
        const std::size_t unknowns = static_cast<std::size_t>(scene.numbering.unknown_count);
        LampSide out;
        const std::vector<SourceCarrier> carriers = source_carriers(carrier, counts.field_sources);
        out.carriers = carriers;
        if (lamp_device::enabled()) {
            lamp_device::zero_vectors(&out, unknowns, counts.want_flight);
        } else {
            out.S.assign(unknowns, Colour{});
            out.laid_in.assign(unknowns, Colour{});
            out.crossings.assign(unknowns, Colour{});
            out.incident.assign(unknowns, Colour{});
            if (counts.want_flight) {
                out.after_first.resize(unknowns);
                out.first_exit.resize(unknowns);
                out.first_boundary.resize(unknowns);
            }
        }
        out.shares.setting = counts.share;

        // A source in the FIELD carrier: its field form is its light, added at once, in the
        // cells' order; its lines are not drawn.
        std::vector<const std::function<Colour(Vec3)>*> skies;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (!carries_field(carriers[static_cast<std::size_t>(c)])) {
                continue;
            }
            for (const SourceVector& v : cell.source.field) {
                for (std::size_t i = 0; i < v.values.size(); ++i) {
                    const std::size_t g = field_unknown(scene, c, v.set, static_cast<int>(i));
                    if (v.set.kind == SetKind::IN) {
                        out.laid_in[g] = out.laid_in[g] + v.values[i];
                        if (counts.want_flight)
                            out.first_boundary[g] = out.first_boundary[g] + v.values[i];
                        out.ledger.laid_in = out.ledger.laid_in + v.values[i];
                    } else {
                        out.S[g] = out.S[g] + v.values[i];
                        if (counts.want_flight && v.set.kind == SetKind::OUT)
                            out.first_exit[g] = out.first_exit[g] + v.values[i];
                        out.ledger.s_field = out.ledger.s_field + v.values[i];
                    }
                    out.ledger.emitted = out.ledger.emitted + v.values[i];
                }
            }
            if (cell.source.sky) {
                skies.push_back(&cell.source.sky);
            }
        }
        // The sky is laid ONCE, the sum of the skies of the cells that carry one in the field (the sky
        // belongs to the empty space: laid on the exposed pieces of the scene, not once a cell).
        if (!skies.empty()) {
            if (lamp_device::enabled()) {
                lamp_device::lay_sky(skies, scene, &out, carrier, carriers);
            } else {
                lay_sky(skies, scene, &out);
            }
        }

        std::unique_ptr<Channels> own_channels;
        if (!given_channels) {
            own_channels = std::make_unique<Channels>(carrier, scene);
        }
        const Channels& channels = given_channels ? *given_channels : *own_channels;
        LampTables local;
        auto& locators = (reuse ? *reuse : local).locators;
        if (locators.empty()) {
            locators.resize(carrier.count());
#pragma omp parallel for schedule(dynamic, 1) if (reuse)
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (cell.geometry.has_region())
                    locators[c] = std::make_unique<EntryLocator>(cell.geometry, scene.cell_entries[c]);
            }
        }
        auto get_sub = [&](auto& temporary, bool needed) -> const auto& {
            if (!needed)
                return temporary;
            auto& result = reuse ? reuse->sub : temporary;
            if (result.empty())
                result = lamp_detail::make_sub_cells(carrier, scene);
            return result;
        };
        time.lap(setup);

        // The pencils whose lattice replaces the lines of their cells, and their maps (one
        // made once, here: its own parallelism is the map's).
        // The pencils are those given and the cells' own declared ones (a source's
        // `pencils`): a declared pencil takes its lattice from the count (about the lines its
        // share of the power has: a lattice of `size` per view), and its cell draws lines
        // only for the part of its source that is no pencil's.
        std::vector<LampPencil> all_pencils = pencils;
        // The COMPARISON setting (every source to its pencils): the lattice's lower bound from the
        // pieces' size and the doubling by the boundary share. By default a pencil's point count is
        // the rule's N times the source's share of the power, and nothing else.
        const bool comparison = counts.field_sources == SOURCES_RAYS;
        const PieceScale pieces = comparison ? piece_scale(scene) : PieceScale{};
        std::vector<char> covered(static_cast<std::size_t>(carrier.count()), 0);
        std::vector<char> rest_only(static_cast<std::size_t>(carrier.count()), 0);
        if (counts.pencil_first != PencilFirst::OFF) {
            for (const LampPencil& lp : pencils) {
                if (lp.cell >= 0 && lp.cell < carrier.count()) {
                    covered[static_cast<std::size_t>(lp.cell)] = 1;
                }
            }
            Real all_power = 0.0;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (cell.source.emit && carries_rays(carriers[static_cast<std::size_t>(c)])) {
                    // The power the lamp end's lines and pencils carry: the whole source, or for a
                    // cell of two parts its ray part (the pencils the lamp end takes and the rest).
                    Colour w = cell.source.bounds.power;
                    if (carriers[static_cast<std::size_t>(c)] == SourceCarrier::BOTH) {
                        w = cell.source.rays_power;
                    }
                    all_power += w.x + w.y + w.z;
                }
            }
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (covered[static_cast<std::size_t>(c)] || cell.source.pencils.empty() || !cell.source.emit ||
                    !carries_rays(carriers[static_cast<std::size_t>(c)])) {
                    continue;
                }
                rest_only[static_cast<std::size_t>(c)] = 1;
                for (std::size_t source_index = 0; source_index < cell.source.pencils.size(); ++source_index) {
                    const SourcePencil& sp = cell.source.pencils[source_index];
                    const Real power = sp.power.x + sp.power.y + sp.power.z;
                    // A pencil whose light is in the field form is the read's alone (its map is made
                    // by the read's stage); in the comparison setting every pencil is the lamp end's.
                    if (!lamp_takes_pencil(cell, carriers[static_cast<std::size_t>(c)], false, sp, comparison,
                                           all_power)) {
                        continue;
                    }
                    LampPencil lp;
                    lp.cell = c;
                    lp.source_pencil = source_index;
                    // The pencil is in the cell's frame (5.1); the lamp end's maps are the world's.
                    SourcePencil world = sp;
                    world.origin = cell.placement.to_world(sp.origin);
                    world.centre = cell.placement.to_world(sp.centre);
                    world.axis = cell.placement.to_world_direction(sp.axis);
                    const Real share_points = static_cast<Real>(counts.lines) * power / all_power;
                    lp.pencil = describe_pencil(
                        world, pencil_size(sp, comparison ? std::max(share_points, pencil_points_to_resolve(sp, pieces))
                                                          : std::max<Real>(share_points, 1.0)));
                    all_pencils.push_back(std::move(lp));
                }
            }
        }
        const bool use_pencils = counts.pencil_first != PencilFirst::OFF && !all_pencils.empty();
        struct Lattice {
            int cell = 0;
            const PencilDescription* description = nullptr;
            const PencilMap* map = nullptr;
            // The first line index among all the lines, and the lines (lattice points) of
            // each view.
            long first = 0;
            std::vector<long> view_first;
            long points = 0;
            // The factor that makes the lattice's powers sum to the declared power.
            Colour scale{1.0, 1.0, 1.0};
            // An image pencil's lattice (false: a pencil's own, whose lines that meet a flat mirror
            // piece with an image are not followed).
            bool image = false;
        };
        std::vector<Lattice> lattices;
        if (use_pencils) {
            read2::Raster raster;
            raster.lamp = true;
            const PencilMode mode = counts.pencil_first == PencilFirst::RASTER ? PencilMode::RASTER : PencilMode::LINES;
            if (reuse && reuse->pilot_raster && mode == PencilMode::LINES && !reuse->prepared.valid())
                reuse->prepared = lamp_device::enabled() ? lamp_device::prepare_lamp(carrier) : read2::prepare_lamp(carrier);
            if (reuse && mode == PencilMode::RASTER && reuse->prepared.valid())
                raster = reuse->prepared.get();
            // What the maps make of the carrier alone is made once for all of them.
            PencilWork work;
            if (mode == PencilMode::RASTER) {
                std::vector<PencilDescription> descriptions;
                for (const LampPencil& lp : all_pencils) {
                    descriptions.push_back(lp.pencil);
                }
                announce_maps("the pencils' maps", descriptions, comparison,
                              static_cast<int>(numerics().pencil_lattice_side_max), carrier.count());
            }
            lamp_device::Builder device_maps(true);
            if (lamp_device::enabled() && mode == PencilMode::RASTER) {
                device_maps.adopt(raster);
            }
            for (std::size_t q = 0; q < all_pencils.size(); ++q) {
                LampPencil& lp = all_pencils[q];
                if (lp.cell < 0 || lp.cell >= carrier.count() ||
                    !carries_rays(carriers[static_cast<std::size_t>(lp.cell)])) {
                    throw std::invalid_argument("lamp side: a pencil names a cell whose source is not in the RAYS "
                                                "carrier");
                }
                // EVERY PENCIL IS OFFSET BY A KEY: its lattice is shifted along both coordinates
                // by a fraction of half a cell keyed by (stream, cell, pencil), and has one more
                // border row and column, so no two pencils (and no two runs of other streams) put
                // their cells on the same places and an edge is aliased the same way by none.
                lp.pencil.border = true;
                lp.pencil.shift_a = 2.0 * keyed_uniform(counts.stream, static_cast<std::uint64_t>(lp.cell),
                                                        static_cast<std::uint64_t>(q), PURPOSE_PENCIL_SHIFT_A) -
                                    1.0;
                lp.pencil.shift_b = 2.0 * keyed_uniform(counts.stream, static_cast<std::uint64_t>(lp.cell),
                                                        static_cast<std::uint64_t>(q), PURPOSE_PENCIL_SHIFT_B) -
                                    1.0;
                PencilMap map;
                if (!(mode == PencilMode::RASTER && lamp_device::enabled() &&
                      device_maps.build(carrier, make_pencil(lp.pencil), &out.map_counts, &map, lp.cell,
                                        lp.source_pencil))) {
                    map = read2::enabled() && mode == PencilMode::RASTER
                              ? raster.build(carrier, make_pencil(lp.pencil), &out.map_counts)
                              : make_map(carrier, make_pencil(lp.pencil), mode, &out.map_counts, true, nullptr, &work);
                }
                // THE LATTICE'S SIDE FOLLOWS WHAT THE PENCIL SEES: from the side the rule of 6.6
                // gives (the lower bound) the side is doubled while the share of boundary cells
                // among the lit cells is above `pencil_boundary_share`, up to
                // `pencil_lattice_side_max`.
                if (comparison && mode == PencilMode::RASTER) {
                    const int cap = static_cast<int>(numerics().pencil_lattice_side_max);
                    while (lp.pencil.size < cap && boundary_share(map) > numerics().pencil_boundary_share) {
                        lp.pencil.size = std::min(cap, 2 * lp.pencil.size);
                        map = make_map(carrier, make_pencil(lp.pencil), mode, &out.map_counts, true, nullptr, &work);
                    }
                }
                out.light_maps.push_back({lp.cell, q, std::move(map), lp.source_pencil});
            }
        }
        // The image pencils of the flat mirrors the pencils' lines meet (above): their own
        // lattices, beside the pencils', for the lamp end's lines only (the read does not look
        // them up).
        ImageSet images;
        if (use_pencils && counts.pencil_first == PencilFirst::RASTER) {
            images = make_images(carrier, all_pencils, out.light_maps, &out.map_counts, counts.stream);
        }
        const std::vector<lamp_detail::SourcePlan> plans =
            lamp_detail::plan_sources(carrier, counts.lines, counts.direction_side, &carriers,
                                      use_pencils ? &covered : nullptr, use_pencils ? &rest_only : nullptr);
        long total = 0;
        for (const lamp_detail::SourcePlan& p : plans) {
            total += p.of;
        }
        const long ordinary = total;
        const bool keep_pilot = reuse && reuse->pilot_raster && gpu_default_on("BOLT_READ2_PILOT");
        if (reuse && (keep_pilot || read2::flag("BOLT_READ2_LIGHT")) && !comparison && !BOLT_RASTER_CONSTRUCTION &&
            use_pencils && (!ordinary || keep_pilot) && unknowns <= INT_MAX / 4 && !QueryLedger::active) {
            if (counts.pencil_first == PencilFirst::LINES) {
                reuse->pencil_only = true;
                if (keep_pilot)
                    reuse->pilot_plans = plans;
            } else if (reuse->pilot && reuse->pencil_only && images.maps.empty() && !images.pieces &&
                       (!keep_pilot || read2::identical_plans(reuse->pilot_plans, plans))) {
                read2::LampLog log;
                lamp_detail::Follower probe(carrier, scene, locators, channels, counts, nullptr, true);
                probe.record_flux(&log);
                if (read2::same_lamp_walk(*reuse->pilot, out, probe, log)) {
                    auto& saved = *reuse->pilot;
                    saved.light_maps = std::move(out.light_maps);
                    saved.map_counts = out.map_counts;
                    read2::release_crossings(saved);
                    std::printf("READ2_LIGHT reused_lines=%ld\n", saved.ledger.lines);
                    return std::move(saved);
                }
            }
        } else if (reuse) {
            reuse->pencil_only = false;
        }
        for (std::size_t q = 0; q < out.light_maps.size(); ++q) {
            Lattice l;
            l.cell = out.light_maps[q].cell;
            l.description = &all_pencils[out.light_maps[q].pencil].pencil;
            l.map = &out.light_maps[q].map;
            l.first = total;
            l.scale = pencil_power_scale(*l.description, l.map->pencil);
            for (const PencilView& v : l.map->pencil.views) {
                l.view_first.push_back(l.points);
                l.points += static_cast<long>(v.width) * v.height;
            }
            total += l.points;
            lattices.push_back(std::move(l));
        }
        for (std::size_t k = 0; k < images.maps.size(); ++k) {
            Lattice l;
            l.cell = images.cells[k];
            l.description = images.descriptions[k].get();
            l.map = images.maps[k].get();
            l.image = true;
            l.first = total;
            l.scale = pencil_power_scale(*l.description, l.map->pencil);
            for (const PencilView& v : l.map->pencil.views) {
                l.view_first.push_back(l.points);
                l.points += static_cast<long>(v.width) * v.height;
            }
            total += l.points;
            lattices.push_back(std::move(l));
        }
        time.lap(maps);
        const long blocks = (total + lamp_detail::BLOCK_LINES - 1) / lamp_detail::BLOCK_LINES;

        lamp_detail::SequenceMap sequence_map;
        Colour landed{};
        std::string error;
        // The lines that leave a cell after a field-law event, stopped there (stage 0: the
        // sources' own lines), in the lines' order.
        std::vector<lamp_detail::ExitRecord> records;
        // The lines of one block of the lamp end: the main pass's, and the pilot's that records the
        // arriving bundles of the events with a row (`events` not null: the pilot's records, the bundle
        // of a line being its source's cell).
        // `events` not null: the PILOT, which follows a regular sub-lattice of EVERY bundle's lines (a
        // pencil's lattice: every second point along both sides; a source's ordinary lines: every
        // fourth; a bundle of fewer than four lines whole), so that no bundle is unseen.
#ifdef BOLT_LIGHT_WAVE
        read2::LightInputs wave;
#endif
        const auto follow_block = [&](lamp_detail::Follower& follower, long block,
                                      std::vector<lamp_detail::EventRecord>* events,
                                      long stride = lamp_detail::BLOCK_LINES) {
            const long end = std::min(total, (block + 1) * stride);
            std::size_t s = 0, q = 0;
            for (long g = block * stride; g < end; ++g) {
                if (g >= ordinary) {
                    // A lattice point of a pencil: its first segment is the map's.
                    while (g >= lattices[q].first + lattices[q].points) {
                        ++q;
                    }
                    const Lattice& l = lattices[q];
                    follower.image_source = l.image;
                    const long k = g - l.first;
                    std::size_t view = l.view_first.size() - 1;
                    while (l.view_first[view] > k) {
                        --view;
                    }
                    const PencilView& v = l.map->pencil.views[view];
                    const long local = k - l.view_first[view];
                    const int i = static_cast<int>(local % v.width), j = static_cast<int>(local / v.width);
                    if (events != nullptr && l.points >= 4 && (i % 2 != 0 || j % 2 != 0)) {
                        continue;
                    }
                    const Colour raw = pencil_point_power(*l.description, v, i, j);
                    const Colour power{raw.x * l.scale.x, raw.y * l.scale.y, raw.z * l.scale.z};
                    if (!(power.x > 0.0 || power.y > 0.0 || power.z > 0.0)) {
                        // A lattice point that carries no light is no line.
                        continue;
                    }
                    const PencilHit& hit = l.map->at(view, i, j);
                    bool skip = false;
                    Colour skip_reflectance{};
                    if (!l.image && q < images.skips.size() && hit.kind != PencilHit::Kind::NONE && hit.cell >= 0 &&
                        hit.key_known) {
                        const auto found = images.skips[q].find({hit.cell, hit.key});
                        if (found != images.skips[q].end()) {
                            skip = true;
                            skip_reflectance = found->second;
                        }
                    }
                    if (skip) {
                        // A flat mirror piece with an image pencil: the image's lines
                        // carry what it reflects; the line is booked, what the mirror
                        // absorbs of it (1 - reflectance) is its share of the emission.
                        follower.book_mirror_skip(power, skip_reflectance);
                        continue;
                    }
                    int hit_cell = hit.kind == PencilHit::Kind::NONE ? -1 : hit.cell;
                    if (hit_cell >= 0 && !carrier.cell(hit_cell).geometry.has_region()) {
                        hit_cell = -1;
                    }
                    // The key of a lattice's line: the stream, the cell, the lattice (several
                    // pencils of one cell, and the cell's ordinary lines, never share a key)
                    // and the point.
                    const std::uint64_t line_key =
                        mix64(mix64(mix64(counts.stream ^ static_cast<std::uint64_t>(l.cell)) ^
                                    (0x70656e63696cULL + static_cast<std::uint64_t>(q))) ^
                              static_cast<std::uint64_t>(k));
                    if (events) {
                        follower.record_events(events, l.cell);
                    }
                    // The lines of the lattice as functions of its coordinates, and the cell this
                    // line stands for (its rectangle of lattice coordinates, cut to the face): the
                    // quad (A5) and the footprint (the line's beam) are of that cell.
                    const lamp_detail::LatticeLines lattice_lines{
                        [&v](Real a, Real b) { return std::make_pair(v.start(a, b), v.direction(a, b)); },
                        [&v](Real a, Real b) {
                            return v.kind == PencilKind::PERSPECTIVE ? std::pow(dot(v.direction(a, b), v.forward), 3.0)
                                                                     : Real(1.0);
                        },
                        [&carrier, &l, &v, view](Vec3 origin) {
                            return v.kind == PencilKind::PERSPECTIVE
                                       ? (view < l.map->origin_cell.size() ? l.map->origin_cell[view] : -1)
                                       : carrier.inside(origin);
                        },
                        [&v](Real a0, Real a1, Real b0, Real b1) {
                            // THE BEAM of the cell: a parallel pencil's cell is the parallelogram of its
                            // two half sides across the lines, constant along them; a point pencil's
                            // is nothing at its origin and grows with the distance by the angular
                            // cell (the change of the unit direction across the cell, taken
                            // perpendicular to the cell's central direction).
                            lamp_detail::LatticeBeam beam;
                            if (v.kind == PencilKind::PARALLEL) {
                                beam.u = (a1 - a0) * v.ax;
                                beam.v = (b1 - b0) * v.ay;
                            } else {
                                const Real am = 0.5 * (a0 + a1), bm = 0.5 * (b0 + b1);
                                const Vec3 centre = v.direction(am, bm);
                                const Vec3 du = v.direction(a1, bm) - v.direction(a0, bm);
                                const Vec3 dv = v.direction(am, b1) - v.direction(am, b0);
                                beam.growth_u = du - dot(du, centre) * centre;
                                beam.growth_v = dv - dot(dv, centre) * centre;
                            }
                            return beam;
                        }};
                    const Real ca = v.coord_a(static_cast<Real>(i)), cb = v.coord_b(static_cast<Real>(j));
                    const Real cell_a0 = std::max(ca - v.half_a(), Real(-1.0)),
                               cell_a1 = std::min(ca + v.half_a(), Real(1.0)),
                               cell_b0 = std::max(cb - v.half_b(), v.b_lo), cell_b1 = std::min(cb + v.half_b(), v.b_hi);
                    const lamp_detail::LatticeBeam cell_beam = lattice_lines.beam(cell_a0, cell_a1, cell_b0, cell_b1);
                    // A5 (7.2): a lattice cell whose centre line turns before it lands is
                    // laid over the quad of its four corners' landing points.
                    const Vec3 origin = v.start(i, j), direction = v.direction(i, j);
                    auto entry = follower.map_entry(hit_cell, origin, direction);
                    if (BOLT_RASTER_CONSTRUCTION && counts.pencil_first == PencilFirst::RASTER &&
                        hit.kind == PencilHit::Kind::SURFACE && hit.key_known && entry.face >= 0) {
                        entry.hint = hit.key;
                    }
                    const bool probe = numerics().quad_split_depth >= 0.0;
                    bool terminal = false;
#ifdef BOLT_LIGHT_WAVE
                    if (wave.collecting) {
                        wave.enter(g, carrier, hit_cell, origin, direction, power, line_key, entry);
                        continue;
                    }
                    terminal = wave.terminal(g, follower, probe);
#endif
                    const bool laid =
                        probe && !terminal &&
                        follower.lay_lattice_cell(l.cell, power, line_key, lattice_lines, cell_a0, cell_a1, cell_b0,
                                                  cell_b1, hit_cell, origin, direction, entry);
                    Real limit = entry.t;
                    if (!laid) {
                        if (probe && hit_cell >= 0 && !BOLT_RASTER_CONSTRUCTION) {
                            entry = follower.map_entry(hit_cell, origin, direction);
                        } else if (probe && hit_cell >= 0) {
                            if (auto* work = query_counts()) {
                                ++work->lamp_entry_reuse;
                            }
                        }
                        limit = follower.follow_hit(l.cell, power, origin, direction, hit_cell, line_key, entry,
                                                    &cell_beam);
                        follower.prepared = nullptr;
                    }
                    if (limit >= 0.0 && view < l.map->crossing_first.size()) {
                        // The faces the line crossed before it met what it met.
                        const std::vector<int>& first = l.map->crossing_first[view];
                        const std::vector<PencilCrossing>& list = l.map->crossing_list[view];
                        const std::size_t point = static_cast<std::size_t>(local);
                        follower.cross_first(list.data() + first[point], list.data() + first[point + 1], hit_cell,
                                             limit, direction, power);
                    }
                    continue;
                }
                while (g >= plans[s].first + plans[s].of) {
                    ++s;
                }
                const lamp_detail::SourcePlan& plan = plans[s];
                const long k = g - plan.first;
                if (events != nullptr && plan.of >= 4 && k % 4 != 0) {
                    continue;
                }
                const Line line =
                    lamp_detail::source_line(carrier.cell(plan.cell), plan, k, counts.direction_side, counts.stream);
                if (events) {
                    follower.record_events(events, plan.cell);
                }
                follower.image_source = false;
                follower.follow(plan.cell, line,
                                mix64(mix64(counts.stream ^ static_cast<std::uint64_t>(plan.cell)) ^
                                      static_cast<std::uint64_t>(k)));
            }
        };
        // THE EVENT'S SHARE BY NEED (6.5): an event with a row is field and rays at once, and the share
        // of its field-law line that goes on as a line is the exit's rule (ray_share) applied to the
        // arriving bundle over the event's patch. The same lines are followed as a PILOT (its S and
        // ledger are discarded) recording the arriving bundles; the table of shares by (cell, piece) is
        // made from them. THE PILOT'S THINNING IS BY BUNDLE, never by block: it follows a regular
        // sub-lattice of each bundle's own lines (follow_block), so every bundle has a line in the pilot,
        // and the bundles (source cells with lines or a lattice) that have no record after it are counted
        // (`LampLedger::pilot_unseen_bundles`, printed in the stage's note; it should be 0). THE ROUNDS:
        // round 1 follows with the rows taking all (only the events a line has first are seen); an
        // event reached through the field-law line of an earlier one is a bundle of its own
        // (EVENT_BUNDLE_PER_DEPTH), seen only when the line has gone on by the earlier table; so there
        // are `event_depth` rounds, each following with the table of the one before (the default depth
        // is 1: one round), and the table is made from the last round's records, which hold every depth
        // below the round's number. `counts.event_share` >= 0 forces a constant (comparison only); with a
        // share setting other than NEEDED the table is 0 or 1.
#ifdef BOLT_LIGHT_WAVE
        if (reuse && read2::flag("BOLT_READ2_LIGHT") && !read2::flag("BOLT_READ2_HOST") && !answer_tap() &&
            ordinary == 0 && total >= 32 && total <= 4096 && numerics().walk_cut_weight < 1) {
            wave.collecting = true;
            wave.input.resize(total);
            lamp_detail::Follower collect(carrier, scene, locators, channels, counts, nullptr, true);
            follow_block(collect, 0, nullptr, total);
            wave.run(carrier, reuse->light);
        }
#endif
        lamp_detail::EventShares event_table;
        if (counts.event_share >= 0.0) {
            event_table.forced = counts.event_share;
        } else if (counts.share == ShareSetting::NEEDED) {
            std::vector<lamp_detail::EventRecord> pooled;
            std::vector<std::unique_ptr<SubCells>> temporary;
            const auto& event_sub = get_sub(temporary, true);
            const int rounds = std::max(1, counts.event_depth);
            for (int round = 0; round < rounds; ++round) {
                // The thinning key uses the original lattice ordinal. Gathering
                // chunks in order preserves the event table's input sequence.
                const bool batched = reuse && total <= 4096 &&
                                     (read2::flag("BOLT_READ2_LIGHT") || gpu_default_on("BOLT_READ2_FOOTPRINT"));
                const long stride = batched ? read2::batch_lines : lamp_detail::BLOCK_LINES;
                const long chunks = (total + stride - 1) / stride;
                std::vector<std::vector<lamp_detail::EventRecord>> by_block(static_cast<std::size_t>(chunks));
                std::string pilot_error;
                const lamp_detail::EventShares* previous = round == 0 ? nullptr : &event_table;
                long long dispatched = 0;
#pragma omp parallel reduction(+ : dispatched)
                {
                    lamp_detail::Follower pilot(carrier, scene, locators, channels, counts, nullptr, reuse != nullptr);
                    if (previous != nullptr) {
                        pilot.set_event_shares(previous);
                    }
#pragma omp for schedule(dynamic, 1)
                    for (long block = 0; block < chunks; ++block) {
                        try {
                            follow_block(pilot, block, &by_block[static_cast<std::size_t>(block)], stride);
                        } catch (const std::exception& e) {
#pragma omp critical(lamp_side_error)
                            if (pilot_error.empty()) {
                                pilot_error = e.what();
                            }
                        }
                    }
                    dispatched += pilot.take_ledger().dispatched;
                }
                out.ledger.dispatched += dispatched;
                out.ledger.pilot_dispatches += dispatched;
                if (!pilot_error.empty()) {
                    throw std::invalid_argument(pilot_error);
                }
                pooled.clear();
                for (std::vector<lamp_detail::EventRecord>& v : by_block) {
                    for (lamp_detail::EventRecord& r : v) {
                        pooled.push_back(std::move(r));
                    }
                }
                event_table = lamp_detail::make_event_shares(carrier, scene, pooled, counts.share, event_sub, receiver);
            }
            // The bundles with lines and no record.
            std::vector<char> has_lines(static_cast<std::size_t>(carrier.count()), 0), seen(has_lines);
            for (const lamp_detail::SourcePlan& p : plans) {
                has_lines[static_cast<std::size_t>(p.cell)] = 1;
            }
            for (const Lattice& l : lattices) {
                has_lines[static_cast<std::size_t>(l.cell)] = 1;
            }
            for (const lamp_detail::EventRecord& r : pooled) {
                const int bundle = r.bundle % lamp_detail::EVENT_BUNDLE_PER_DEPTH;
                if (bundle >= 0 && bundle < carrier.count()) {
                    seen[static_cast<std::size_t>(bundle)] = 1;
                }
            }
            for (std::size_t c = 0; c < has_lines.size(); ++c) {
                out.ledger.pilot_unseen_bundles += has_lines[c] && !seen[c] ? 1 : 0;
            }
        } else {
            const std::vector<std::unique_ptr<SubCells>> none;
            event_table = lamp_detail::make_event_shares(carrier, scene, {}, counts.share, none, nullptr);
        }
        if (reuse && gpu_default_on("BOLT_READ2_DEPOSIT") && total >= 32 && total <= 4096 && unknowns <= INT_MAX / 4) {
            read2::lamp_jobs(total, carrier, scene, locators, channels, counts, event_table, follow_block, out,
                             sequence_map, landed, records);
        } else {
#pragma omp parallel
            {
                lamp_detail::Follower follower(carrier, scene, locators, channels, counts, nullptr, reuse != nullptr);
                follower.set_event_shares(&event_table);
                std::vector<lamp_detail::ExitRecord> block_records;
                follower.record_exits(&block_records);
#pragma omp for ordered schedule(dynamic, 1)
                for (long block = 0; block < blocks; ++block) {
                    try {
                        follow_block(follower, block, nullptr);
                    } catch (const std::exception& e) {
#pragma omp critical(lamp_side_error)
                        if (error.empty()) {
                            error = e.what();
                        }
                    }
#pragma omp ordered
                    {
                        follower.merge_into(&out, &sequence_map, &landed);
                        for (lamp_detail::ExitRecord& r : block_records) {
                            records.push_back(std::move(r));
                        }
                        block_records.clear();
                    }
                }
            }
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        // The stages (6.6): every stopped line is shared by ray_share, the beam one source's
        // lines of the stage in an out-entry: (1 - r) w is laid on the out-entry (S), r w goes
        // on as the line to its next exit after a field-law event, the next stage.
        time.lap(follow);
        const auto& sub = get_sub(local.sub, counts.share == ShareSetting::NEEDED && (!reuse || !records.empty()));
        // The landing rule (5.2): where an exit line lands one step on, and the fine content there.
        std::unique_ptr<Lander> landing;
        if (counts.share == ShareSetting::NEEDED && fine) {
            bool any = false;
            for (const Real f : *fine) {
                any = any || f > 0.0;
            }
            if (any) {
                landing = std::make_unique<Lander>(carrier, scene, channels);
            }
        }
        for (int stage = 0; !records.empty(); ++stage) {
            std::vector<int> key(records.size());
            for (std::size_t i = 0; i < records.size(); ++i) {
                key[i] = records[i].p.source;
            }
            std::vector<Real> r =
                lamp_detail::stage_shares(records, key, counts.share, sub, receiver, &out.shares.r, stage);
            if (landing) {
                // The line goes on whole by the fine content of the in-entry it lands on:
                // r_line = f + (1 - f) r.
                const long records_n = static_cast<long>(records.size());
                long probes = 0;
#pragma omp parallel for schedule(static) reduction(+ : probes)
                for (long i = 0; i < records_n; ++i) {
                    const lamp_detail::ExitRecord& x = records[static_cast<std::size_t>(i)];
                    if (!scene.table.can_continue(x.out)) {
                        continue;
                    }
                    ++probes;
                    const int in = landing->in_entry(x.p.cell, x.face, x.st, x.p.point, x.p.direction, x.p.key);
                    if (in >= 0) {
                        const Real f = (*fine)[static_cast<std::size_t>(in)];
                        r[static_cast<std::size_t>(i)] = f + (1.0 - f) * r[static_cast<std::size_t>(i)];
                    }
                }
                out.ledger.dispatched += probes;
            }
            for (std::size_t i = 0; i < records.size(); ++i) {
                const Colour field = (1.0 - r[i]) * records[i].p.weight;
                const std::size_t g = static_cast<std::size_t>(records[i].out);
                out.S[g] = out.S[g] + field;
                if (counts.want_flight && records[i].p.before_response()) {
                    out.first_exit[g] = out.first_exit[g] + field;
                }
                out.ledger.s_exits = out.ledger.s_exits + field;
            }
            std::vector<lamp_detail::ExitRecord> next;
            const long n = static_cast<long>(records.size());
            const long record_blocks = (n + lamp_detail::BLOCK_LINES - 1) / lamp_detail::BLOCK_LINES;
#pragma omp parallel
            {
                lamp_detail::Follower follower(carrier, scene, locators, channels, counts, nullptr, reuse != nullptr);
                follower.set_event_shares(&event_table);
                std::vector<lamp_detail::ExitRecord> block_records;
                follower.record_exits(&block_records);
#pragma omp for ordered schedule(dynamic, 1)
                for (long block = 0; block < record_blocks; ++block) {
                    try {
                        const long end = std::min(n, (block + 1) * lamp_detail::BLOCK_LINES);
                        for (long i = block * lamp_detail::BLOCK_LINES; i < end; ++i) {
                            follower.follow_exit(records[static_cast<std::size_t>(i)],
                                                 r[static_cast<std::size_t>(i)] *
                                                     records[static_cast<std::size_t>(i)].p.weight);
                        }
                    } catch (const std::exception& e) {
#pragma omp critical(lamp_side_error)
                        if (error.empty()) {
                            error = e.what();
                        }
                    }
#pragma omp ordered
                    {
                        follower.merge_into(&out, &sequence_map, &landed);
                        for (lamp_detail::ExitRecord& x : block_records) {
                            next.push_back(std::move(x));
                        }
                        block_records.clear();
                    }
                }
            }
            if (!error.empty()) {
                throw std::invalid_argument(error);
            }
            records = std::move(next);
        }
        // What the lamp end needed of a map and the read does not (the faces its lines crossed before
        // their first meeting) is released: a map keeps what the read looks up.
        if (!keep_pilot || counts.pencil_first != PencilFirst::LINES || !reuse->pencil_only)
            read2::release_crossings(out);
        // The sequences: in the order of their cells, landings by sequence and
        // in-entry (the map's order).
        out.sequences.landed = landed;
        for (const auto& [sequence, entries] : sequence_map) {
            const int index = static_cast<int>(out.sequences.sequences.size());
            out.sequences.sequences.push_back(sequence);
            for (const auto& [entry, power] : entries) {
                out.sequences.landings.push_back({index, entry, power});
            }
        }
        time.lap(stages);
        if (reuse && read2::flag("BOLT_READ2_DETAIL"))
            std::printf("READ2_LAMP_MS lines=%ld unknowns=%zu setup=%.3f maps=%.3f follow=%.3f stages=%.3f "
                        "steps=%ld dispatched=%lld events=%ld points=%ld quads=%ld splits=%ld leaves=%ld\n",
                        out.ledger.lines, unknowns, setup, maps, follow, stages, out.ledger.steps,
                        out.ledger.dispatched, out.ledger.events, out.ledger.pencil_points, out.ledger.quads,
                        out.ledger.quad_splits, out.ledger.quad_points);
        return out;
    }

    SequenceSummary summarize(const LampSequences& sequences) {
        SequenceSummary s;
        s.sequences = static_cast<int>(sequences.sequences.size());
        s.power.assign(sequences.sequences.size(), 0.0);
        s.entries.assign(sequences.sequences.size(), 0);
        for (const LampSequences::Landing& l : sequences.landings) {
            const std::size_t k = static_cast<std::size_t>(l.sequence);
            s.power[k] += (l.power.x + l.power.y + l.power.z) / 3.0;
            s.entries[k] += 1;
            s.total += (l.power.x + l.power.y + l.power.z) / 3.0;
        }
        s.landed = (sequences.landed.x + sequences.landed.y + sequences.landed.z) / 3.0;
        s.share = s.landed > 0.0 ? s.total / s.landed : 0.0;
        return s;
    }

    std::vector<LampSide::LightMap> read_light_maps(const Carrier& carrier, const AssembledScene& scene,
                                                    const LampCounts& counts,
                                                    const std::vector<SourceCarrier>& carriers,
                                                    std::vector<LampSide::LightMap> lamp_maps, PencilCounts* made,
                                                    bool field_only, std::vector<LampSide::LightMap>* ready) {
#ifdef BOLT_LIGHT_WAVE
        // Short builders contend with the maps worker. Midpoint of the
        // measured 692087 and 1915629 landed table directions.
        const char* preload = gpu_setting("BOLT_KEPT_PRELOAD", scene.table.counts.directions >= 1303858 ? "1" : "0");
        if (field_only && read2::enabled() && gpu_default_on("BOLT_GPU_KEPT3") && preload && !std::strcmp(preload, "1"))
            resident::preload();
#endif
        const PieceScale pieces = piece_scale(scene);
        const int cap = static_cast<int>(numerics().pencil_lattice_side_max);
        PencilWork work;
        read2::Raster raster;
        lamp_device::Builder device_maps(false);
        // The lamp end's maps by (cell, place of the pencil in the cell's declared pencils): the lamp
        // end recorded which pencils it took (lamp_takes_pencil, its one test), and the read's maps
        // are made for the others, so the k-th map of a cell is the k-th of its pencils whatever the
        // test said. A pencil given to the lamp end from outside (no place) is not a pencil of the cell
        // and has no map in the read's list.
        std::map<std::pair<int, std::size_t>, std::size_t> by_source;
        for (std::size_t i = 0; i < lamp_maps.size(); ++i) {
            if (lamp_maps[i].source_pencil != static_cast<std::size_t>(-1)) {
                by_source[{lamp_maps[i].cell, lamp_maps[i].source_pencil}] = i;
            }
        }
        const auto early_candidate = [](const UnifiedCell& cell, const SourcePencil& sp) {
            return sp.in_field || !cell.source.emitter_groups.empty();
        };
        // The maps made for the read are said before they are made (the same line as the lamp end's).
        {
            std::vector<PencilDescription> descriptions;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                const SourceCarrier k = carriers[static_cast<std::size_t>(c)];
                for (std::size_t q = 0; q < cell.source.pencils.size(); ++q) {
                    const SourcePencil& sp = cell.source.pencils[q];
                    if (by_source.count({c, q}) != 0 || k == SourceCarrier::NONE ||
                        (field_only && !early_candidate(cell, sp)) ||
                        (ready && !ready->empty() && early_candidate(cell, sp))) {
                        continue;
                    }
                    descriptions.push_back(
                        describe_pencil(sp, std::min(cap, pencil_size(sp, pencil_points_to_resolve(sp, pieces)))));
                }
            }
            if (!descriptions.empty()) {
                announce_maps("the read's maps", descriptions, false, cap, carrier.count());
            }
        }
        std::vector<LampSide::LightMap> out;
        std::size_t next = 0;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const SourceCarrier k = carriers[static_cast<std::size_t>(c)];
            for (std::size_t q = 0; q < cell.source.pencils.size(); ++q) {
                const SourcePencil& sp = cell.source.pencils[q];
                // The lamp end took the pencil and made its map: it is the read's map too.
                const auto taken = by_source.find({c, q});
                if (taken != by_source.end()) {
                    LampSide::LightMap m = std::move(lamp_maps[taken->second]);
                    m.pencil = q;
                    out.push_back(std::move(m));
                    continue;
                }
                if (k == SourceCarrier::NONE || (field_only && !early_candidate(cell, sp))) {
                    continue;
                }
                // Early rasters retain cell and source order. The real lamp
                // and carrier decisions above always take precedence.
                if (ready && early_candidate(cell, sp)) {
                    while (next < ready->size() &&
                           std::tie((*ready)[next].cell, (*ready)[next].pencil) < std::tie(c, q))
                        ++next;
                    if (next < ready->size() && (*ready)[next].cell == c && (*ready)[next].pencil == q) {
                        out.push_back(std::move((*ready)[next++]));
                        continue;
                    }
                }
                // A pencil of the field form (an area lamp's bin at the piece's centroid, a node of
                // the sky): its map for the read, by raster, once, no crossings of faces (nothing is
                // laid from it), the lattice the rule of the pieces' size gives, offset by a key.
                SourcePencil world = sp;
                world.origin = cell.placement.to_world(sp.origin);
                world.centre = cell.placement.to_world(sp.centre);
                world.axis = cell.placement.to_world_direction(sp.axis);
                PencilDescription d =
                    describe_pencil(world, std::min(cap, pencil_size(sp, pencil_points_to_resolve(sp, pieces))));
                d.border = true;
                d.shift_a = 2.0 * keyed_uniform(counts.stream ^ 0x7265616471ULL, static_cast<std::uint64_t>(c),
                                                static_cast<std::uint64_t>(q), PURPOSE_PENCIL_SHIFT_A) -
                            1.0;
                d.shift_b = 2.0 * keyed_uniform(counts.stream ^ 0x7265616471ULL, static_cast<std::uint64_t>(c),
                                                static_cast<std::uint64_t>(q), PURPOSE_PENCIL_SHIFT_B) -
                            1.0;
                PencilMap map;
                if (lamp_device::enabled()) {
                    device_maps.defer(make_pencil(d), c, q, out.size());
                } else {
                    map = read2::enabled() ? raster.build(carrier, make_pencil(d), made)
                                           : make_map(carrier, make_pencil(d), PencilMode::RASTER, made, false, nullptr,
                                                      &work);
                }
                out.push_back({c, q, std::move(map)});
            }
        }
        for (auto& [slot, lattice] : device_maps.run(carrier, out, made)) {
            out[slot].map = read2::enabled() ? raster.build(carrier, lattice, made)
                                             : make_map(carrier, lattice, PencilMode::RASTER, made, false, nullptr, &work);
        }
        return out;
    }

}  // namespace bolt
