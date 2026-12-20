#include <cstdio>
#include <set>
#include <cstdlib>
#include "bolt/unified/answer_export.hpp"
#include "bolt/unified/answer_light.hpp"
#include "bolt/core/fast.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>

#include "region_content.hpp"
#include "bolt/xport/views.hpp"
#include "bolt/unified/answer_batch.hpp"
#include "bolt/unified/answer_tap.hpp"
#include "bolt/frontend/triangles/footprint.hpp"
#include "region_emitters.hpp"
#include "region_medium.hpp"
#include "surface_event.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/medium.hpp"

namespace bolt {
    namespace xport {
        template <class Parts>
        void Access::base(const Parts& p, BaseV* out) {
            out->present = true;
            out->origin = p.content.origin();
            out->tolerance = p.content.tolerance_;
            out->pieces = p.content.pieces();
            out->in_face = p.content.in_face_;
            out->partial = p.content.partial_;
            // (the tree is a member of the content, or made at its first reading and read through tree(); its members are private, or read through accessors)
            const auto& tree = [&]() -> const auto& {
                if constexpr (requires { p.content.tree(); }) {
                    return p.content.tree();
                } else {
                    return p.content.tree_;
                }
            }();
            if constexpr (requires { tree.members(); }) {
                out->tree_members = tree.members();
            } else {
                out->tree_members = tree.members_;
            }
            const auto& tree_nodes = [&]() -> const auto& {
                if constexpr (requires { tree.nodes(); }) {
                    return tree.nodes();
                } else {
                    return tree.nodes_;
                }
            }();
            for (const auto& n : tree_nodes) {
                out->tree_nodes.push_back({n.lo, n.hi, n.first, n.count, n.second});
            }
            const auto& set = *p.emitters;
            for (const auto& e : set.list_) {
                EmitterV v;
                v.piece = e.piece;
                v.radiance = e.radiance;
                v.area = e.area;
                v.back = e.back ? 1 : 0;
                v.p = e.p;
                v.normal = e.normal;
                out->emitters.push_back(v);
            }
            out->cumulative = set.cumulative_;
            out->share = set.share_;
            out->total = set.total_;
            for (const auto& n : set.nodes_) {
                out->emitter_nodes.push_back({n.lo, n.hi, n.share_min, n.per_area_min, n.left, n.right, n.first, n.count});
            }
            out->emitter_order = set.order_;
            for (const auto& face : p.bodies) {
                std::vector<BodyV> list;
                for (const auto& b : face) {
                    list.push_back({b.material, b.section});
                }
                out->bodies.push_back(std::move(list));
            }
            out->has_medium = p.medium ? 1 : 0;
            out->toward_gap = p.toward_gap;
        }
    }  // namespace xport


    namespace {

        using namespace detail;

        // The region as unified geometry in the cell's frame: each face its rectangle (the
        // region's own, origin and axes), its polygon, its grid by the rule of section 3
        // (one side for the whole cell: the largest extent of any face along either of its
        // axes over n; max(1, round(extent / side)) cells along each), its blocked set and
        // its in-plane footprint.
        CellGeometry region_geometry(const Region& region, Vec3 origin, int n, int K, std::vector<ConvexSet> blocked,
                                     std::vector<ConvexSet> footprint) {
            CellGeometry g;
            g.K = K;
            Real largest = 0.0;
            for (int f = 0; f < region.face_count(); ++f) {
                const RegionFace rf = region.face(f);
                largest = std::max({largest, length(rf.eu), length(rf.ev)});
            }
            const Real side = largest / static_cast<Real>(n);
            for (int f = 0; f < region.face_count(); ++f) {
                const RegionFace rf = region.face(f);
                FaceGeometry fg;
                fg.origin = rf.origin - origin;
                fg.eu = rf.eu;
                fg.ev = rf.ev;
                fg.hand = dot(cross(rf.eu, rf.ev), rf.normal) >= 0.0 ? 1 : -1;
                fg.polygon = face_polygon_st(region, f);
                fg.grid.nu = std::max(1, static_cast<int>(std::lround(length(rf.eu) / side)));
                fg.grid.nv = std::max(1, static_cast<int>(std::lround(length(rf.ev) / side)));
                fg.blocked = std::move(blocked[static_cast<std::size_t>(f)]);
                fg.footprint = std::move(footprint[static_cast<std::size_t>(f)]);
                g.faces.push_back(std::move(fg));
            }
            return g;
        }

        std::uint64_t bits(Real r) {
            std::uint64_t w = 0;
            std::memcpy(&w, &r, sizeof(Real));
            return w;
        }

        // Equal for regions whose pieces and materials are equal in their own frames: what
        // the field part's cache shares a build by (a hash of every number that decides
        // the ray part).
        std::uint64_t content_id(const Scene& scene, const RegionContent& content, std::uint64_t others,
                                 const std::optional<MediumLaw>& medium) {
            std::uint64_t sum = others;
            content.each_read([&](int place, const Piece& pc) {
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                std::uint64_t triangle = 0;
                Vec3 parent{};
                if (pc.triangle >= 0) {
                    const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                    triangle = triangle_content_hash(t);
                    parent = t.p[0] - content.origin();
                }
                sum += mix64(piece_content_hash(pc, parent, material_content_hash(m, pc.material), triangle) ^
                             mix64(static_cast<std::uint64_t>(place)));
            });
            std::uint64_t h = mix64(0x7472692d6b696e64ULL);
            const auto add = [&h](std::uint64_t w) { h = mix64(h ^ w); };
            add(static_cast<std::uint64_t>(content.piece_count()));
            add(sum);
            if (medium) {
                for (const Real r : {medium->sigma, medium->g, medium->albedo.x, medium->albedo.y, medium->albedo.z,
                                     medium->emitted.x, medium->emitted.y, medium->emitted.z}) {
                    add(bits(r));
                }
                add(medium->sharp ? 1 : 0);
            }
            return h == 0 ? 1 : h;
        }

    }  // namespace

    bool met_from_both_sides(const Material& m) {
        return transmits(surface_kind(m)) || m.opacity.partial();
    }

    int partly_covered(const Material& m) {
        return m.opacity.mode == AlphaMode::MASK ? 2 : m.opacity.partial() ? 1 : 0;
    }

    namespace {

        // A fold of numbers into a hash.
        struct Folded {
            std::uint64_t h;
            void add(std::uint64_t w) { h = mix64(h ^ w); }
            void add(Real r) {
                std::uint64_t w = 0;
                std::memcpy(&w, &r, sizeof(Real));
                add(w);
            }
            void add(Vec3 v) {
                add(v.x);
                add(v.y);
                add(v.z);
            }
        };

    }  // namespace

    std::uint64_t triangle_content_hash(const Triangle& t) {
        Folded f{mix64(0x7472692d706172ULL)};
        f.add(t.p[1] - t.p[0]);
        f.add(t.p[2] - t.p[0]);
        for (int k = 0; k < 3; ++k) {
            const std::size_t c = static_cast<std::size_t>(k);
            f.add(t.uv[c].x);
            f.add(t.uv[c].y);
            f.add(t.normal[c]);
            f.add(t.tangent[c]);
            f.add(static_cast<Real>(t.tangent_w[c]));
        }
        return f.h;
    }

    std::uint64_t material_content_hash(const Material& m, int index) {
        Folded f{mix64(0x7472692d6d6174ULL)};
        f.add(m.rho);
        f.add(m.emitted);
        f.add(static_cast<std::uint64_t>((m.mirror ? 1 : 0) | (m.gltf ? 2 : 0)));
        f.add(m.metallic);
        f.add(m.roughness);
        f.add(static_cast<std::uint64_t>(m.base_texture + 1));
        // The material itself: every other number of it that the event reads (transmission,
        // index, attenuation, the opacity law, the coat, the normal map) is the same for
        // one material and no other; two materials of equal numbers only miss a share.
        f.add(static_cast<std::uint64_t>(index));
        return f.h;
    }

    std::uint64_t piece_content_hash(const Piece& pc, Vec3 parent, std::uint64_t material, std::uint64_t triangle) {
        Folded f{mix64(PIECE_HASH_SEED)};
        for (const Vec3& p : pc.p) {
            f.add(p);
        }
        f.add(material);
        f.add(triangle);
        f.add(parent);
        f.add(static_cast<std::uint64_t>(pc.mesh + 1));
        f.add(static_cast<std::uint64_t>((pc.two_sided ? 1 : 0) | (pc.back_across ? 2 : 0)));
        if (pc.face >= 0) {
            f.add(static_cast<std::uint64_t>(pc.face + 1));
            for (const Vec2& s : pc.st) {
                f.add(s.x);
                f.add(s.y);
            }
        }
        return f.h;
    }

    namespace {

        std::uint64_t next_serial() {
            static std::atomic<std::uint64_t> counter{1};
            return counter.fetch_add(1);
        }

    }  // namespace

    struct TriangleRegion::Parts {
        std::shared_ptr<const Scene> scene;
        int region;
        // What keeps the pieces, or null; the materials of the pieces.
        std::shared_ptr<const KeptPieces> kept;
        std::vector<int> materials;
        RegionContent content;
        std::shared_ptr<const EmitterSet> emitters;
        std::optional<MediumLaw> medium;
        // By face, the sections of the glass bodies that reach it (a line entering inside one
        // is inside that body); whether any face has one.
        std::vector<std::vector<BodySection>> bodies;
        bool has_bodies = false;
        std::uint64_t id = 0;
        // This region's serial among every region ever made in the process (never reused, whatever the addresses):
        // the part of the event memo's key that says which region a handle belongs to.
        std::uint64_t serial = next_serial();
        // Why the certificate of the source (Source::toward_complete) is not given, or "" (region_emitters.hpp).
        std::string toward_gap;

        // The pieces of a dielectric are met from both sides (the back of a closed mesh is its
        // inside): they are two-sided in the cell. A transmitting surface that is not built is
        // refused here (surface_kind throws).
        static std::vector<Piece> met_both_sides(const Scene& scene, std::vector<Piece> pieces) {
            for (Piece& pc : pieces) {
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                line_layout(m);  // refuses what is not built (a coat over a mirror, ...)
                pc.two_sided = pc.two_sided || transmits(surface_kind(m)) || m.opacity.partial();
            }
            return pieces;
        }

        // By piece, partly_covered of its material.
        static std::vector<char> partial_pieces(const Scene& scene, const std::vector<Piece>& pieces) {
            std::vector<char> out;
            out.reserve(pieces.size());
            for (const Piece& pc : pieces) {
                out.push_back(
                    static_cast<char>(partly_covered(scene.materials[static_cast<std::size_t>(pc.material)])));
            }
            return out;
        }

        // The content from the region's pieces, or from those the host has of the kept ones.
        static RegionContent content_of(const std::shared_ptr<const Scene>& scene, const std::vector<Piece>& pieces,
                                        const std::shared_ptr<const KeptPieces>& kept, int region, Vec3 origin,
                                        CellGeometry geometry, Real tolerance) {
            if (!kept) {
                return RegionContent(met_both_sides(*scene, pieces), origin, std::move(geometry), tolerance,
                                     partial_pieces(*scene, pieces), cover_function(scene, origin));
            }
            const std::size_t c = static_cast<std::size_t>(region);
            KeptPieces::Some read{kept->some[c].place, met_both_sides(*scene, kept->some[c].pieces)};
            for (Piece& pc : read.pieces) {
                for (Vec3& p : pc.p) {
                    p = p - origin;
                }
            }
            return RegionContent(
                std::move(read), kept->first[c + 1] - kept->first[c],
                [scene, kept, region](std::vector<Piece>* all, std::vector<char>* partial) {
                    *all = kept->all(region);
                    *partial = partial_pieces(*scene, *all);
                },
                origin, std::move(geometry), tolerance, cover_function(scene, origin));
        }

        // The materials of the pieces, ascending; refuses what is not built (line_layout).
        static std::vector<int> materials_of(const Scene& scene, const std::vector<Piece>& pieces,
                                             const std::shared_ptr<const KeptPieces>& kept, int region) {
            std::vector<int> out;
            if (kept) {
                out = kept->materials[static_cast<std::size_t>(region)];
            } else {
                std::vector<char> used(scene.materials.size(), 0);
                for (const Piece& pc : pieces) {
                    used[static_cast<std::size_t>(pc.material)] = 1;
                }
                for (std::size_t m = 0; m < used.size(); ++m) {
                    if (used[m]) {
                        out.push_back(static_cast<int>(m));
                    }
                }
            }
            for (const int m : out) {
                line_layout(scene.materials[static_cast<std::size_t>(m)]);
            }
            return out;
        }

        // The coverage of a piece at a point of the cell's frame.
        static std::function<Real(const Piece&, Vec3)> cover_function(const std::shared_ptr<const Scene>& scene,
                                                                      Vec3 origin) {
            return [scene, origin](const Piece& pc, Vec3 point) { return coverage_at(*scene, pc, origin, point); };
        }

        Parts(std::shared_ptr<const Scene> s, int in_cell, const std::vector<Piece>& pieces, Vec3 origin,
              CellGeometry geometry, Real tolerance, const Medium* in_region,
              std::vector<std::vector<BodySection>> in_bodies, std::shared_ptr<const KeptPieces> in_kept)
            : scene(std::move(s)), region(in_cell), kept(std::move(in_kept)),
              materials(materials_of(*scene, pieces, kept, region)),
              content(content_of(scene, pieces, kept, region, origin, std::move(geometry), tolerance)),
              emitters(std::make_shared<const EmitterSet>(*scene, content)),
              medium(in_region ? std::optional<MediumLaw>(medium_law(*in_region, content.geometry().K)) : std::nullopt),
              bodies(std::move(in_bodies)),
              id(content_id(*scene, content, kept ? kept->hash[static_cast<std::size_t>(region)] : 0, medium)) {
            for (const std::vector<BodySection>& face : bodies) {
                has_bodies = has_bodies || !face.empty();
            }
            const bool medium_emits =
                medium && (medium->emitted.x > 0.0 || medium->emitted.y > 0.0 || medium->emitted.z > 0.0);
            toward_gap = toward_gap_of(*scene, content, *emitters, medium_emits);
        }

        // THE EVENT'S STATE, made once for an event and read by every later call on it: the surface met_surface
        // builds from a handle (the texture reads, the base colour, the coverage, the coat, the shading normal, the
        // frames) and, for a metallic-roughness surface, the law prepared for its viewer (rough_prepare). A
        // one-entry memo per thread (no sharing, no lock): a hit returns the state a miss built, the same values
        // made once, stored, looked up; the references stay valid until the thread's next call of this function.
        // THE KEY IS COMPLETE: met_surface(scene, content, handle) reads (1) the scene, the region's content (its
        // pieces, its origin) and the scene's textures: all immutable for the life of the region, which the SERIAL
        // names (a counter, unique for the process: a region built at the address of a destroyed one has another
        // serial); (2) the handle's four words and nothing else of the handle (`lines`, `collision`, `carried`,
        // `narrow`, `shift`, `lattice` are the back end's and never read by it): in the key bit for bit; (3) the
        // numerics: shading_raise_fraction, shading_raise_height and shading_bend_cosine (material/shading.cpp), and
        // rough_prepare reads rough_alpha_min (alpha_of) and the law's tables, made once from numerics at the first
        // use: the four values are in the key (a program that sets other numerics between scenes does not meet an
        // old entry). Nothing else of the process is read.
        struct EventState {
            MetSurface surface;
            RoughPrepared law;
            bool has_law = false;
        };

        const EventState& event(const Handle& h) const {
            struct Key {
                std::uint64_t serial = 0;
                std::array<std::uint64_t, 4> word{};
                std::array<Real, 4> numbers{};
                bool operator==(const Key& o) const {
                    return serial == o.serial && word == o.word &&
                           std::memcmp(numbers.data(), o.numbers.data(), sizeof numbers) == 0;
                }
            };
            struct Memo {
                bool valid = false;
                Key key;
                EventState state;
            };
            static thread_local Memo memo;
            const Numerics& n = numerics();
            const Key key{serial,
                          h.word,
                          {n.shading_raise_fraction, n.shading_raise_height, n.shading_bend_cosine, n.rough_alpha_min}};
            if (memo.valid && memo.key == key) {
                return memo.state;
            }
            memo.valid = false;
            memo.state.surface = met_surface(*scene, content, h);
            memo.state.has_law = memo.state.surface.kind == SurfaceKind::ROUGH;
            if (memo.state.has_law) {
                memo.state.law =
                    rough_prepare(memo.state.surface.material, memo.state.surface.law, -1.0 * memo.state.surface.along);
            }
            memo.key = key;
            memo.valid = true;
            return memo.state;
        }
        const RoughPrepared* law_of(const EventState& e) const { return e.has_law ? &e.law : nullptr; }

        // The material of the glass body the line is inside at its start, or -1: a line that
        // enters inside the section of a body is inside it; a line that leaves a transmitting
        // surface toward its back (the side of the closed mesh's inside) is inside the body that
        // surface bounds, reflected from inside or refracted in.
        int body_at_start(const Line& line) const {
            switch (line.start) {
                case Line::Start::ENTER:
                    if (line.face >= 0 && static_cast<std::size_t>(line.face) < bodies.size()) {
                        for (const BodySection& b : bodies[static_cast<std::size_t>(line.face)]) {
                            for (const Polygon& poly : b.section) {
                                if (inside_margin(poly, line.st) > 0.0) {
                                    return b.material;
                                }
                            }
                        }
                    }
                    return -1;
                case Line::Start::LEAVE:
                    if (!is_scatter(line.handle)) {
                        const Piece& pc = content.pieces()[static_cast<std::size_t>(piece_of(line.handle))];
                        if (transmits(surface_kind(scene->materials[static_cast<std::size_t>(pc.material)])) &&
                            dot(line.direction, pc.frame.m) < 0.0) {
                            return pc.material;
                        }
                    }
                    return -1;
                case Line::Start::INSIDE:
                    return -1;
            }
            return -1;
        }

        // The first meeting of the line and what the cell answers to it.
        Answer answer(const Line& line) const {
            Meeting m;
            Vec3 start = line.origin;
#if defined(BOLT_CUDA_KEPT) || defined(BOLT_READ_GEOMETRY)
            if (line.meeting) {
                m = *line.meeting;
                if (line.start == Line::Start::ENTER)
                    start = content.geometry().faces[static_cast<std::size_t>(line.face)].point(line.st);
            } else
#endif
                switch (line.start) {
                    case Line::Start::ENTER:
                        start = content.geometry().faces[static_cast<std::size_t>(line.face)].point(line.st);
                        m = content.enter(line.face, line.st, line.direction, line.visibility_hint);
                        break;
                    case Line::Start::LEAVE:
                        m = is_scatter(line.handle) ? content.start(line.origin, line.direction)
                                                    : content.leave(piece_of(line.handle), line.origin, line.direction);
                        break;
                    case Line::Start::INSIDE:
                        // A line that starts ON a face (an emitter that lies in it looks out of the
                        // region) goes out by that face at once; it does not meet the surface it
                        // starts from.
                        m = line.face >= 0 ? content.start_on_face(line.face, line.origin, line.direction)
                                           : content.start(line.origin, line.direction);
                        break;
                }
            Answer a;
            if (medium) {
                // The medium cuts the line where its flight ends before its first meeting.
                const Real flight = flight_of(*medium, line, start);
                if (flight < m.distance) {
                    a.kind = Answer::Kind::EVENT;
                    a.distance = flight;
                    a.point = start + flight * line.direction;
                    a.handle = pack_scatter(a.point, line.direction);
                    a.lines = medium->sharp ? 1 : 0;
                    if (medium->emitted.x > 0.0 || medium->emitted.y > 0.0 || medium->emitted.z > 0.0) {
                        a.value = line.weight * medium->emitted;
                    }
                    a.visibility = {a.point, {}, {}, 1, 0};
                    return a;
                }
            }
            a.distance = m.distance;
            a.fine.passes = m.holes;
            a.fine.blocked = m.board;
            switch (m.kind) {
                case Meeting::Kind::ABSORBED:
                    a.kind = Answer::Kind::ENDED;
                    return a;
                case Meeting::Kind::EXIT:
                    a.kind = Answer::Kind::PASS;
                    a.face = m.face;
                    a.st = m.st;
                    a.point = m.point;
                    a.direction = line.direction;
                    a.weight = line.weight;
                    // A line inside a glass body takes the body's volume along its path in
                    // this cell (a surface it meets takes the same factor over the same
                    // path: the whole path inside the body is attenuated, cell after cell).
                    if (has_bodies || line.start == Line::Start::LEAVE) {
                        const int body = body_at_start(line);
                        if (body >= 0) {
                            a.weight =
                                a.weight * volume_factor(scene->materials[static_cast<std::size_t>(body)], m.distance);
                        }
                    }
                    return a;
                case Meeting::Kind::SURFACE:
                    break;
            }
            const Piece& pc = content.pieces()[static_cast<std::size_t>(m.piece)];
            const Material& mat = scene->materials[static_cast<std::size_t>(pc.material)];
            // The chain of a line inside a transmitting body: the consecutive events of such
            // surfaces since the line left the last event of another kind (it counts across the
            // events of this cell only; a pass out of the cell starts it again). A line that has
            // had the budget of them is ended, its weight booked as unresolved (a work budget:
            // total internal reflection has weight 1, nothing bounds it, nothing is absorbed).
            const bool in_body = transmits(surface_kind(mat));
            int chain = 0;
            if (in_body) {
                const int before =
                    line.start == Line::Start::LEAVE && !is_scatter(line.handle) ? chain_of(line.handle) : 0;
                if (before >= static_cast<int>(numerics().glass_chain_budget)) {
                    a.kind = Answer::Kind::ENDED;
                    a.distance = m.distance;
                    a.unresolved = line.weight;
                    return a;
                }
                chain = before + 1;
            }
            a.kind = Answer::Kind::EVENT;
            a.point = m.point;
            a.handle =
                pack_surface(pc, m.piece, m.back, m.point, line.direction, line.carries == Line::Carries::RADIANCE,
                             m.distance, chain, line_layout(mat).straight);
            a.lines = event_lines(mat);
            if (mat.emitted.x > 0.0 || mat.emitted.y > 0.0 || mat.emitted.z > 0.0) {
                a.value = surface_cover(*scene, content.pieces()[static_cast<std::size_t>(m.piece)], content.origin(),
                                        m.point, m.back) *
                          (line.weight * mat.emitted);
            }
            const Frame side = side_frame(pc.frame, m.back);
            a.visibility = {m.point, side.m, side.m, m.back ? -1 : 1, static_cast<std::uint64_t>(m.piece)};
            return a;
        }
    };

    TriangleRegion::TriangleRegion(std::shared_ptr<const Scene> scene, int region, const std::vector<Piece>& pieces,
                                   int n, int K, std::vector<ConvexSet> blocked, Real plane_tolerance,
                                   const Medium* medium, std::vector<std::vector<BodySection>> bodies,
                                   std::shared_ptr<const KeptPieces> kept) {
        if (n < 1 || K < 1) {
            throw std::invalid_argument("TriangleRegion: n and K are counts of 1 or more");
        }
        const Region& r = scene->regions.at(static_cast<std::size_t>(region));
        if (blocked.size() != static_cast<std::size_t>(r.face_count())) {
            throw std::invalid_argument("TriangleRegion: a blocked set a face");
        }
        const Vec3 origin = r.centre;
        const std::vector<ConvexSet> footprint =
            footprints(kept ? kept->some[static_cast<std::size_t>(region)].pieces : pieces, r);
        parts_ = std::make_shared<const Parts>(scene, region, pieces, origin,
                                               region_geometry(r, origin, n, K, std::move(blocked), footprint),
                                               plane_tolerance, medium, std::move(bodies), std::move(kept));
    }

    RegionArrays TriangleRegion::arrays() const {
        RegionArrays a;
        a.scene = parts_->scene;
        a.geometry = parts_->content.geometry();
        a.origin = parts_->content.origin();
        a.region = parts_->region;
        a.kept = parts_->kept;
        a.piece_count = parts_->content.piece_count();
        if (!a.kept) {
            a.pieces = parts_->content.pieces();
            a.partial = parts_->content.partial();
        }
        a.in_face = parts_->content.in_face();
        a.in_face_corners.resize(a.in_face.size());
        parts_->content.each_read([&a](int, const Piece& pc) {
            if (pc.face >= 0) {
                a.in_face_corners[static_cast<std::size_t>(pc.face)].push_back(pc.st);
            }
        });
        a.medium = parts_->medium.has_value();
        if (parts_->medium) {
            a.medium_sigma = parts_->medium->sigma;
            a.medium_g = parts_->medium->g;
            a.medium_albedo = parts_->medium->albedo;
            a.medium_sharp = parts_->medium->sharp;
        }
        a.bodies = parts_->has_bodies;
        return a;
    }

    LobeBudgetFn TriangleRegion::lobe_of() const {
        const std::shared_ptr<const Parts> p = parts_;
        // The tables of the coated budgets are made here, once, outside the parallel regions of the cell's tables.
        for (const Material& m : p->scene->materials) {
            if (m.coat.present()) {
                make_coat_tables();
                break;
            }
        }
        return [p](const Handle& h, int i, const std::vector<Vec2>& us, Colour* budget, std::vector<Colour>* raw,
                   Colour* reference, int fine) {
            if (is_scatter(h)) {
                return false;
            }
            const auto& e = p->event(h);
            return surface_lobe(e.surface, h, i, us, budget, raw, reference, fine, p->law_of(e));
        };
    }

    LobeLatticeFn TriangleRegion::lattice_of() const {
        const char* fast = fast_setting("BOLT_LAW_FAST");
        if (!fast || std::strcmp(fast, "1") != 0) {
            return {};
        }
        return [p = parts_](const Handle& h, int i, std::span<const Vec2> us, std::span<LineDraw> draws, Colour* budget,
                            std::span<Colour> raw) {
            if (is_scatter(h)) {
                return false;
            }
            const auto& e = p->event(h);
            return surface_lattice(e.surface, h, i, us, draws, budget, raw, p->law_of(e));
        };
    }

    EventPlaceFn TriangleRegion::event_place() const {
        const std::shared_ptr<const Parts> p = parts_;
        return [p](const Handle& h, EventPlace* out) {
            if (is_scatter(h)) {
                return false;
            }
            const MetSurface& s = p->event(h).surface;
            out->piece = s.piece;
            out->back = s.back;
            out->point = s.point;
            out->along = s.along;
            out->geometric_normal = s.side.m;
            out->law_normal = s.law.m;
            out->shaded = s.shaded;
            return true;
        };
    }

    LobeKernelFn TriangleRegion::lobe_kernel_of() const {
        const std::shared_ptr<const Parts> p = parts_;
        return [p](const Handle& h, int line, Vec3 w, LobeKernel* out) {
            if (is_scatter(h)) {
                return false;
            }
            // The law's own answer (surface_line_kernel: one realisation of the formulas): the slot `line` of the
            // event toward the direction; a slot it does not support is no lobe here either.
            const auto& e = p->event(h);
            const std::optional<KernelValue> k =
                surface_line_kernel(e.surface, p->content, h, line, Toward{false, w}, p->law_of(e));
            if (!k) {
                return false;
            }
            out->value = k->value;
            out->density = k->density;
            return true;
        };
    }

    LobeBoundFn TriangleRegion::lobe_bound_of() const {
        const std::shared_ptr<const Parts> p = parts_;
        return [p](const Handle& h, int line, Real* upper) {
            if (is_scatter(h)) {
                return false;
            }
            const auto& e = p->event(h);
            const std::optional<LineDensityBound> b = surface_line_density_bound(e.surface, line, p->law_of(e));
            if (!b) {
                return false;
            }
            *upper = b->upper;
            return true;
        };
    }

    EventStartFn TriangleRegion::event_start() const {
        const std::shared_ptr<const Parts> p = parts_;
        return [p](int piece) {
            const Piece& pc = p->content.pieces()[static_cast<std::size_t>(piece)];
            return pack_surface(pc, piece, false, pc.p[0], pc.frame.m, false, 0.0, 0, false);
        };
    }

    const std::string& TriangleRegion::toward_incomplete() const {
        return parts_->toward_gap;
    }

    int TriangleRegion::piece_count() const {
        return parts_->content.piece_count();
    }

    int TriangleRegion::emitter_count() const {
        return static_cast<int>(parts_->emitters->list().size());
    }

    UnifiedCell TriangleRegion::unified_cell() const {
        const std::shared_ptr<const Parts> p = parts_;
        UnifiedCell c;
        c.placement.origin = p->content.origin();
        c.geometry = p->content.geometry();

        if (!p->kept) {
            c.abilities.set(Ability::LENDS_TRIANGLES);
        }
        // A line the cell does not meet passes unchanged unless a medium fills the region (it
        // takes weight off the line and scatters it) or a glass body reaches a face (its
        // volume takes weight off a line inside it): then the cell is a meeting at its face.
        if (!p->medium && !p->has_bodies) {
            c.abilities.set(Ability::PASSES_UNCHANGED);
        }
        for (std::size_t i = 0; !p->kept && i < p->content.pieces().size(); ++i) {
            const Piece& pc = p->content.pieces()[i];
            c.abilities.triangles.push_back({pc.p, pc.two_sided, static_cast<std::uint64_t>(i)});
            // A partly covered surface (13.5) is lent with its coverage: one constant for a BLEND
            // surface with no texture that passes straight (a line goes on with the share 1 - a),
            // else it varies over the triangle and the map cannot decide it.
            const Material& covered_by = p->scene->materials[static_cast<std::size_t>(pc.material)];
            if (covered_by.opacity.partial()) {
                LentTriangle& lent = c.abilities.triangles.back();
                if (covered_by.opacity.mode == AlphaMode::BLEND && covered_by.opacity.texture < 0 &&
                    line_layout(covered_by).straight) {
                    lent.cover = coverage(covered_by.opacity, surface_alpha(covered_by.opacity, 1.0));
                } else {
                    lent.cover_varies = true;
                }
            }
            // A perfect mirror on a flat triangle is a flat mirror piece: one reflected line, no
            // spread, the weight of its constant reflectance. It is listed only where the
            // event's law IS that constant mirror: a flat triangle (no shading normal), a base
            // colour that is the constant rho (no base texture), no normal map, no partial
            // opacity, no coat; a mirror that reads any of those, a smooth (curved) or a rough
            // one, is answered line by line.
            const Material& m = p->scene->materials[static_cast<std::size_t>(pc.material)];
            if (m.mirror && !m.gltf && pc.triangle >= 0 && m.base_texture < 0 && !m.normal.present() &&
                !m.opacity.partial() && !m.coat.present() &&
                !p->scene->triangles[static_cast<std::size_t>(pc.triangle)].smooth()) {
                c.abilities.mirrors.push_back({pc.p, m.rho, static_cast<std::uint64_t>(i)});
                c.abilities.set(Ability::FLAT_MIRRORS);
            }
        }
        if (!p->emitters->empty()) {
            c.abilities.set(Ability::ANALYTIC_SOURCE);
            p->emitters->describe(&c.abilities);
            c.source = p->emitters->source(p->emitters);
            // The certificate: the source toward stands for all and only the surface emission a line can meet here
            // (region_emitters.hpp, toward_gap_of: the conditions; empty: all hold).
            c.source.toward_complete = p->toward_gap.empty();
            // Given with the certificate only: a lower bound of the density with which `toward` proposes a point.
            if (c.source.toward_complete) {
                const std::shared_ptr<const detail::EmitterSet> emitters = p->emitters;
                c.source.toward_density_lower = [emitters](Vec3 x) { return emitters->density_lower(x); };
            }
        }

#if defined(BOLT_CUDA_KEPT) || defined(BOLT_READ_GEOMETRY)
        c.rays.trace_geometry = [p](TraceReceiver& out) { p->content.export_geometry(out); };
        c.rays.trace_start = [](const Handle& h) { return h.collision || is_scatter(h) ? -1 : piece_of(h); };
#endif
        auto answer = [p](const Line& line, Receiver&) { return p->answer(line); };
        // A medium or glass body leaves the cell uncovered. Unsupported pieces (including textures
        // without the optional surface tables) stay on the host.
        c.rays.tables = [p]() -> std::shared_ptr<const AnswerTables> {
            auto t = std::make_shared<AnswerTables>();
            if (auto* draft = answer_detail::AnswerExport::current)
                draft->meeting = t;
            p->content.export_meeting(t.get());
            t->covered = !p->medium && !p->has_bodies;
            export_answer_surfaces(*p->scene, p->content, t.get());
            if (AnswerTap* tap = answer_tap(); tap && t->surface) {
                tap->surface_reference(t->surface.get(), [p](const Handle& h) {
                    const auto& s = p->event(h).surface;
                    return AnswerSurfaceInputs{s.point,       s.along,          s.law,   s.material.rho, s.cover,
                                               s.coat.factor, s.coat.roughness, s.shaded};
                });
            }
            auto* light = answer_detail::light_export;
            if (light && t->covered && t->surface && !t->pieces.empty()) {
                const auto& pcs = p->content.pieces();
                const auto kind = surface_kind(p->scene->materials[pcs.front().material]);
                light->classify(*p->scene, pcs, kind == SurfaceKind::GLASS, kind == SurfaceKind::LAMBERT);
            }
            // BOLT_HOST_PIECE_WHY=1: why the pieces of a cell are answered on the host (a diagnostic, nothing else reads it).
            long why_transmits = 0, why_emits = 0, why_texture = 0, why_straight = 0, why_any = 0;
            for (std::size_t i = 0; i < t->pieces.size(); ++i) {
                const Piece& pc = p->content.pieces()[i];
                const Material& m = p->scene->materials[static_cast<std::size_t>(pc.material)];
                const Material& own = p->scene->materials[static_cast<std::size_t>(
                    p->scene->triangles[static_cast<std::size_t>(pc.triangle)].material)];
                const bool emits = m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0;
                if (transmits(surface_kind(m)) || (emits && !light) || (!t->surface && own.base_texture >= 0) ||
                    line_layout(m).straight) {
                    t->pieces[i].flags |= AnswerTables::HOST_MEETING;
                    why_transmits += transmits(surface_kind(m));
                    why_emits += emits && !light;
                    why_texture += !t->surface && own.base_texture >= 0;
                    why_straight += line_layout(m).straight;
                    ++why_any;
                }
                if (light && (light->mask.factor > 0 || light->glass.ior > 0 || light->fog.sheet > 0))
                    t->pieces[i].flags &= ~AnswerTables::HOST_MEETING;
                t->pieces[i].lines = event_lines(m);
                t->pieces[i].rho = own.rho;
            }
            if (why_any >= 100 && std::getenv("BOLT_HOST_PIECE_WHY") && !p->content.pieces().empty()) {
                const auto& pcs = p->content.pieces();
                const Material& front = p->scene->materials[static_cast<std::size_t>(pcs.front().material)];
                std::set<int> distinct;
                for (const auto& pc : pcs)
                    distinct.insert(int(pc.material));
                std::printf("HOST_PIECE_WHY kind=%d opacity_partial=%d ior=%g materials=%zu glass_ior_exported=%g\n", int(surface_kind(front)),
                            int(front.opacity.partial()), double(front.ior), distinct.size(), light ? double(light->glass.ior) : -1.0);
            }
            if (why_any >= 100 && std::getenv("BOLT_HOST_PIECE_WHY"))
                std::printf("HOST_PIECE_WHY pieces=%zu flagged=%ld transmits=%ld emits_without_light=%ld texture_without_surface=%ld straight_layout=%ld covered=%d surface=%d light=%d\n",
                            t->pieces.size(), why_any, why_transmits, why_emits, why_texture, why_straight, int(t->covered), int(bool(t->surface)),
                            int(light != nullptr));
            return t;
        };
        auto line_draw = [p](const Handle& h, int i, Vec2 u) {
            if (is_scatter(h)) {
                return scatter_line(*p->medium, h, i, u);
            }
            const auto& e = p->event(h);
            return surface_line(e.surface, h, i, u, p->law_of(e));
        };
        c.rays.set_walk(std::move(answer), std::move(line_draw));
        // A sharp lobe of the medium is followed by lines: no connection draws it (the
        // kernel of a scattering is then 0), a surface's kernel is its own.
        c.rays.kernel = [p](const Handle& h, const Toward& to) {
            if (is_scatter(h)) {
                return p->medium->sharp ? KernelValue{} : scatter_kernel(*p->medium, p->content, h, to);
            }
            const auto& e = p->event(h);
            return surface_kernel(e.surface, p->content, to, p->law_of(e));
        };
        // The continuous response of a ray slot toward a given direction (RayPart::line_kernel): the surface's
        // lobes (surface_line_kernel says which slots); a scattering in a medium is not supported in this
        // version (std::nullopt: the old path, the connection through the field-law kernel, goes on).
        c.rays.line_kernel = [p](const Handle& h, int i, const Toward& to) -> std::optional<KernelValue> {
            if (is_scatter(h)) {
                return std::nullopt;
            }
            const auto& e = p->event(h);
            return surface_line_kernel(e.surface, p->content, h, i, to, p->law_of(e));
        };
        // A bound of that density over every direction (RayPart::line_density_bound): the metallic-roughness law's
        // line 0 only (surface_line_density_bound); nullopt elsewhere, the cell proves none.
        c.rays.line_density_bound = [p](const Handle& h, int i) -> std::optional<LineDensityBound> {
            if (is_scatter(h)) {
                return std::nullopt;
            }
            const auto& e = p->event(h);
            return surface_line_density_bound(e.surface, i, p->law_of(e));
        };
        c.rays.transmit = [p](const LineSegment& s) {
            const Real pass = p->content.passes(s);
            if (!(pass > 0.0)) {
                return Colour{};
            }
            const Real t =
                pass * (p->medium ? transmittance(p->medium->sigma, p->content.length_inside(s)) : Real(1.0));
            return Colour{t, t, t};
        };

        c.describe = [p](xport::CellView& v) { xport::Access::base(*p, &v.base); };
        c.declaration.content = p->id;
        c.declaration.gives = Gives::RAYS_ONLY;
        c.declaration.premise = "the field part is the framework's builder's, from the ray part";
        // An event: its ray lines (the law's branches, the coat's lobe, the straight pass of a
        // partly covered surface: line_layout) and the field-law line, which comes after them;
        // the most of any surface of the cell, and of a scattering in its medium (one ray line
        // where the phase lobe is sharp). It writes no row.
        int most = 1;
        for (const int m : p->materials) {
            most = std::max(most, 1 + event_lines(p->scene->materials[static_cast<std::size_t>(m)]));
        }
        if (p->medium) {
            most = std::max(most, p->medium->sharp ? 2 : 1);
        }
        c.declaration.costs.max_event_lines = most;
        c.declaration.costs.max_row_entries = 0;
        return c;
    }

}  // namespace bolt
