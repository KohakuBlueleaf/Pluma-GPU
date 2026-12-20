// The host's side of the position pieces on the device (device_pieces.hpp): the parts' sets as flat arrays, the
// kernels in order, the numbered pieces brought back.
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "../device_steps.hpp"
#include "held_pieces.hpp"

namespace bolt {

    namespace {

        using namespace device_pieces;
        using device_steps::bits_of;
        using device_steps::down;
        using device_steps::empty;
        using device_steps::room;
        using device_steps::summed;
        using device_steps::Upload;
        using device_walk::check;
        using device_walk::Layout;
        using device_walk::PoolBlock;

        using device_steps::flat;
        V2 flat(Vec2 v) {
            return {v.x, v.y};
        }
        Counters counted(const PieceArrays& a, cudaStream_t s) {
            const Counters c = down(a.count, s, "the pieces' counts down");
            if (c.full & (REFUSED_ROOM | REFUSED_STACK | REFUSED_KEY)) {
                throw std::runtime_error("device_make_pieces: a kernel's room is too small (" + std::to_string(c.full) +
                                         ")");
            }
            return c;
        }

        // The interface's faces, cuts, parts and their polygons, flat.
        struct Given {
            std::vector<PlaneFace> faces;
            std::vector<CutLine> cuts;
            std::vector<PartIn> parts;
            std::vector<Source> sources;
            std::vector<V2> corners;
            std::vector<std::pair<int, int>> face_of;
            int slots = 0;
            long grid_cells = 0;
            long long cells = 0;
            void add(const ConvexSet& set, int part, Kind kind) {
                for (const Polygon& p : set) {
                    if (p.size() < 3) {
                        continue;
                    }
                    sources.push_back({static_cast<int>(corners.size()), static_cast<int>(p.size()), part, kind});
                    for (const Vec2 v : p) {
                        corners.push_back(flat(v));
                    }
                }
            }
        };

        // The grid cells of face f a set's box meets.
        struct Span {
            int u0, v0, wide, high;
        };
        Span span_of(const ConvexSet& set, int nu, int nv) {
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const Polygon& p : set) {
                Vec2 a, b;
                bounds(p, a, b);
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
            }
            const int u0 = interval_of(lo.x, nu), v0 = interval_of(lo.y, nv);
            return {u0, v0, interval_of(hi.x, nu) - u0 + 1, interval_of(hi.y, nv) - v0 + 1};
        }

        Given flattened(const Interface& itf, const std::vector<AssemblyCell>& cells,
                        const std::vector<std::vector<FaceCut>>& cuts) {
            Given g;
            for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const std::size_t fi = g.faces.size();
                    const PlaneCoords pc = itf.plane(c, f);
                    g.faces.push_back({flat(pc.origin), flat(pc.eu), flat(pc.ev), itf.face_nu[fi], itf.face_nv[fi],
                                       static_cast<int>(g.cuts.size()), static_cast<int>(cuts[fi].size())});
                    g.face_of.push_back({c, f});
                    for (const FaceCut& l : cuts[fi]) {
                        g.cuts.push_back({flat(l.line.n), flat(l.line.q), flat(l.a), flat(l.b)});
                    }
                }
            }
            // The grid cells of every part of every face numbered in the order the pieces are.
            std::vector<unsigned> base_a(itf.parts.size(), 0), base_b(itf.parts.size(), 0);
            for (std::size_t fi = 0; fi < g.faces.size(); ++fi) {
                for (const int pid : itf.face_parts[fi]) {
                    const Part& p = itf.parts[static_cast<std::size_t>(pid)];
                    const bool is_a = itf.face_index(p.cell_a, p.face_a) == static_cast<int>(fi);
                    (is_a ? base_a : base_b)[static_cast<std::size_t>(pid)] = static_cast<unsigned>(g.cells);
                    g.cells += static_cast<long long>(g.faces[fi].nu) * g.faces[fi].nv;
                }
            }
            long long slots = 0;
            for (std::size_t pid = 0; pid < itf.parts.size(); ++pid) {
                const Part& p = itf.parts[pid];
                const int fa = itf.face_index(p.cell_a, p.face_a),
                          fb = p.shared ? itf.face_index(p.cell_b, p.face_b) : -1;
                const PlaneCoords pa = itf.plane(p.cell_a, p.face_a);
                const int id = static_cast<int>(pid);
                const Span r = span_of(p.region, itf.face_nu[fa], itf.face_nv[fa]);
                PartIn in{fa,          fb,          static_cast<int>(slots),       r.u0, r.v0, r.wide, r.high,
                          base_a[pid], base_b[pid], length(pa.eu) * length(pa.ev), 0};
                slots += static_cast<long long>(r.wide) * r.high;
                g.grid_cells += static_cast<long>(r.wide) * r.high;
                g.add(p.region, id, REGION);
                const std::vector<ConvexSet>&blocked = cells[p.cell_a].blocked, &own = cells[p.cell_a].footprint;
                if (!blocked.empty()) {
                    g.add(blocked[p.face_a], id, BLOCKED);
                }
                if (!own.empty()) {
                    g.add(own[p.face_a], id, OWN);
                }
                if (p.shared) {
                    const PlaneCoords pb = itf.plane(p.cell_b, p.face_b);
                    in.scale_b = length(pb.eu) * length(pb.ev);
                    const std::vector<ConvexSet>& other = cells[p.cell_b].footprint;
                    if (!other.empty()) {
                        g.add(other[p.face_b], id, OTHER);
                    }
                    ConvexSet carried = p.region;
                    for (Polygon& poly : carried) {
                        for (Vec2& v : poly) {
                            v = pb.coords(pa.point(v));
                        }
                    }
                    const Span o = span_of(carried, itf.face_nu[fb], itf.face_nv[fb]);
                    g.grid_cells += static_cast<long>(o.wide) * o.high;
                }
                g.parts.push_back(in);
            }
            if (slots >= (1LL << 30) || g.cells >= (1LL << 32)) {
                throw std::runtime_error("device_make_pieces: more grid cells than a key counts");
            }
            g.slots = static_cast<int>(slots);
            return g;
        }

        // What the kernels leave for the host besides the pieces.
        struct Left {
            std::vector<Real> class_area;
            std::vector<unsigned> class_box;
            std::vector<Dropped> dropped;
        };
        Real number(unsigned bits) {
            bits = (bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits;
            Real v;
            std::memcpy(&v, &bits, sizeof v);
            return v;
        }

        // The groups of the n fragments sorted by `keys` joined, and divided into components; the fragments' order.
        const int* joined(const PieceArrays& a, const unsigned long long* keys, const int* order, int n, int pair_room,
                          PoolBlock& block, PoolBlock& pair_block, bool components, cudaStream_t s) {
            const std::size_t m = static_cast<std::size_t>(n);
            Joins g{};
            Layout l;
            const std::size_t at_order = l.place<int>(m), at_group = l.place<int>(m), at_rows = l.place<int>(m + 1),
                              at_first = l.place<int>(m + 1), at_into = l.place<int>(m), at_waits = l.place<int>(m),
                              at_pick = l.place<unsigned long long>(2 * m), at_boxes = l.place<unsigned>(4 * m);
            block.allocate(l.size);
            const auto ints = [&](std::size_t at) { return reinterpret_cast<int*>(block.data + at); };
            g.count = n;
            g.order = ints(at_order);
            g.group = ints(at_group);
            g.rows = ints(at_rows);
            g.first = ints(at_first);
            g.into = ints(at_into);
            g.waits = ints(at_waits);
            g.pick[0] = reinterpret_cast<unsigned long long*>(block.data + at_pick);
            g.pick[1] = g.pick[0] + m;
            g.boxes = reinterpret_cast<unsigned*>(block.data + at_boxes);
            place_groups(a, g, keys, order, s);
            summed(g.rows, g.first, n, s);
            const int all = down(g.first + n, s, "the pairs' number down");
            int near = 0;
            empty(&a.count->pairs, 2 * sizeof(int), s);  // and the rounds
            if (all > 0) {
                g.pair_room = std::max(pair_room, 16 * n + 4096);
                g.pairs = room<Pair>(pair_block, static_cast<std::size_t>(g.pair_room));
                near_pairs(a, g, all, s);
                const Counters c = counted(a, s);
                if (c.full != 0) {
                    return g.order;
                }
                near = c.pairs;
                // So many rounds before the host asks whether the last had any join left.
                constexpr int ROUNDS = 6;
                for (int round = 0; near > 0;) {
                    for (int k = 0; k < ROUNDS; ++k) {
                        join_round(a, g, near, round++, s);
                    }
                    if (down(&a.count->round, s, "the rounds down") < round) {
                        break;
                    }
                }
            }
            if (components) {
                find_components(a, g, near, s);
            }
            return g.order;
        }

        // The kernels in order: the pieces held on the device, and what they leave.
        std::shared_ptr<HeldPieces> made(const Given& g, Left& left) {
            static_assert(sizeof(Real) == sizeof(0.0F), "the device's pieces are made in single precision");
            auto out = std::make_shared<HeldPieces>();
            const cudaStream_t s = out->stream;
            const Numerics& num = numerics();
            PieceArrays a{};
            a.part_count = static_cast<int>(g.parts.size());
            a.source_count = static_cast<int>(g.sources.size());
            a.slot_count = g.slots;
            a.polygon_vertex_merge = num.polygon_vertex_merge;
            a.convex_touch_overlap = num.convex_touch_overlap;
            a.canonical_vertex_merge = num.canonical_vertex_merge;
            a.canonical_collinear = num.canonical_collinear;
            a.component_edge = num.component_edge;
            a.cut_meets_leaf = num.cut_meets_leaf;
            a.piece_sliver = num.piece_sliver;
            a.piece_polygon_sliver = num.piece_polygon_sliver;

            PoolBlock given(s), work(s);
            Upload up;
            const std::size_t at_faces = up.place(g.faces), at_cuts = up.place(g.cuts), at_parts = up.place(g.parts),
                              at_sources = up.place(g.sources), at_corners = up.place(g.corners);
            up.send(given, s, "the parts' sets up");
            a.faces = reinterpret_cast<const PlaneFace*>(given.data + at_faces);
            a.cuts = reinterpret_cast<const CutLine*>(given.data + at_cuts);
            a.parts = reinterpret_cast<const PartIn*>(given.data + at_parts);
            a.sources = reinterpret_cast<const Source*>(given.data + at_sources);
            a.given = reinterpret_cast<const V2*>(given.data + at_corners);

            const std::size_t sources = g.sources.size(), slots = static_cast<std::size_t>(g.slots),
                              classes = 4 * g.parts.size();
            Layout l;
            const std::size_t at_placed = l.place<V2>(g.corners.size()), at_lo = l.place<V2>(sources),
                              at_hi = l.place<V2>(sources), at_count = l.place<int>(sources + 1),
                              at_first = l.place<int>(sources + 1), at_slot_count = l.place<int>(slots + 1),
                              at_slot_first = l.place<int>(slots + 1), at_item_count = l.place<int>(slots + 1),
                              at_item_first = l.place<int>(slots + 1), at_area = l.place<Real>(classes),
                              at_box = l.place<unsigned>(4 * classes), at_counters = l.place<Counters>(1);
            work.allocate(l.size);
            const auto ints = [&](std::size_t at) { return reinterpret_cast<int*>(work.data + at); };
            a.placed = reinterpret_cast<V2*>(work.data + at_placed);
            a.lo = reinterpret_cast<V2*>(work.data + at_lo);
            a.hi = reinterpret_cast<V2*>(work.data + at_hi);
            a.slot_first = ints(at_slot_first);
            a.class_area = reinterpret_cast<Real*>(work.data + at_area);
            a.class_box = reinterpret_cast<unsigned*>(work.data + at_box);
            a.count = reinterpret_cast<Counters*>(work.data + at_counters);
            empty(a.count, sizeof(Counters), s);

            // The polygons each grid cell meets.
            place_sources(a, ints(at_count), s);
            summed(ints(at_count), ints(at_first), a.source_count, s);
            const int pairs = down(ints(at_first) + a.source_count, s, "the pairs' number down");
            PoolBlock key_block(s), met_block(s);
            unsigned long long* keys = room<unsigned long long>(key_block, static_cast<std::size_t>(pairs));
            unsigned long long* met = room<unsigned long long>(met_block, static_cast<std::size_t>(pairs));
            empty(ints(at_slot_count), (slots + 1) * sizeof(int), s);
            list_pairs(a, ints(at_first), pairs, keys, ints(at_slot_count), s);
            sort_keys(keys, met, pairs, 32 + bits_of(g.slots), s);
            summed(ints(at_slot_count), ints(at_slot_first), a.slot_count, s);
            a.met = met;

            // The items.
            count_items(a, ints(at_item_count), s);
            summed(ints(at_item_count), ints(at_item_first), a.slot_count, s);
            a.item_count = down(ints(at_item_first) + a.slot_count, s, "the items' number down");
            const std::size_t items = static_cast<std::size_t>(a.item_count);
            PoolBlock item_block(s), list_block(s);
            a.items = room<Item>(item_block, items);
            int* lists = room<int>(list_block, 6 * (items + 1));
            a.work = lists + 2 * (items + 1);
            int *meetings = lists + 3 * (items + 1), *meeting_first = lists + 4 * (items + 1);
            a.divided = lists + 5 * (items + 1);
            make_items(a, ints(at_item_first), lists, meetings, s);
            summed(lists, lists + items + 1, a.item_count, s);
            list_items(a, lists, lists + items + 1, s);
            summed(meetings, meeting_first, a.item_count, s);
            a.meeting_first = meeting_first;
            a.meeting_count = down(meeting_first + a.item_count, s, "the meetings' number down");
            PoolBlock covered_block(s);
            a.covered = room<Real>(covered_block, 3 * items);
            empty(a.covered, 3 * items * sizeof(Real), s);
            if (a.meeting_count > 0) {
                cover_areas(a, s);
            }

            PoolBlock fragment_block(s), corner_block(s), sort_block(s), group_block(s), side_block(s), found_block(s),
                order_block(s);
            a.fragment_room = std::max(4 * pairs, 2 * a.item_count) + 4096;
            a.made = &a.count->fragments;
            int cover_room = 2 * a.meeting_count + 4096;
            PoolBlock cover_block(s), cover_key_block(s), cover_order_block(s), tile_block(s), held_block(s),
                cut_block(s), join_block(s), cover_join_block(s), pair_block(s);
            int pair_room = 0;
            a.corner_room = 24 * a.fragment_room;
            for (;;) {
                a.fragments = room<Fragment>(fragment_block, static_cast<std::size_t>(a.fragment_room));
                a.corners = room<V2>(corner_block, static_cast<std::size_t>(a.corner_room));
                empty(a.class_area, classes * sizeof(Real), s);
                empty(a.class_box, 4 * classes * sizeof(unsigned), s);
                check(cudaMemset2DAsync(a.class_box, 4 * sizeof(unsigned), 0xFF, 2 * sizeof(unsigned), classes, s),
                      "the classes' boxes emptied");
                cover_items(a, s);
                Counters c{};
                if (a.meeting_count > 0) {
                    // The covers of the items divided, joined, then those items divided by them.
                    PieceArrays b = a;
                    b.made = &a.count->covers;
                    b.fragment_room = cover_room;
                    b.fragments = room<Fragment>(cover_block, static_cast<std::size_t>(cover_room));
                    b.covers = b.fragments;
                    list_covers(b, s);
                    c = counted(a, s);
                    if (c.full == 0 && c.covers > 0) {
                        const std::size_t n = static_cast<std::size_t>(c.covers);
                        unsigned long long* k = room<unsigned long long>(cover_key_block, 2 * n);
                        int* ids = room<int>(cover_order_block, 2 * n);
                        cover_keys(b, c.covers, k, ids, s);
                        sort_pairs(k, k + n, ids, ids + n, c.covers,
                                   SEQ_BITS + CUT_BITS + LABEL_BITS + bits_of(c.items + 2LL), s);
                        const int* joined_order =
                            joined(b, k + n, ids + n, c.covers, pair_room, cover_join_block, pair_block, false, s);
                        a.covers = b.covers;
                        a.cover_keys = k + n;
                        a.cover_order = joined_order;
                        a.cover_count = c.covers;
                        a.tile_room = std::max(a.tile_room, 2 * c.covers + 4096);
                        a.tiles = room<Tile>(tile_block, static_cast<std::size_t>(a.tile_room));
                        mark_shared(a, s);
                        list_tiles(a, s);
                        c = counted(a, s);
                        a.tile_count = c.tiles;
                        if (c.full == 0 && c.tiles > 0) {
                            a.held = room<Held>(held_block,
                                                static_cast<std::size_t>(POOL) * warps_for(c.tiles, TILES_A_WARP));
                            split_items(a, s);
                        }
                    }
                }
                if (!g.cuts.empty()) {
                    c = counted(a, s);
                    if (c.full == 0 && c.fragments > 0) {
                        a.cut_list = room<int>(cut_block, static_cast<std::size_t>(c.fragments));
                        list_cuts(a, c.fragments, s);
                        c = counted(a, s);
                        if (c.cut > 0) {
                            a.held = room<Held>(held_block, static_cast<std::size_t>(STACK) * c.cut);
                            cut_fragments(a, c.cut, s);
                        }
                    }
                }
                c = counted(a, s);
                const std::size_t n = static_cast<std::size_t>(c.fragments);
                if (c.items >= (1 << (64 - SEQ_BITS - CUT_BITS - LABEL_BITS)) - 1) {
                    throw std::runtime_error("device_make_pieces: more grid cells than a key counts");
                }
                if (c.full == 0 && n > 0) {
                    // The groups joined and divided into components.
                    unsigned long long* k = room<unsigned long long>(sort_block, 4 * n);
                    int* ids = room<int>(group_block, 6 * n);
                    unsigned long long* sorted = k + 2 * n;
                    int* order = ids + 2 * n;
                    fragment_keys(a, c.fragments, k, ids, s);
                    sort_pairs(k, sorted, ids, order, c.fragments,
                               SEQ_BITS + CUT_BITS + LABEL_BITS + bits_of(c.items + 2LL), s);
                    joined(a, sorted, order, c.fragments, pair_room, join_block, pair_block, true, s);
                    // Each side's polygons, and its pieces.
                    const int sides = 2 * c.fragments;
                    SidePolygon* polygons = room<SidePolygon>(side_block, 2 * n);
                    side_polygons(a, c.fragments, polygons, k, ids, s);
                    sort_pairs(k, sorted, ids, order, sides, 32 + bits_of(sides + 2LL), s);
                    Layout f;
                    const std::size_t at_found = f.place<FoundPiece>(2 * n), at_where = f.place<int>(2 * n),
                                      at_drop = f.place<Dropped>(2 * n), at_keys = f.place<unsigned long long>(4 * n),
                                      at_ids = f.place<int>(2 * n);
                    found_block.allocate(f.size);
                    FoundPiece* found = reinterpret_cast<FoundPiece*>(found_block.data + at_found);
                    int* where = reinterpret_cast<int*>(found_block.data + at_where);
                    Dropped* dropped = reinterpret_cast<Dropped*>(found_block.data + at_drop);
                    unsigned long long* piece_keys = reinterpret_cast<unsigned long long*>(found_block.data + at_keys);
                    int* piece_ids = reinterpret_cast<int*>(found_block.data + at_ids);
                    find_pieces(a, sorted, order, sides, polygons, found, piece_keys, piece_ids, where, dropped, s);
                    c = counted(a, s);
                    if (c.full == 0) {
                        // Their numbers, and the pieces in order.
                        const std::size_t p = static_cast<std::size_t>(c.pieces);
                        out->count = c.pieces;
                        out->polygons = c.polygons;
                        out->corners = c.piece_corners;
                        Layout o;
                        const std::size_t at_face = o.place<int>(p), at_part = o.place<int>(p), at_iu = o.place<int>(p),
                                          at_iv = o.place<int>(p), at_piece_area = o.place<Real>(p),
                                          at_twin = o.place<int>(p), at_polygon = o.place<int>(p + 1),
                                          at_corner = o.place<int>(static_cast<std::size_t>(c.polygons) + 1),
                                          at_xy = o.place<V2>(static_cast<std::size_t>(c.piece_corners));
                        out->block->allocate(o.size);
                        char* b = out->block->data;
                        out->at = {reinterpret_cast<int*>(b + at_face),
                                   reinterpret_cast<int*>(b + at_part),
                                   reinterpret_cast<int*>(b + at_iu),
                                   reinterpret_cast<int*>(b + at_iv),
                                   reinterpret_cast<Real*>(b + at_piece_area),
                                   reinterpret_cast<int*>(b + at_twin),
                                   reinterpret_cast<int*>(b + at_polygon),
                                   reinterpret_cast<int*>(b + at_corner),
                                   reinterpret_cast<V2*>(b + at_xy)};
                        if (p > 0) {
                            int* sums = room<int>(order_block, 5 * (p + 1));
                            int *piece_order = sums, *rank = sums + p + 1, *polygon_counts = sums + 2 * (p + 1),
                                *corner_counts = sums + 3 * (p + 1), *corner_place = sums + 4 * (p + 1);
                            sort_pairs(piece_keys, piece_keys + p, piece_ids, piece_order, c.pieces,
                                       32 + bits_of(g.cells), s);
                            count_pieces(found, piece_order, c.pieces, rank, polygon_counts, corner_counts, s);
                            summed(polygon_counts, out->at.polygon_first, c.pieces, s);
                            summed(corner_counts, corner_place, c.pieces, s);
                            write_pieces(a, found, piece_order, c.pieces, rank, where, order, polygons, corner_place,
                                         out->at, s);
                        }
                        left.dropped.resize(static_cast<std::size_t>(c.dropped));
                        if (c.dropped > 0) {
                            check(cudaMemcpyAsync(left.dropped.data(), dropped, left.dropped.size() * sizeof(Dropped),
                                                  cudaMemcpyDeviceToHost, s),
                                  "the dropped pieces down");
                        }
                    }
                }
                if (c.full == 0) {
                    break;
                }
                // Made again with room for what was asked for (a full buffer still counts).
                a.fragment_room = std::max(a.fragment_room, c.fragments + c.fragments / 4);
                cover_room = std::max(cover_room, c.covers + c.covers / 4);
                a.tile_room = std::max(a.tile_room, c.tiles);
                a.corner_room = std::max(2 * a.corner_room, 2 * c.corners);
                pair_room = c.pairs + c.pairs / 4;
                const int known = c.items;
                empty(a.count, sizeof(Counters), s);
                check(cudaMemcpyAsync(&a.count->items, &known, sizeof known, cudaMemcpyHostToDevice, s),
                      "the items' number up");
                check(cudaStreamSynchronize(s), "the pieces made again");
            }
            left.class_area.resize(classes);
            left.class_box.resize(4 * classes);
            check(cudaMemcpyAsync(left.class_area.data(), a.class_area, classes * sizeof(Real), cudaMemcpyDeviceToHost,
                                  s),
                  "the classes' areas down");
            check(cudaMemcpyAsync(left.class_box.data(), a.class_box, 4 * classes * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost, s),
                  "the classes' boxes down");
            check(cudaGetLastError(), "the pieces' kernels");
            out->wait();
            return out;
        }

        // The pieces as the interface holds them.
        void bring_back(const HeldPieces& held, const Given& g, Interface& itf) {
            const std::size_t n = static_cast<std::size_t>(held.count);
            itf.pieces.assign(n, {});
            itf.twin.assign(n, -1);
            if (n == 0) {
                return;
            }
            std::vector<char> host(held.block->size);
            check(cudaMemcpyAsync(host.data(), held.block->data, host.size(), cudaMemcpyDeviceToHost, held.stream),
                  "the pieces down");
            held.wait();
            const auto here = [&](const auto* at) {
                return reinterpret_cast<decltype(at)>(host.data() +
                                                      (reinterpret_cast<const char*>(at) - held.block->data));
            };
            const int *face = here(held.at.face), *part = here(held.at.part), *iu = here(held.at.iu),
                      *iv = here(held.at.iv), *twin = here(held.at.twin), *polygon = here(held.at.polygon_first),
                      *corner = here(held.at.corner_first);
            const Real* area = here(held.at.area);
            const V2* corners = here(held.at.corners);
            for (int p = 0; p < held.count; ++p) {
                PositionPiece& q = itf.pieces[static_cast<std::size_t>(p)];
                const auto [cell, f] = g.face_of[static_cast<std::size_t>(face[p])];
                q.cell = cell;
                q.face = f;
                q.part = part[p];
                q.iu = iu[p];
                q.iv = iv[p];
                q.area = area[p];
                q.polygons.resize(static_cast<std::size_t>(polygon[p + 1] - polygon[p]));
                for (int k = polygon[p]; k < polygon[p + 1]; ++k) {
                    Polygon& poly = q.polygons[static_cast<std::size_t>(k - polygon[p])];
                    poly.reserve(static_cast<std::size_t>(corner[k + 1] - corner[k]));
                    for (int c = corner[k]; c < corner[k + 1]; ++c) {
                        poly.push_back({corners[c].x, corners[c].y});
                    }
                }
                itf.twin[static_cast<std::size_t>(p)] = twin[p];
            }
            for (int p = 0; p < held.count; ++p) {
                const std::size_t f = static_cast<std::size_t>(face[p]);
                itf.grid[f][static_cast<std::size_t>(iu[p] + itf.face_nu[f] * iv[p])].push_back(p);
            }
        }

    }  // namespace

    HeldPieces::HeldPieces() {
        device_walk::kept_pool();
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        block = std::make_unique<PoolBlock>(stream);
    }
    HeldPieces::~HeldPieces() {
        block.reset();
        cudaStreamDestroy(stream);
    }
    void HeldPieces::wait() const {
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    std::shared_ptr<HeldPieces> device_make_pieces(Interface& itf, const std::vector<AssemblyCell>& cells,
                                                   const std::vector<std::vector<FaceCut>>& cuts) {
        const Given g = flattened(itf, cells, cuts);
        if (g.sources.empty()) {
            throw std::runtime_error("device_make_pieces: no part");
        }
        Left left;
        std::shared_ptr<HeldPieces> held = made(g, left);

        // The parts' open supports: the region where nothing blocks it.
        const int part_count = static_cast<int>(itf.parts.size());
        for (int pid = 0; pid < part_count; ++pid) {
            Part& p = itf.parts[static_cast<std::size_t>(pid)];
            const Real scale = g.parts[static_cast<std::size_t>(pid)].scale_a;
            const std::vector<ConvexSet>& blocked = cells[p.cell_a].blocked;
            p.area = area(p.region) * scale;
            p.open = blocked.empty() || blocked[p.face_a].empty() ? p.region : minus(p.region, blocked[p.face_a]);
            p.open_area = area(p.open) * scale;
        }
        // The classes too small to exist, then the pieces in the order of their grid cells.
        for (int pid = 0; pid < part_count; ++pid) {
            const Part& p = itf.parts[static_cast<std::size_t>(pid)];
            const Real* of = left.class_area.data() + 4 * static_cast<std::size_t>(pid);
            const Real least_area = numerics().piece_sliver * (of[0] + of[1] + of[2] + of[3]);
            if (std::count_if(of, of + 4, [&](Real v) { return v > least_area; }) < 2) {
                continue;
            }
            const int fi = itf.face_index(p.cell_a, p.face_a);
            for (std::size_t k = 0; k < 4; ++k) {
                if (of[k] > 0 && !(of[k] > least_area)) {
                    const unsigned* box = left.class_box.data() + 4 * (4 * static_cast<std::size_t>(pid) + k);
                    const Real x = Real(0.5f) * (number(box[0]) + number(box[2])),
                               y = Real(0.5f) * (number(box[1]) + number(box[3]));
                    itf.dropped.push_back({p.cell_a, p.face_a, pid, interval_of(x, itf.face_nu[fi]),
                                           interval_of(y, itf.face_nv[fi]),
                                           of[k] * g.parts[static_cast<std::size_t>(pid)].scale_a});
                }
            }
        }
        std::sort(left.dropped.begin(), left.dropped.end(), [](const Dropped& x, const Dropped& y) {
            return x.base != y.base ? x.base < y.base : x.area < y.area;
        });
        for (const Dropped& d : left.dropped) {
            const PartIn& in = g.parts[static_cast<std::size_t>(d.part)];
            const auto [cell, face] = g.face_of[static_cast<std::size_t>(d.side == 0 ? in.a : in.b)];
            itf.dropped.push_back({cell, face, d.part, d.iu, d.iv, d.area});
        }
        itf.counts.grid_cells += g.grid_cells;
        bring_back(*held, g, itf);
        return held;
    }

}  // namespace bolt
