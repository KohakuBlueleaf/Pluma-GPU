#pragma once
#include "resident.hpp"
#include <type_traits>
#include "sampling.cuh"
#include "glass.cuh"
#include "fog.cuh"
#include "mask.cuh"
#include "walk.cuh"
#ifdef BOLT_KEPT3_CYCLES
#include "cycles.cuh"
#endif

namespace bolt::resident {
    constexpr int width = 1 + 4 * law::max_lobes * law::draws;
    constexpr int max_rows = 4096, max_events = 384, max_stack = 192;
    struct Packet {
        Vec3 d, point;
        Colour w;
        Vec2 st;
        std::uint64_t key, handle;
        Real cut;
        int cell, face, steps, events;
        bool leave, turned, one, mixed;
        int shared, in_face;
    };
    struct AnswerSlot {
        std::uint8_t status, kind, items, calls[width], sets[width];
        int face, lines, handle, side, piece, group[width], index[width], lattice;
        Real distance, x[width], y[width], z[width];
        Vec2 st, shift;
        Vec3 point, d, weight, normal;
        std::uint64_t word[4];
        std::uint32_t narrow;
        AnswerFlight flight;
        template <bool geometry = false, bool shade = false, bool split_only = false>
        __device__ void query(const answer_kernel::View& v, const Packet& p, Vec3 local, Vec3 from, std::uint64_t key,
                              answer_detail::Mask mask = {}, std::uint8_t carries = 0, std::uint8_t beam = 0) {
            std::uint8_t start = p.leave ? 2 : (p.face < 0 ? 1 : 0), zero = 0;
            narrow = 0;
            lattice = 0;
            answer_kernel::In input{&start,  &carries, &p.face,   &p.st.x,  &p.st.y,  &from.x,
                                    &from.y, &from.z,  &local.x,  &local.y, &local.z, &p.w.x,
                                    &p.w.y,  &p.w.z,   &p.handle, &zero,    &beam,    &key};
            answer_kernel::Out output{{},        &status,   &kind,     &distance, &face,    &st.x,    &st.y,
                                      &point.x,  &point.y,  &point.z,  &d.x,      &d.y,     &d.z,     &weight.x,
                                      &weight.y, &weight.z, word,      word + 1,  word + 2, word + 3, &handle,
                                      &lines,    &normal.x, &normal.y, &normal.z, &side,    &piece,   &items,
                                      calls,     sets,      group,     index,     x,        y,        z,
                                      &narrow,   &shift.x,  &shift.y,  &lattice,  width,    &flight};
            if constexpr (geometry) {
                // No rows exist until shading. Reuse the slot as BVH
                // traversal storage, including on the glass-only path.
                static_assert(width >= 128);
                auto base = v;
                base.formula = false;
                answer_kernel::answer_one(base, input, output, 0, index);
                return;
            }
            if (mask.factor > 0) {
                if (!mask_query(v, mask, p, local, from, output, *this)) {
                    status = 1;
                    kind = int(AnswerHost::PIECE);
                }
            } else if constexpr (shade) {
                answer_kernel::Meeting m{};
                m.kind = answer_kernel::Meeting::SURFACE;
                m.point = point;
                m.piece = piece;
                m.distance = distance;
                m.back = side < 0;
                status = static_cast<std::uint8_t>(AnswerStatus::HOST);
                answer_kernel::surface_answer(v, input, output, 0, m, local, false);
            } else
                answer_kernel::answer_one<split_only>(v, input, output, 0, split_only ? index : nullptr);
        }
    };
    struct Lane {
        Packet stack[max_stack], home[16];
        AnswerSlot a;
        Entry rows[max_rows];
        short head[256], link[max_rows];
        Event events[max_events];
        Stop stops[16];
    };
    struct View {
        Config cfg;
        kept_gpu::Geometry geo;
        const Meta* cells;
        const int* map;
        const Seed* seeds;
        const Origin* origins;
        const Fan* fan;
        const Departure* departures;
        const Real* shares = nullptr;
        bool tree = false;
        int shared_bins = 0;
        const answer_detail::Fog* fogs = nullptr;
        const answer_detail::FogBox* boxes = nullptr;
        bool packed_route = false;
    };
    __device__ inline Vec3 world(const kept_gpu::Cell& c, Vec3 v) {
        return v.x * c.x + v.y * c.y + v.z * c.z;
    }
    __device__ inline Real peak(Colour w) {
        return fmaxf(w.x, fmaxf(w.y, w.z));
    }
    __device__ inline Colour fraction(Colour v, Colour total) {
        return {total.x > 0 ? v.x / total.x : 0, total.y > 0 ? v.y / total.y : 0, total.z > 0 ? v.z / total.z : 0};
    }
    // Contiguous child packets in draw order. A single origin owns its stack
    // and accumulators until commit, including any overflow or host fallback.
    template <class Storage> struct WalkerImpl {
        View v;
        Storage& lane;
        short* heads = nullptr;
        int stride = 1;
        Result r{};
        int top = 0, homes = 0;
        std::uint64_t seen = 0;
#ifdef BOLT_KEPT3_CYCLES
        Detail* detail = nullptr;
#endif
        Colour initial{};
        // Fold contributions as they arrive. A hash chain keeps the many
        // repeated tent writes O(1) on average. Only compact slot indices
        // move during the final sort, and each colour adds in caller order.
        __device__ int bucket(int group, int key) const { return ((unsigned(key) * 0x9e3779b9u) >> 24) ^ (group * 61); }
        __device__ bool add(int group, int key, Colour w) {
            if (unsigned(key) >= (1u << 30))
                return false;
            const unsigned tag = unsigned(key) | (unsigned(group) << 30);
            if constexpr (!std::is_same_v<Storage, Lane>) {
                if (r.count == Storage::row_limit)
                    return false;
                lane.rows[r.count++] = {tag, w};
                return true;
            } else {
                short* bins = heads ? heads : lane.head;
                if (group != Straight) {
                    const int b = bucket(group, key) & (v.shared_bins ? v.shared_bins - 1 : 255);
                    // One bit lazily clears four adjacent buckets. Exact mode
                    // traverses the chain in the same order for every hit.
                    const auto bit = 1ULL << (b >> 2);
                    if (!(seen & bit)) {
                        seen |= bit;
                        for (int j = 0; j < 4; ++j)
                            bins[((b & ~3) + j) * stride] = -1;
                    }
                    for (int j = bins[b * stride]; j >= 0; j = lane.link[j]) {
                        auto& e = lane.rows[j];
                        if (e.tag == tag) {
                            e.weight = e.weight + w;
                            return true;
                        }
                        if (v.tree)
                            break;
                    }
                    if (r.count == max_rows)
                        return false;
                    lane.link[r.count] = bins[b * stride];
                    bins[b * stride] = r.count;
                } else if (r.count == max_rows) {
                    return false;
                }
                lane.rows[r.count++] = {tag, w};
                return true;
            }
        }
        template <bool StrictInterior = false> __device__ int cross(Packet& p, int expected = -1) {
            const auto& m = v.cells[p.cell];
            if (!m.traceable)
                return Unsupported;
            const auto d = kept_gpu::local(v.geo.cells[p.cell], p.d);
            bool out = false;
            int i = answer_kernel::locate<StrictInterior>(m.answer, p.face, p.st, d, &out);
            if (!out || i < 0)
                return Channel;
            const int g = v.map[m.out + i];
            if (expected >= 0 && g != expected)
                return Channel;
            if (!add(Crossing, g, p.w))
                return Space;
            kept_gpu::Query q{p.point, p.d, p.st, p.key, p.cell, p.face, -1, g};
            kept_gpu::Hit h;
            if (!kept_gpu::next(v.geo, q, h))
                return Channel;
            p.cell = h.cell;
            p.face = h.face;
            p.st = h.st;
            p.point = h.point;
            p.leave = false;
            if (p.cell < 0)
                r.sink = r.sink + p.w;
            return Done;
        }
        __device__ int record(const Packet& p, Vec3 d, Real& share) {
            const auto& a = lane.a;
            const auto& t = v.cells[p.cell].answer;
            for (int f = 0; f < t.face_count; ++f) {
                const auto& face = t.faces[f];
                const Vec3 z = a.point - face.origin;
                if (fabsf(dot(face.normal, z)) > t.entry_settle * fmaxf(1, sqrtf(dot(z, z))))
                    continue;
                Vec2 st = answer_kernel::face_coords(face, a.point);
                bool out = false;
                int i = answer_kernel::locate(t, f, st, d, &out);
                if (i < 0)
                    continue;
                const int piece = out ? t.out_ref_piece[i] : t.in_ref_piece[i];
                if (v.shares) {
                    share = v.shares[v.cells[p.cell].pieces + piece];
                    break;
                }
                if (r.events == max_events)
                    return EventLimit;
                lane.events[r.events++] = {p.cell, piece, st, p.w};
                break;
            }
            return Done;
        }
        __device__ int children(const Packet& p, Vec3 d, std::uint64_t key, bool home, bool row, Colour& carried,
                                Real share, Colour taken, Colour& sum, Real passage) {
            const auto& a = lane.a;
            const auto& t = v.cells[p.cell].answer;
            if (!v.cells[p.cell].draws || (!a.lines && (home || (row && !(share > 0)))))
                return Done;
            law::Event e{};
            const auto& pc = t.pieces[a.piece];
            // Uniform-only cells omit the directional law tables. Their
            // private LIGHT row certifies an uncoated Lambert side.
            const auto& glass = v.cells[p.cell].glass;
            const bool masked = v.cells[p.cell].mask.factor > 0;
            if (glass.ior > 0) {
                if (a.lines != 2 || (row && share > 0))
                    return GlassShape;
            } else if (masked) {
                e = mask_law(t, a.piece, a.side < 0, mask_point(pc, a.point), d);
            } else if ((a.items == 2 || (passage < 1 && a.items > 2)) &&
                       a.calls[a.items - 1] == int(AnswerItem::INCIDENT) && a.handle == 0 && a.side > 0) {
                e = law::lambert_event(pc.frame, pc.frame.m, {}, 1, answer_kernel::surface_colour(t, a.piece, a.point));
            } else if (a.handle < 0 || !answer_kernel::law_event(t, a.piece, a.word, e))
                return NoLaw;
            using namespace answer_kernel::plain_law;
            const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                               ? Vec2{fixed(a.word[1] >> 32, 3), fixed(a.word[1] & 0xffffffffu, 3)}
                               : Vec2{unpack(a.word[1]), unpack(a.word[2])};
            const auto& c = v.geo.cells[p.cell];
            const Vec3 point =
                c.origin + world(c, masked ? mask_point(pc, a.point)
                                           : pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]));
            const auto program = law::prepare(t.laws, e, a.handle);
            const auto& prep = program.prep;
            const int branches = program.branches;
            const int start = top;
            int draw = masked ? 1 : 0, heavy = start;
            bool retry = false;
            auto emit = [&](law::Draw item) {
                const int i = draw++;
                Colour w = p.w * (passage * item.weight);
                if (!(peak(w) > 0))
                    return true;
                if (top == int(sizeof(lane.stack) / sizeof(Packet)))
                    return false;
                Packet child = p;
                child.leave = true;
                child.point = point;
                if (i == a.lines) {
                    if (share > 0) {
                        w = taken;
                        ++child.shared;
                    } else
                        child.mixed = true;
                }
                child.w = w;
                child.events++;
                child.handle = a.word[0];
                child.key = mix64(key ^ (0x2545f4914f6cdd1dULL * (i + 1)));
                Vec3 dir = item.direction;
                if (i == a.lines || !(dir.x == d.x && dir.y == d.y && dir.z == d.z)) {
                    child.d = world(c, dir);
                    child.turned = true;
                }
                lane.stack[top] = child;
                if (peak(w) > peak(lane.stack[heavy].w))
                    heavy = top;
                ++top;
                return true;
            };
            if (glass.ior > 0) {
                law::Draw pair[2]{};
                const auto surf = answer_kernel::surface_inputs(t, a.piece, a.word);
                if (!split_glass(glass, surf, a.normal, a.side < 0, a.distance, pair))
                    return GlassSplit;
                for (const auto& branch : pair)
                    if (!emit(branch))
                        return Space;
            }
            for (int i = 0; i < a.handle; ++i)
                if (branches & (1 << i)) {
                    Colour raw;
                    const Vec2 u{keyed_uniform(v.cfg.stream, 0, key, 100 + 2 * draw),
                                 keyed_uniform(v.cfg.stream, 0, key, 101 + 2 * draw)};
                    if (!emit(law::surface_line(t.laws, e, prep, i, a.handle, number(e, i, a.handle, u, retry), &raw)))
                        return Space;
                }
            for (int i = 0; i <= a.handle; ++i)
                if (a.narrow & (1u << i)) {
                    law::Draw draws[law::draws];
                    Colour total{};
                    const auto& budget = program.budget;
                    for (int j = 0; j < law::draws; ++j) {
                        Colour raw;
                        Vec2 u{(j % law::lattice + a.shift.x) / law::lattice,
                               (j / law::lattice + a.shift.y) / law::lattice};
                        draws[j] =
                            law::surface_line(t.laws, e, prep, i, a.handle, number(e, i, a.handle, u, retry), &raw);
                        total = total + raw;
                    }
                    law::Account account{};
                    law::stored_weights<false>(draws, law::surface_lobe(t.laws, e, budget, i, a.handle), total,
                                               &account);
                    for (auto item : draws)
                        if (!emit(item))
                            return Space;
                }
            if (retry || draw != a.lines)
                return Lattice;
            if (!(glass.ior > 0) && !home && (!row || share > 0)) {
                int wide[law::max_lobes], n = 0;
                for (int i = 0; i <= a.handle; ++i)
                    if (!((branches | int(a.narrow)) & (1 << i)))
                        wide[n++] = i;
                if (n > 1 && wide[n - 1] == a.handle) {
                    if (!(peak(law::surface_lobe(t.laws, e, program.budget, a.handle, a.handle)) > 0))
                        --n;
                }
                bool restore = !n && share > 0;
                if (n) {
                    // A shared line carries the exact amount withdrawn above. A
                    // mixture's density is only needed for an unshared draw.
                    if (n > 1 && !(share > 0))
                        return Wide;
                    const Real x = keyed_uniform(v.cfg.stream, 0, key, 100 + 2 * draw) * n;
                    const int k = int(x) < n ? int(x) : n - 1;
                    Vec2 u{x - k, keyed_uniform(v.cfg.stream, 0, key, 101 + 2 * draw)};
                    Colour raw;
                    const auto item = law::surface_line(t.laws, e, prep, wide[k], a.handle,
                                                        number(e, wide[k], a.handle, u, retry), &raw);
                    if (retry)
                        return WideTrig;
                    restore = share > 0 && !(peak(p.w * item.weight) > 0);
                    if (restore && n > 1 && item.density > 0)
                        return Shared;  // A different lobe can have nonzero response here.
                    if (!emit(item))
                        return Space;
                }
                if (restore) {
                    // Preserve both roundings of give_back and restore, including the
                    // signed straight-flight correction list in the host's order.
                    for (int j = 0; j < a.items; ++j) {
                        const int g = v.cells[p.cell].base + a.index[j];
                        const Colour w = share * Colour{a.x[j], a.y[j], a.z[j]};
                        if (a.calls[j] == int(AnswerItem::ADD)) {
                            if (!add(Row, g, w))
                                return Space;
                        } else if (!add(Incident, g, w) || (v.cfg.flight && !p.turned && !add(Straight, g, w)))
                            return Space;
                    }
                    sum = sum + taken;
                }
            }
            if (top - start > 1) {
                if (p.one) {
                    Real total = 0;
                    for (int k = start; k < top; ++k)
                        total += peak(lane.stack[k].w);
                    Real u = total * keyed_uniform(v.cfg.stream, 0, key, 98);
                    int k = start;
                    for (; k + 1 < top && u >= peak(lane.stack[k].w); ++k)
                        u -= peak(lane.stack[k].w);
                    auto one = lane.stack[k];
                    one.w = (total / peak(one.w)) * one.w;
                    lane.stack[start] = one;
                    top = start + 1;
                } else
                    for (int k = start; k < top; ++k)
                        lane.stack[k].one = k != heavy;
            }
            for (int k = start; k < top; ++k) {
                carried = carried + lane.stack[k].w;
                if (home)
                    initial = initial + lane.stack[k].w;
            }
            return Done;
        }
        // A split pass starts after the cell query. The channel kernel has
        // already located the incident state and applied the termination cut.
        template <bool Extended, bool answered = false, bool pass_only = false, bool flat = false, bool single = false,
                  bool split_only = false>
        __device__ int trace(Packet p, bool home) {
            while (p.cell >= 0 && peak(p.w) > 0) {
                if (!answered && (peak(p.w) <= p.cut || p.steps >= v.cfg.max_steps || p.events >= v.cfg.max_events)) {
                    if (!home)
                        r.cut = r.cut + p.w;
                    break;
                }
#ifdef BOLT_KEPT3_CYCLES
                Visit visit{detail, static_cast<Ticks>(clock64())};
#endif
                const auto& m = v.cells[p.cell];
                const auto& c = v.geo.cells[p.cell];
                if (!m.traceable)
                    return Unsupported;
                Vec3 d = kept_gpu::local(c, p.d);
                if (!answered && !home && !p.leave) {
                    bool out = false;
                    int i = answer_kernel::locate(m.answer, p.face, p.st, d, &out);
                    if (out)
                        return Channel;
                    p.in_face = i >= 0 ? p.face : m.answer.face_count;
                    if (i >= 0 && !add(Crossing, v.map[m.in + i], p.w))
                        return Space;
                }
                ++p.steps;
                ++r.steps;
                if (home || p.leave)
                    ++r.dispatched;
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                auto& a = lane.a;
#ifdef BOLT_KEPT3_CYCLES
                visit.query = clock64();
#endif
                const bool glass = m.glass.ior > 0;
                bool exhausted = false;
                if constexpr (!answered)
                    a.template query<false, false, split_only>(m.answer, p, d, kept_gpu::local(c, p.point - c.origin),
                                                               key, glass ? answer_detail::Mask{} : m.mask);
                if (glass) {
                    if (!a.status && a.kind == int(Answer::Kind::EVENT)) {
                        const int chain = p.leave ? int(p.handle >> 40) : 0;
                        if (chain >= v.cfg.glass_limit) {
                            if (Extended && v.fogs && v.fogs[p.cell].sigma > 0) {
                                // Ended glass still deposits medium collisions
                                // and books only the uncollided weight.
                                a.kind = int(Answer::Kind::ENDED);
                                exhausted = true;
                                a.items = 0;
                            } else {
                                r.unresolved = r.unresolved + p.w;
                                break;
                            }
                        }
                        a.word[0] |= std::uint64_t(chain + 1) << 40;
                    } else if (p.leave && !a.status && a.kind == int(Answer::Kind::PASS) &&
                               dot(d, m.answer.pieces[std::uint32_t(p.handle)].frame.m) < 0) {
                        Colour volume;
                        if (!glass_volume(m.glass, a.distance, volume))
                            return Volume;
                        const Colour through = p.w * volume;
                        r.absorbed = r.absorbed + (p.w - through);
                        p.w = through;
                    }
                }
#ifdef BOLT_KEPT3_CYCLES
                visit.answered = clock64();
                if (!a.status) {
                    if (a.kind == int(Answer::Kind::PASS))
                        visit.kind = PassCell;
                    if (a.kind == int(Answer::Kind::EVENT))
                        visit.kind = m.glass.ior > 0 ? Glass : m.mask.factor > 0 ? Masked : a.narrow ? Narrow : Surface;
                }
#endif
                if (a.status) {
                    r.first = p.cell;  // diagnostic on rollback, no row offset is assigned
                    return a.kind == int(AnswerHost::LAW) ? HostLaw : HostPiece;
                }
                Real passage = 1;
                if (Extended && v.fogs && v.fogs[p.cell].sigma > 0) {
                    if (!fog_answer(v.fogs[p.cell], v.boxes, m.answer, p, d, kept_gpu::local(c, p.point - c.origin),
                                    key, home, glass, a, passage))
                        return FogRetry;
                    if (a.kind != int(Answer::Kind::EVENT)) {
                        for (int j = 0; j < a.items; ++j) {
                            const int g = m.base + a.index[j];
                            const Colour w{a.x[j], a.y[j], a.z[j]};
                            const bool incident = a.calls[j] != int(AnswerItem::ADD);
                            if (m.base < 0 || !add(incident ? Incident : Row, g, w) ||
                                (incident && v.cfg.flight && !p.turned && !add(Straight, g, w)))
                                return Space;
                        }
                        if (exhausted) {
                            const Colour through = passage * p.w;
                            r.unresolved = r.unresolved + through;
                            r.absorbed = r.absorbed + (p.w - through);
                            break;
                        }
                        if (a.kind == int(Answer::Kind::PASS)) {
                            const Colour through = passage * p.w;
                            if (!home)
                                r.absorbed = r.absorbed + (p.w - through);
                            p.w = through;
                        }
                    }
                }
                if (a.kind == int(Answer::Kind::PASS)) {
                    p.point = c.origin + world(c, a.point);
                    p.face = a.face;
                    p.st = a.st;
                    if (p.mixed) {
                        if (r.stopped == 16)
                            return Space;
                        bool out = false;
                        int j = answer_kernel::locate(m.answer, p.face, p.st, d, &out);
                        if (!out || j < 0)
                            return Channel;
                        lane.stops[r.stopped++] = {
                            {p.point, p.d, p.w, p.st, p.key, p.cut, p.face, v.map[m.out + j], p.turned},
                            d,
                            p.cell,
                            j,
                            p.in_face,
                            p.steps,
                            p.events,
                            p.one};
                        break;
                    }
                    if (home) {
                        if (homes == 16)
                            return Space;
                        lane.home[homes++] = p;
                        r.sample = r.sample + p.w;
                        break;
                    }
                    if constexpr (answered || single) {
                        p.leave = false;
                        lane.stack[top++] = p;
                        break;
                    } else {
                        if (int reason = cross(p))
                            return reason;
                        continue;
                    }
                }
                if (a.kind != int(Answer::Kind::EVENT)) {
                    if (!home)
                        r.absorbed = r.absorbed + p.w;
                    break;
                }
                if constexpr (pass_only)
                    return Unsupported;
                if (Extended && v.fogs && v.fogs[p.cell].sheet) {
                    if (top == max_stack)
                        return Space;
                    Packet child = p;
                    child.point = c.origin + world(c, mask_point(m.answer.pieces[a.piece], a.point));
                    child.w = (1.0f - v.fogs[p.cell].sheet) * p.w;
                    child.leave = true;
                    ++child.events;
                    child.handle = a.piece;
                    child.key = mix64(key ^ 0x2545f4914f6cdd1dULL);
                    lane.stack[top++] = child;
                    if (home)
                        initial = initial + child.w;
                    else
                        r.absorbed = r.absorbed + (p.w - child.w);
                    break;
                }
                Colour sum{}, carried{}, taken{};
                Real share = 0;
                bool row = false;
                if (!home) {
                    if constexpr (flat) {
                        // Crossing and straight entries are not part of the
                        // energy sum. Fold row weights in receiver order.
                        for (int j = 0; j < r.count; ++j) {
                            const auto& entry = lane.rows[j];
                            if (entry.group() == Row) {
                                sum = sum + entry.weight;
                                row = true;
                            }
                        }
                    } else {
                        for (int j = 0; j < a.items; ++j) {
                            if (a.group[j] || a.sets[j] != int(SetKind::PRIVATE) || m.base < 0)
                                return Unsupported;
                            const int g = m.base + a.index[j];
                            Colour w{a.x[j], a.y[j], a.z[j]};
                            if (a.calls[j] == int(AnswerItem::ADD)) {
                                if (!add(Row, g, w))
                                    return Space;
                                sum = sum + w;
                                row = true;
                            } else {
                                if (!add(Incident, g, w))
                                    return Space;
                                if (v.cfg.flight && !p.turned && !add(Straight, g, w))
                                    return Space;
                            }
                        }
                    }
                    if (row && m.draws && !p.mixed && p.shared < v.cfg.depth) {
                        if (int reason = record(p, d, share))
                            return reason;
                    }
                }
                if (share > 0) {
                    for (int j = 0; j < a.items; ++j) {
                        const int g = m.base + a.index[j];
                        const Colour w = share * Colour{a.x[j], a.y[j], a.z[j]};
                        if (a.calls[j] == int(AnswerItem::ADD)) {
                            if (!add(Row, g, -w))
                                return Space;
                            taken = taken + w;
                        } else {
                            if (!add(Incident, g, -w))
                                return Space;
                            if (v.cfg.flight && !p.turned && !add(Straight, g, -w))
                                return Space;
                        }
                    }
                    sum = sum - taken;
                }
#ifdef BOLT_KEPT3_CYCLES
                visit.draw = clock64();
#endif
                if (int reason = children(p, d, key, home, row, carried, share, taken, sum, passage))
                    return reason;
                if (!home)
                    r.absorbed = r.absorbed + (p.w - sum - carried);
                break;
            }
            return Done;
        }
        // One independent packet per lane per iteration. Refill finished
        // origins at the warp boundary instead of serializing shorter paths
        // behind a sibling's complete recursive continuation.
        int first = -1, next = 0;
        std::uint64_t seed = 0;
        __device__ void reset() {
            r = {};
            initial = {};
            top = homes = next = 0;
            first = -1;
            seed = seen = 0;
        }
        __device__ int packet(const Origin& o, Packet& p, bool& home, int* deferred = nullptr) {
            if (first >= 0 && top > first) {
                p = lane.stack[--top];
                return -1;
            }
            if (o.face == -2) {
                first = 0;
                while (o.begin + next < o.end) {
                    int i = o.begin + next++;
                    const auto& x = v.departures[i];
                    if (!(peak(x.weight) > 0))
                        continue;
                    p.cell = o.cell;
                    p.face = x.face;
                    p.st = x.st;
                    p.key = x.key;
                    p.w = x.weight;
                    p.cut = x.cut;
                    p.point = x.point;
                    p.d = x.d;
                    p.turned = x.turned;
                    ++r.dispatched;
                    if (deferred)
                        *deferred = x.out;
                    else if (int reason = cross(p, x.out))
                        return reason;
                    return -1;
                }
                return Done;
            }
            const auto& c = v.geo.cells[o.cell];
            const auto stream = mix64(mix64((5ULL << 60) ^ v.cfg.stream) ^ std::uint64_t(o.global));
            if (first < 0 && o.end > o.begin) {
                const auto& t = v.cells[o.cell].answer;
                if (!v.cells[o.cell].traceable)
                    return Unsupported;
                const Frame& frame = t.faces[o.face].frame;
                const int K = t.K, D = v.cfg.side;
                if (seed < std::uint64_t(o.end - o.begin) * D * D) {
                    const auto ray = seed++;
                    const auto& s = v.seeds[o.begin + ray / (D * D)];
                    const int a = ray % D, b = (ray / D) % D;
                    p.key = mix64(stream ^ ray);
                    p.w = {s.weight, s.weight, s.weight};
                    p.cut = v.cfg.cut * s.weight;
                    p.in_face = o.face;
                    p.face = o.face;
                    p.cell = o.cell;
                    Real u = keyed_uniform(stream, ray, 0, 11), j = keyed_uniform(stream, ray, 0, 12);
                    if (s.k) {
                        Real su = sqrtf((s.x + u) / s.k), y = (s.y + j) / s.k;
                        p.st = (1 - su) * s.a + (su * (1 - y)) * s.b + (su * y) * s.c;
                    } else {
                        const auto& last = v.fan[s.last - 1];
                        Real at = (s.x + u) * ((last.before + last.area) / s.y);
                        int k = s.first;
                        while (k + 1 < s.last && at >= v.fan[k + 1].before)
                            ++k;
                        const auto& f = v.fan[k];
                        Real z = fminf(1, fmaxf(0, (at - f.before) / f.area));
                        p.st = f.a + sqrtf(j) * (f.b + z * (f.c - f.b) - f.a);
                    }
                    Vec2 sq{(o.square % K + (a + keyed_uniform(stream, ray, 0, 13)) / D) / K,
                            (o.square / K + (b + keyed_uniform(stream, ray, 0, 14)) / D) / K};
                    bool retry = false;
                    Vec3 dir = disc(sq, retry);
                    if (retry)
                        return SeedTrig;
                    p.d = world(c, dir.x * frame.t1 + dir.y * frame.t2 + (-dir.z) * frame.m);
                    home = true;
                    return -1;
                }
            }
            if (first < 0) {
                r.unresolved = {initial.x > 0 ? 0 : o.rays.x, initial.y > 0 ? 0 : o.rays.y,
                                initial.z > 0 ? 0 : o.rays.z};
                first = top;
            }
            while (next < homes + first) {
                const int i = next++;
                p = i < homes ? lane.home[i] : lane.stack[i - homes];
                p.w = i < homes ? o.mass * fraction(p.w, r.sample) : o.rays * fraction(p.w, initial);
                if (!(peak(p.w) > 0))
                    continue;
                if (i < homes && !deferred)
                    if (int reason = cross(p))
                        return reason;
                return -1;
            }
            return Done;
        }
        template <bool Extended = true> __device__ int advance(const Origin& o) {
            Packet p{};
            bool home = false;
            const int state = packet(o, p, home);
            if (state >= 0)
                return state;
            const int reason = trace<Extended>(p, home);
            return reason ? reason : -1;
        }
    };
    using Walker = WalkerImpl<Lane>;
}  // namespace bolt::resident
