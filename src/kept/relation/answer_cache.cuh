#pragma once
#include "continuation.cuh"

namespace bolt::resident::wave {
    // The final walk often revisits the pilot query before a shared event.
    // Retain the answer before glass chain accounting and before any share
    // is applied. The hash is only an index. Compare all query inputs by bits.
    struct Memo {
        static constexpr int limit = 16;
        Packet packet;
        std::uint64_t word[4];
        Vec3 normal, point;
        Vec2 st, shift;
        int face, lines, handle, side, piece, kind, items;
        Real distance;
        unsigned narrow;
        struct Item {
            int index;
            Vec3 w;
            unsigned char call;
        } rows[limit];
        __device__ static bool same(Real a, Real b) { return __float_as_uint(a) == __float_as_uint(b); }
        __device__ static bool same(Vec3 a, Vec3 b) { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z); }
        __device__ bool matches(const Packet& p) const {
            return p.key == packet.key && p.cell == packet.cell && p.handle == packet.handle &&
                   p.leave == packet.leave && p.face == packet.face && same(p.st.x, packet.st.x) &&
                   same(p.st.y, packet.st.y) && same(p.d, packet.d) && same(p.point, packet.point) &&
                   same(p.w, packet.w);
        }
        __device__ void save(const Packet& p, const AnswerSlot& a) {
            packet = p;
            kind = a.kind;
            point = a.point;
            distance = a.distance;
            if (kind == int(Answer::Kind::PASS)) {
                face = a.face;
                st = a.st;
                return;
            }
            normal = a.normal;
            piece = a.piece;
            lines = a.lines;
            handle = a.handle;
            side = a.side;
            narrow = a.narrow;
            if (narrow)
                shift = a.shift;
            for (int k = 0; k < 4; ++k)
                word[k] = a.word[k];
            items = a.items;
            for (int j = 0; j < items; ++j)
                rows[j] = {a.index[j], {a.x[j], a.y[j], a.z[j]}, a.calls[j]};
        }
        __device__ void restore(AnswerSlot& a) const {
            a.status = 0;
            a.kind = kind;
            a.point = point;
            a.distance = distance;
            if (kind == int(Answer::Kind::PASS)) {
                a.face = face;
                a.st = st;
                return;
            }
            a.normal = normal;
            a.piece = piece;
            a.lines = lines;
            a.handle = handle;
            a.side = side;
            a.narrow = narrow;
            if (narrow)
                a.shift = shift;
            for (int k = 0; k < 4; ++k)
                a.word[k] = word[k];
            a.items = items;
            for (int j = 0; j < items; ++j) {
                a.group[j] = 0;
                a.sets[j] = int(SetKind::PRIVATE);
                a.index[j] = rows[j].index;
                a.calls[j] = rows[j].call;
                a.x[j] = rows[j].w.x;
                a.y[j] = rows[j].w.y;
                a.z[j] = rows[j].w.z;
            }
        }
    };
    struct AnswerCache {
        Memo* entries = nullptr;
        int* occupied = nullptr;
        unsigned size = 0;
        __device__ unsigned index(const Packet& p) const {
            return unsigned(mix64(p.key ^ (std::uint64_t(p.cell) << 32) ^ p.steps)) % size;
        }
        __device__ bool lookup(const Packet& p, AnswerSlot& a) const {
            unsigned k = index(p);
            if (!occupied[k] || !entries[k].matches(p))
                return false;
            entries[k].restore(a);
            return true;
        }
        __device__ void store(const Packet& p, const AnswerSlot& a) const {
            if (a.status)
                return;
            if (a.kind == int(Answer::Kind::EVENT)) {
                if (a.items > Memo::limit)
                    return;
                for (int j = 0; j < a.items; ++j)
                    if (a.group[j] || a.sets[j] != int(SetKind::PRIVATE))
                        return;
            } else if (a.kind != int(Answer::Kind::PASS))
                return;
            unsigned k = index(p);
            // Pilot kernels only write. No reader runs until the final pass.
            if (!atomicCAS(occupied + k, 0, 1))
                entries[k].save(p, a);
        }
    };
}  // namespace bolt::resident::wave
