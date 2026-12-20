#pragma once
#include "decision.cuh"

namespace bolt::assembly2 {
#define RD BOLT_HOST_DEVICE inline
    struct Sample {
        Vec3 d;
        Real weight;
        Vec2 offset;
    };
    struct Pattern {
        Vec3 local;
        Real weight;
        Vec2 moment;
        int first, count;
        bool divided;
    };
    struct Target {
        int entry, face;
    };
    struct Line {
        int key;
        Real v[5];
    };
    struct Term {
        Line line;
        int repeat;
    };
    struct Block {
        Term terms[8];
        int next;
    };
    struct LeafResult {
        Result r;
        int first, terms, lookups;
    };
    struct Answer {
        int start, count;
        int tested, receivers, idle, splits, empty, tests, lookups, strata;
        Real sink, lost, distance, spread;
        Real sink_m[4], lost_m[4];
    };
    struct View {
        const Sender* senders;
        const Target* targets;
        const Frame* frames;
        const Pattern* patterns;
        const Sample* samples;
        const Run* lists;
        const Candidate* faces;
        const int* offsets;
        const Item* items;
        const Root* roots;
        Real boundary;
    };
    RD Vec3 rotate(Frame f, Vec3 d) {
        return d.x * f.t1 + d.y * f.t2 + d.z * f.m;
    }
    // Match locate.cpp's polynomial and fast-path threshold. Within that
    // threshold the coordinate is certainly inside the FP32 boundary band.
    // A second coordinate at the outer edge of the band needs host libm.
    struct Held {
        int start, nx, ny;
        RD int index(int j) const { return start + j % nx + 4 * (j / nx); }
        RD int size() const { return nx * ny; }
        RD bool set(Frame f, Vec3 d, Real boundary) {
            const Real x = dot(d, f.t1), y = dot(d, f.t2), ax = fabsf(x), ay = fabsf(y);
            const Real r = sqrtf(x * x + y * y);
            Real t = r > 0 ? fminf(ax, ay) / fmaxf(ax, ay) : 0;
            const bool upper = t > 0.4142135623730951f;
            Real u = upper ? (1.f - t) / (1.f + t) : t, q = u * u;
            Real z =
                u * (1.f + q * (-1.f / 3 +
                                q * (1.f / 5 + q * (-1.f / 7 + q * (1.f / 9 + q * (-1.f / 11 + q * (1.f / 13)))))));
            constexpr Real pi4 = 3.14159265358979323846f / 4;
            Real minor = r * (upper ? pi4 - z : z) / pi4;
            Real a = ax >= ay ? r : minor, b = ax >= ay ? minor : r;
            Real sx = .5f * ((x >= 0 ? a : -a) + 1), sy = .5f * ((y >= 0 ? b : -b) + 1);
            int ix = interval(sx, 4), iy = interval(sy, 4);
            nx = ny = 1;
            Real rx = roundf(sx * 4), ry = roundf(sy * 4);
            Real dx = fabsf(sx * 4 - rx), dy = fabsf(sy * 4 - ry);
            if (!(r > 0) || dx <= 1e-5f || dy <= 1e-5f) {
                if (!(boundary > 2e-5f))
                    return false;
                if (rx > 0 && rx < 4) {
                    if (fabsf(dx - 4 * boundary) <= 1e-5f)
                        return false;
                    if (dx <= 4 * boundary) {
                        ix = int(rx) - 1;
                        nx = 2;
                    }
                }
                if (ry > 0 && ry < 4) {
                    if (fabsf(dy - 4 * boundary) <= 1e-5f)
                        return false;
                    if (dy <= 4 * boundary) {
                        iy = int(ry) - 1;
                        ny = 2;
                    }
                }
            }
            start = ix + 4 * iy;
            return true;
        }
    };
    struct Pool {
        Block* data;
        int* used;
        int capacity;
        RD int allocate() const {
#ifdef __CUDA_ARCH__
            return atomicAdd(used, 1);
#else
            return (*used)++;
#endif
        }
    };
    // Combine the original hits before projecting. When a direction lands
    // on an angular boundary each held square gets the same share and moment.
    // Store that value once and repeat its additions, without multiplying.
    struct Packed {
        Hit* data;
        int* links;
        RD Hit load(int i) const { return data[i]; }
        RD void store(int i, Hit h) { data[i] = h; }
        RD int& link(int i) const { return links[i]; }
    };
    template <class Output, bool runs = false>
    RD bool combine_terms(const View& v, const Pattern& a, Frame frame, Vec3 d, Output& list, LeafResult& out,
                          Pool pool, int* prefix = nullptr) {
        out.first = -1;
        out.terms = out.lookups = 0;
        int block = -1;
        // Keyed by receiving piece. Different pieces have disjoint row
        // ranges, so first-seen order is sufficient. Duplicate hits still
        // enter the same FP32 sum in original clipping order.
        unsigned long long occupied = 0;
        int heads[64], seen[64], used = 0;
        int n = 0;
        for (int j = 0; j < out.r.count; ++j) {
            Hit h = list.load(j);
            Held direction;
            if (!direction.set(v.frames[v.targets[h.piece].face], d, v.boundary))
                return false;
            h.mass = (1.f / direction.size()) * h.mass;
            int bucket = (unsigned(h.piece) * 2654435761u) >> 26;
            auto bit = 1ull << bucket;
            int head = (occupied & bit) ? heads[bucket] : -1;
            int i = head;
            while (i >= 0 && list.load(i).piece != h.piece)
                i = list.link(i);
            if (i >= 0) {
                Hit prior = list.load(i);
                prior.mass += h.mass;
                prior.offset = prior.offset + h.mass * h.offset;
                list.store(i, prior);
            } else {
                list.link(n) = head;
                occupied |= bit;
                heads[bucket] = n;
                list.store(n++, {h.piece, h.mass, h.mass * h.offset});
            }
        }
        // A nonempty angular pattern produces at least one term per
        // distinct receiver. Reserve that guaranteed prefix as one run.
        int contiguous = 0, base = 0;
        if constexpr (runs) {
            contiguous = a.count ? (n + 7) / 8 : 0;
            *prefix = contiguous;
            if (contiguous) {
#ifdef __CUDA_ARCH__
                base = atomicAdd(pool.used, contiguous);
#else
                base = *pool.used;
                *pool.used += contiguous;
#endif
                if (base + contiguous > pool.capacity)
                    return false;
            }
        }
        int last = -1, repeat = 1;
        Vec3 weights[16];
        unsigned mask = 0;
        for (int j = 0; j < n; ++j) {
            Hit h = list.load(j);
            Target target = v.targets[h.piece];
            if (target.face != last) {
                last = target.face;
                Frame f = v.frames[last];
                Held held;
                if (!held.set(f, d, v.boundary))
                    return false;
                repeat = held.size();
                int pos = 0;
                while (pos < used && seen[pos] != last)
                    ++pos;
                if (pos == used) {
                    if (used == 64)
                        return false;
                    seen[used++] = last;
                    out.lookups += a.count;
                }
                mask = 0;
                for (int i = 0; i < a.count; ++i) {
                    auto sample = v.samples[a.first + i];
                    if (!held.set(f, rotate(frame, sample.d), v.boundary))
                        return false;
                    Real w = sample.weight * (1.f / held.size());
                    for (int k = 0; k < held.size(); ++k) {
                        int sq = held.index(k);
                        if (!(mask & (1u << sq)))
                            weights[sq] = {};
                        mask |= 1u << sq;
                        weights[sq] = weights[sq] + Vec3{w, w * sample.offset.x, w * sample.offset.y};
                    }
                }
            }
            for (int k = 0; k < 16; ++k) {
                if (!(mask & (1u << k)))
                    continue;
                if (out.terms % 8 == 0) {
                    int next = out.terms / 8 < contiguous ? base + out.terms / 8 : pool.allocate();
                    if (next >= pool.capacity)
                        return false;
                    if (block < 0)
                        out.first = next;
                    else
                        pool.data[block].next = next;
                    block = next;
                }
                auto w = weights[k];
                Real mass = h.mass;
                Vec2 pos = h.offset;
                pool.data[block].terms[out.terms++ % 8] = {
                    {target.entry + k,
                     {a.weight * w.x * mass, a.weight * w.x * pos.x, a.weight * w.x * pos.y, a.weight * mass * w.y,
                      a.weight * mass * w.z}},
                    repeat};
            }
        }
        return true;
    }
    RD bool project_terms(const View& v, const Pattern& a, Frame frame, Vec3 d, Hit* hitsIn, LeafResult& out, Pool pool,
                          int* links) {
        Packed list{hitsIn, links};
        return combine_terms(v, a, frame, d, list, out, pool);
    }

    constexpr int hashSize = 1024, classLimit = 256;
    struct Spread {
        Group groups[classLimit];
        int n;
        RD bool add(const Group& g, Real w) {
            int j = n;
            while (j && groups[j - 1].face > g.face)
                --j;
            if (j && groups[j - 1].face == g.face)
                --j;
            else {
                if (n == classLimit)
                    return false;
                for (int k = n; k > j; --k)
                    groups[k] = groups[k - 1];
                groups[j] = {g.face, {}};
                ++n;
            }
            for (int s = 0; s < 4; ++s)
                groups[j].quarter[s] += w * g.quarter[s];
            return true;
        }
        RD Real effect() const {
            Real row[4]{}, col[classLimit], total = 0;
            for (int s = 0; s < 4; ++s)
                for (int j = 0; j < n; ++j) {
                    Real x = groups[j].quarter[s];
                    row[s] += x;
                    if (!s)
                        col[j] = 0;
                    col[j] += x;
                    total += x;
                }
            Real phi = 0;
            if (total > 0)
                for (int s = 0; s < 4; ++s)
                    for (int j = 0; j < n; ++j) {
                        Real rc = row[s] * col[j];
                        if (rc > 0) {
                            Real d = groups[j].quarter[s] - rc / total;
                            phi += d * d / rc;
                        }
                    }
            return phi;
        }
    };

    RD void accumulate_leaf(Answer& out, const Pattern& a, const LeafResult& leaf, Real& mass, Real& depth) {
        const auto& r = leaf.r;
        out.tested += r.tested;
        out.receivers += r.receivers;
        out.idle += r.idle;
        out.splits += r.splits;
        out.empty += r.empty;
        out.tests += r.tests;
        out.lookups += leaf.lookups;
        out.strata += a.divided;
        Real w = a.weight;
        depth += w * r.depth;
        mass += w * r.mass;
        out.sink += w * r.sink;
        out.lost += w * r.lost;
        out.sink_m[0] += w * r.sink_pos.x;
        out.sink_m[1] += w * r.sink_pos.y;
        out.sink_m[2] += w * r.sink * a.moment.x;
        out.sink_m[3] += w * r.sink * a.moment.y;
        out.lost_m[0] += w * r.lost_pos.x;
        out.lost_m[1] += w * r.lost_pos.y;
        out.lost_m[2] += w * r.lost * a.moment.x;
        out.lost_m[3] += w * r.lost * a.moment.y;
    }
    // A thread owns all updates to its square. The hash changes where a
    // row lives, never the sequence of FP32 updates to that row.
    RD bool finish_column(const View& v, int square, int begin, const LeafResult* results, const Group* groups,
                          const Block* blocks, Line* table, Answer& out) {
        Spread spread;
        spread.n = 0;
        Real mass = 0, depth = 0;
        out = {};
        for (int l = v.offsets[square]; l < v.offsets[square + 1]; ++l) {
            const auto& a = v.patterns[(~v.items[l].patch) / 2];
            const auto& leaf = results[l - begin];
            const auto& r = leaf.r;
            if (r.count < 0)
                return false;
            accumulate_leaf(out, a, leaf, mass, depth);
            Real w = a.weight;
            for (int j = 0; j < r.groups; ++j)
                if (!spread.add(groups[r.groupStart + j], w))
                    return false;
            int block = leaf.first;
            for (int j = 0; j < leaf.terms; ++j) {
                if (j && j % 8 == 0)
                    block = blocks[block].next;
                const auto& term = blocks[block].terms[j % 8];
                const auto& line = term.line;
                int i = (unsigned(line.key) * 2654435761u) >> (32 - 10);
                while (table[i].key >= 0 && table[i].key != line.key)
                    i = (i + 1) % hashSize;
                int k = 0;
                if (table[i].key < 0) {
                    if (++out.count == hashSize)
                        return false;
                    table[i] = line;
                    ++k;
                }
                for (; k < term.repeat; ++k)
                    for (int t = 0; t < 5; ++t)
                        table[i].v[t] += line.v[t];
            }
        }
        out.distance = mass > 0 ? depth / mass : 0;
        out.spread = spread.effect();
        return true;
    }
#undef RD
}  // namespace bolt::assembly2
