#pragma once
#include "bolt/frontend/formula/formula_constants.hpp"
#include "glass.cuh"

namespace bolt::resident {
    // LIGHT follows the analytic collision row. No free-flight variate is
    // consumed by a row query. Use the same expf rounding guard as glass.
    __device__ inline Real passage_of(Real sigma, Real t, bool& retry) {
        Colour w;
        if (!glass_volume({1, {sigma, sigma, sigma}}, t, w))
            retry = true;
        return w.x;
    }

    __device__ inline int fog_box(const answer_detail::Fog& f, const answer_detail::FogBox* boxes,
                                  const AnswerTables::Plane* planes, Vec3 point) {
        std::uint64_t signs = 0;
        for (int k = 0; k < f.planes; ++k)
            signs |= std::uint64_t(dot(planes[k].n, point) - planes[k].d >= 0) << k;
        int best = -1, fewest = 65;
        Real distance = 0;
        for (int k = f.first; k < f.first + f.count; ++k) {
            const auto& b = boxes[k];
            auto diff = b.signs ^ signs;
            if (!diff)
                return b.leaving;
#ifdef __CUDA_ARCH__
            int bits = __popcll(diff);
#else
            int bits = __builtin_popcountll(diff);
#endif
            if (bits > fewest)
                continue;
            const Vec3 delta = b.centroid - point;
            const Real dist = sqrtf(dot(delta, delta));
            if (bits < fewest || dist < distance) {
                fewest = bits;
                distance = dist;
                best = b.leaving;
            }
        }
        return best;
    }

    template <class Packet, class Slot>
    __device__ bool fog_answer(const answer_detail::Fog& f, const answer_detail::FogBox* boxes,
                               const answer_kernel::View& v, const Packet& p, Vec3 d, Vec3 from, std::uint64_t key,
                               bool home, bool glass, Slot& a, Real& passage) {
        bool retry = false;
        const bool event = a.kind == int(Answer::Kind::EVENT);
        const Real length = fmaxf(0, a.distance);
        const Vec3 origin = p.leave || p.face < 0 ? from : answer_kernel::face_point(v.faces[p.face], p.st);
        Real begin = 0, finish = length, optical = length;
        if (f.solid) {
            if (!f.single_body)
                return false;
            // A homogeneous closed mesh uses the same nearest positive hit
            // as the first member of the sorted solid crossings. Search just
            // beyond the endpoint, including the plane we departed. If an
            // earlier crossing exists the segment may contain both materials.
            Real first = length * (1.0f + formula_constants::SOLID_END_MARGIN);
            const int hit = answer_kernel::nearest(v, origin, d, -1, -1, &first, 0);
            if (hit == -2)
                return false;
            if (hit >= 0) {
                const bool back = dot(d, v.pieces[hit].frame.m) >= 0;
                if (first < length) {
                    // The geometric walk excludes the departed plane. The
                    // solid winding test includes it, even for tiny positive
                    // re-hits. No other plane can precede the walk endpoint.
                    if (!p.leave || v.pieces[hit].plane != v.pieces[std::uint32_t(p.handle)].plane)
                        return false;
                    if (back)
                        begin = first;
                    else
                        finish = first;
                    // Subtract the solid length once, as the host does.
                    optical = length - (back ? first : length - first);
                } else if (back)
                    return true;
            }
        }
        passage = passage_of(f.sigma, optical, retry);
        if (retry || home || !f.count || !length)
            return !retry;
        if (event && !glass) {
            // A surface receives the attenuated weight before evaluating
            // the law, so scaling the final row would round differently.
            Packet hit = p;
            hit.w = passage * p.w;
            a.query(v, hit, d, from, key);
            if (a.status || a.kind != int(Answer::Kind::EVENT))
                return false;
        }
        Real cuts[66];
        cuts[0] = 0;
        int end = 0;
        for (int i = 0; i < f.planes; ++i) {
            const auto& plane = v.planes[i];
            const Real denom = dot(plane.n, d);
            if (!denom)
                continue;
            const Real t = (plane.d - dot(plane.n, origin)) / denom;
            if (!(t > 0 && t < length))
                continue;
            int j = end;
            while (j && cuts[j] > t)
                --j;
            if (cuts[j] == t)
                continue;
            for (int k = ++end; k > j + 1; --k)
                cuts[k] = cuts[k - 1];
            cuts[j + 1] = t;
        }
        cuts[++end] = length;
        // Prepend collisions in increasing t to the original surface row.
        // Select the original box by its uncut midpoint before clipping
        // the optical interval against the solid.
        int lo = 0, hi = end;
        while (lo < hi && cuts[lo + 1] <= begin)
            ++lo;
        while (hi > lo && cuts[hi - 1] >= finish)
            --hi;
        const int shift = 2 * (hi - lo);
        if (a.items + shift > int(sizeof(a.calls)) || a.items + shift > 255)
            return false;
        for (int i = a.items - 1; i >= 0; --i) {
            a.calls[i + shift] = a.calls[i];
            a.sets[i + shift] = a.sets[i];
            a.group[i + shift] = a.group[i];
            a.index[i + shift] = a.index[i];
            a.x[i + shift] = a.x[i];
            a.y[i + shift] = a.y[i];
            a.z[i + shift] = a.z[i];
        }
        a.items += shift;
        Real before = 1;
        for (int i = lo; i < hi; ++i) {
            const auto mid = origin + (0.5f * (cuts[i] + cuts[i + 1])) * d;
            const int box = fog_box(f, boxes, v.planes, mid);
            const Real after = i + 1 == hi && finish == length
                                   ? passage
                                   : passage_of(f.sigma, fminf(cuts[i + 1], finish) - begin, retry);
            if (retry || box < 0)
                return false;
            for (int j = 0; j < 2; ++j) {
                int k = 2 * (i - lo) + j;
                const Colour w = (before - after) * (j ? p.w : f.albedo * p.w);
                a.calls[k] = int(j ? AnswerItem::INCIDENT : AnswerItem::ADD);
                a.sets[k] = int(SetKind::PRIVATE);
                a.group[k] = 0;
                a.index[k] = box;
                a.x[k] = w.x;
                a.y[k] = w.y;
                a.z[k] = w.z;
            }
            before = after;
        }
        return true;
    }
}
