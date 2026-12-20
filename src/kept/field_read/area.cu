#include "backend/read/wave.hpp"
#include "backend/read/area_sample.hpp"
#include "ray_tail.hpp"
#include "read2_buffer.cuh"
#include "src/kept/relation/continuation.cuh"

namespace bolt::read2 {
    namespace {
        __global__ void candidates(kept_gpu::Geometry g, const answer_kernel::View* views, const AreaEvent* events,
                                   Pair* pairs, int n) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n || pairs[i].small >= 0)
                return;
            auto& p = pairs[i];
            const auto& event = events[-1 - p.small];
            p.small = -1;
            const auto& v = views[p.cell];
            law::Event e{};
            if (!v.covered || !v.formula || event.piece < 0 ||
                !answer_kernel::law_event(v, event.piece, event.word, e) || e.material.coated)
                return;
            // A primary event has no narrow or sharp slots. A rough
            // surface's one base slot therefore belongs to its wide kernel.
            const bool rough = event.lines == 1 && e.material.kind == law::MaterialData::ROUGH;
            if (!rough && (event.lines || e.material.kind != law::MaterialData::LAMBERT))
                return;
            const auto prep = rough ? law::rough_prepare(v.laws, e.material, e.frame, -1.0f * e.along)
                                    : RoughPrepared{};
            const auto& c = g.cells[p.cell];
            using namespace answer_kernel::plain_law;
            const auto& pc = v.pieces[event.piece];
            const auto* w = event.word;
            const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                               ? Vec2{fixed(w[1] >> 32, 3), fixed(w[1] & 0xffffffffu, 3)}
                               : Vec2{unpack(w[1]), unpack(w[2])};
            const Vec3 point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
            const auto kernel = [&](Vec3 target) {
                const Vec3 d = normalize(kept_gpu::local(c, target - c.origin) - point);
                const Real cosine = dot(d, e.frame.m);
                if (!(cosine > 0) || (e.shaded && !(dot(d, e.geometric) > 0)))
                    return Colour{};
                if (rough) {
                    const auto r = law::rough_response(v.laws, prep, e.frame, -1.0f * e.along, d);
                    const Colour base = e.cover * (cosine * r.diffuse);
                    return r.pdf > 0 ? base + (e.cover * cosine) * r.reflected : base;
                }
                return e.cover * ((cosine / PI) * e.material.rho);
            };
            if (!sample_bin(p, kernel))
                p.small = -2;
        }
    }  // namespace
    void area_wave(kept_gpu::Geometry g, const std::vector<TailCell>& cells, const std::vector<AreaEvent>& events,
                   Pair* pairs, int n) {
        std::vector<answer_kernel::View> views(cells.size());
        for (size_t i = 0; i < cells.size(); ++i)
            if (cells[i].answer)
                views[i] = answer_device_view(*cells[i].answer);
        Buffer<answer_kernel::View> device;
        Buffer<AreaEvent> input;
        device.upload(views.data(), views.size());
        input.upload(events.data(), events.size());
        measure("candidates", candidates, (n + 127) / 128, 128, nullptr, [&] {
            candidates<<<(n + 127) / 128, 128>>>(g, device.p, input.p, pairs, n);
        });
        check(cudaGetLastError());
    }
}  // namespace bolt::read2
