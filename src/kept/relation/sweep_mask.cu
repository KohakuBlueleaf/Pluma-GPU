// The sweep kernels of sweep_mask.cuh (its types and helpers stay there), compiled once.
#include "sweep_device.cuh"

namespace bolt::resident::sweep {
    __global__ void __launch_bounds__(128) route_masked(Sweep s) {
        using answer_kernel::Meeting;
        constexpr int bins = Round::bins;
        const auto range = s.round->range[RouteMasked];
        const auto& b = s.live();
        for (int j = range.begin + blockIdx.x * blockDim.x + threadIdx.x; j < range.end; j += gridDim.x * blockDim.x) {
            const int i = s.order[j];
            const int o = b.origin[i];
            if (!alive(s, o))
                continue;
            const Packet p = b.get(i);
            const auto& cell = s.v.cells[p.cell];
            const auto& c = s.v.geo.cells[p.cell];
            const auto& v = cell.answer;
            const auto mask = cell.mask;
            const Vec3 d = kept_gpu::local(c, p.d), from = kept_gpu::local(c, p.point - c.origin);
            auto hit = [&](int face, Vec2 st, Vec3 q, bool back) {
                for (int k = v.in_face_first[face]; k < v.in_face_first[face + 1]; ++k) {
                    const int piece = v.in_face[k];
                    const auto& pc = v.pieces[piece];
                    if (back && (pc.flags & AnswerTables::BACK_ACROSS))
                        continue;
                    if (answer_kernel::point_in_triangle_2d(st, pc.st.data()) && covered(v, mask, piece, q))
                        return piece;
                }
                return -1;
            };
            // kind: Pass (g: face, st, point) or SurfaceLaw (g: piece, back, point, distance, face); -1: the host.
            int kind = -1, patch = -1;
            Meeting g;
            if (v.pieces[0].face < 0) {
                const Vec3 start = p.leave || p.face < 0 ? from : answer_kernel::face_point(v.faces[p.face], p.st);
                g = answer_kernel::march(v, start, d, p.leave ? v.pieces[0].plane : -1);
                if (g.kind == Meeting::EXIT)
                    kind = Pass;
                else if (g.kind == Meeting::SURFACE) {
                    const auto& pc = v.pieces[g.piece];
                    if (!covered(v, mask, g.piece, g.point)) {
                        g = answer_kernel::march(v, start, d, pc.plane);
                        if (g.kind == Meeting::EXIT)
                            kind = Pass;
                    } else if (covered(v, mask, g.piece, mask_point(pc, g.point)) && v.laws.numbers) {
                        patch = answer_kernel::find_patch(v, g.piece, g.back ? -1 : 1, g.point, -1);
                        if (patch >= 0 && !v.patches[patch].uniform && !v.patches[patch].box)
                            kind = SurfaceLaw;
                    }
                }
            } else if (p.leave || p.face >= 0) {
                const Vec3 start = p.leave ? from : answer_kernel::face_point(v.faces[p.face], p.st);
                bool passed = false;
                if (p.leave) {
                    const int f = v.pieces[std::uint32_t(p.handle)].face;
                    if (dot(d, v.faces[f].normal) > 0) {
                        g.face = f;
                        g.point = start;
                        g.st = answer_kernel::face_coords(v.faces[f], start);
                        kind = Pass;
                        passed = true;
                    }
                } else {
                    g.piece = hit(p.face, p.st, start, false);
                    g.point = start;
                }
                bool open = !passed;
                if (open && g.piece < 0) {
                    if (!answer_kernel::ray_exit(v, start, d, &g.distance, &g.face, &g.st, &g.point))
                        open = false;
                    else {
                        g.piece = hit(g.face, g.st, g.point, true);
                        if (g.piece < 0) {
                            kind = Pass;
                            open = false;
                        } else
                            g.back = true;
                    }
                }
                if (open) {
                    const auto& pc = v.pieces[g.piece];
                    if (covered(v, mask, g.piece, mask_point(pc, g.point)) && v.laws.numbers) {
                        bool out = false;
                        const int at = answer_kernel::locate(
                            v, pc.face, answer_kernel::face_coords(v.faces[pc.face], g.point), d, &out);
                        patch = answer_kernel::find_patch(v, g.piece, g.back ? -1 : 1, g.point,
                                                          at < 0 ? -1
                                                          : out  ? v.out_ref_piece[at]
                                                                 : v.in_ref_piece[at]);
                        if (patch >= 0 && !v.patches[patch].uniform && !v.patches[patch].box)
                            kind = SurfaceLaw;
                    }
                }
            }
            if (kind < 0) {
                fail(s, o, HostPiece);
                continue;
            }
            // Walker::record's face order at edges and corners, for SurfaceLaw's survey and share.
            int record_piece = -1;
            Vec2 record_st{};
            if (kind == SurfaceLaw && cell.draws && !p.mixed && p.shared < s.v.cfg.depth)
                for (int f = 0; f < v.face_count; ++f) {
                    const auto& face = v.faces[f];
                    const Vec3 z = g.point - face.origin;
                    if (fabsf(dot(face.normal, z)) > v.entry_settle * fmaxf(1, sqrtf(dot(z, z))))
                        continue;
                    const Vec2 st = answer_kernel::face_coords(face, g.point);
                    bool out = false;
                    const int at = answer_kernel::locate(v, f, st, d, &out);
                    if (at < 0)
                        continue;
                    record_piece = out ? v.out_ref_piece[at] : v.in_ref_piece[at];
                    record_st = st;
                    break;
                }
            // The visit's step, as Walker::trace counts it before the answer.
            b.steps[i] = p.steps + 1;
            auto& st = s.origins[o];
            atomicAdd(&st.steps, 1);
            if (p.leave)
                atomicAdd(&st.dispatched, 1);
            auto& m = s.meet[i];
            m.face = g.face;
            m.piece = g.piece;
            m.side = g.back ? -1 : 1;
            m.patch = patch;
            m.record_piece = record_piece;
            m.distance = g.distance;
            m.st = g.st;
            m.record_st = record_st;
            m.point = g.point;
            m.normal = {};
            const int bin = kind == Pass ? (p.cell * 31 + g.face) & (bins - 1) : (p.cell * 61 + g.piece) & (bins - 1);
            m.kind = kind;
            m.bin = bin;
            atomicAdd(&s.round->histogram[kind * bins + bin], 1);
        }
    }
    inline namespace kernels {
        void set_state_mask(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
