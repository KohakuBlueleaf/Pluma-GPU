// The sweep kernels of a plain cell's meeting: the march, its patch and the boundary record.
#include "sweep_device.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        // The geometric meeting of a plain cell (answer_one before the event),
        // its patch and the boundary record; the visit goes to its answer kind.
        // enter's step for a beam that a plain pass has just put on the exit face of its
        // cell: the crossing, the roulette and the cut, the entry locate and its row, the
        // rows and sums flushed. 0: the beam is in an ordinary cell, ready to route (entry:
        // its entry piece); 1: it ended or failed; 2: the next cell is not ordinary, q is
        // left as it was and goes to the next round as kind<Pass> sends it.
        template <bool Warp>
        __device__ inline int chain_enter(const Sweep& s, Packet& q, int o, LocateScratch& sh, int lane, bool writer,
                                          int* entry) {
            Crossings local;
            WalkerImpl<Crossings> w{s.v, local};
            const Packet before = q;
            if (const int reason = Warp ? warp_cross(w, q, -1, sh, lane) : w.cross(q, -1)) {
                if (writer)
                    fail(s, o, reason);
                return 1;
            }
            if (q.cell >= 0) {
                const auto& m = s.v.cells[q.cell];
                if ((s.v.fogs && s.v.fogs[q.cell].sigma > 0) || m.glass.ior > 0 || m.mask.factor > 0) {
                    q = before;
                    return 2;
                }
            }
            bool live = false;
            const bool ended = roulette_ends(s, q, w.r);
            if (!ended && q.cell >= 0 && peak(q.w) > 0) {
                if (peak(q.w) <= q.cut || q.steps >= s.v.cfg.max_steps || q.events >= s.v.cfg.max_events)
                    w.r.cut = w.r.cut + q.w;
                else {
                    const auto& m = s.v.cells[q.cell];
                    if (!m.traceable) {
                        if (writer)
                            fail(s, o, Unsupported);
                        return 1;
                    }
                    bool out = false;
                    const Vec3 local_d = kept_gpu::local(s.v.geo.cells[q.cell], q.d);
                    const int at = Warp ? warp_locate(m.answer, q.face, q.st, local_d, &out, sh, lane)
                                        : answer_kernel::locate(m.answer, q.face, q.st, local_d, &out);
                    if (out) {
                        if (writer)
                            fail(s, o, Channel);
                        return 1;
                    }
                    *entry = at;
                    q.in_face = at >= 0 ? q.face : m.answer.face_count;
                    if (at >= 0 && !w.add(Crossing, s.v.map[m.in + at], q.w)) {
                        if (writer)
                            fail(s, o, Space);
                        return 1;
                    }
                    live = true;
                }
            }
            if (writer) {
                flush_rows(s, o, local, w.r.count);
                flush_sums(s, o, w.r);
            }
            return live ? 0 : 1;
        }

        // Under Warp a whole warp routes one beam: every lane runs the same
        // scalar steps, the march is the warp's, and lane 0 writes.
        template <bool Warp, bool Packed> __global__ void __launch_bounds__(threads) route_ordinary(Sweep s) {
            if (Warp ? s.round->n >= s.warp_below : s.round->n < s.warp_below)
                return;
            // Both routes march the same geometry. Only a surface needs the paired answer.
            static_assert(RouteGlass == RouteOrdinary + 1);
            const auto ordinary = s.round->range[RouteOrdinary];
            const Range range{ordinary.begin, s.pair_route ? s.round->range[RouteGlass].end : ordinary.end};
            const auto& b = s.live();
            __shared__ int stacks[Warp ? threads / 32 : 1][Warp ? warp_stack : 1];
            __shared__ LocateScratch locate_scratch[Warp ? threads / 32 : 1];
            auto& lsh = locate_scratch[Warp ? threadIdx.x / 32 : 0];
            const int lane = threadIdx.x & 31;
            int* stack = stacks[Warp ? threadIdx.x / 32 : 0];
            const int first = Warp ? global_thread() / 32 : global_thread();
            const int stride = Warp ? gridDim.x * blockDim.x / 32 : gridDim.x * blockDim.x;
            const bool writer = !Warp || !lane;
            auto locate = [&](const answer_kernel::View& v, int face, Vec2 st, Vec3 d, bool* out) {
                if constexpr (Warp)
                    return warp_locate(v, face, st, d, out, lsh, threadIdx.x & 31);
                else
                    return answer_kernel::locate(v, face, st, d, out);
            };
            int i = -1;
            bool paired = false, chained = false;
            for (int j = range.begin + first; j < range.end; j += stride) {
                paired = j >= ordinary.end;
                chained = false;
                i = s.order[j];
                const int o = b.origin[i];
                if (!uniform_alive<Warp>(s, o))
                    continue;
                Packet p = b.get(i);
                int entered = s.meet[i].record_piece;
                long long last = clock64();
                long long r0 = last;
            visit:
                const auto& cell = s.v.cells[p.cell];
                const auto& c = s.v.geo.cells[p.cell];
                const auto& v = cell.answer;
                auto march = [&](const answer_kernel::View& v, Vec3 o, Vec3 d, int skip) {
                    if (s.rt_piece && !paired && !chained)
                        return march_by<Packed>(
                            v, o, d,
                            [&](Real& t) {
                                const int hit = s.rt_piece[i];
                                if (hit >= 0)
                                    t = s.rt_t[i];
                                return hit;
                            },
                            cell.route_faces);
                    if constexpr (Warp)
                        return march_by(v, o, d,
                                        [&](Real& t) { return warp_nearest(v, o, d, skip, -1, &t, 0, stack, lane); });
                    else
                        return answer_kernel::march<Packed>(v, o, d, skip, nullptr, cell.route_leaves,
                                                            cell.route_faces);
                };
                const Vec3 d = kept_gpu::local(c, p.d), from = kept_gpu::local(c, p.point - c.origin);
                using answer_kernel::Meeting;
                Meeting g;
                bool host = !v.covered;
                if (host) {
                } else if (p.leave) {
                    g = leave_meet_by(v, p, d, from, [&](Vec3 o, Vec3 dd, int skip) { return march(v, o, dd, skip); });
                } else if (p.face >= 0) {
                    const Vec3 q = answer_kernel::face_point(v.faces[p.face], p.st);
                    bool met = false;
                    for (int k = v.in_face_first[p.face]; k < v.in_face_first[p.face + 1] && !met && !host; ++k) {
                        int piece;
                        std::uint32_t flags;
                        if (answer_kernel::face_candidate<Packed>(v, cell.route_faces, k, p.st, false, piece, flags)) {
                            if (flags & AnswerTables::HOST_MEETING)
                                host = true;
                            g.kind = Meeting::SURFACE;
                            g.distance = 0;
                            g.piece = piece;
                            g.back = false;
                            g.face = p.face;
                            g.st = p.st;
                            g.point = q;
                            met = true;
                        }
                    }
                    if (!met && !host)
                        g = march(v, q, d, -1);
                } else
                    g = march(v, from, d, -1);
                if (writer)
                    split_at(i, 4, last);
                if (host || g.kind == Meeting::HOST) {
                    if (writer) {
                        fail(s, o, HostPiece);
                        split_at(i, 8, r0);
                    }
                    continue;
                }
                int kind = g.kind == Meeting::ABSORBED ? Ended : g.kind == Meeting::EXIT ? Pass : Wrapped;
                int patch = -1, record_piece = -1;
                Vec2 record_st{};
                if (g.kind == Meeting::SURFACE && paired) {
                    kind = GlassEvent;
                } else if (g.kind == Meeting::SURFACE) {
                    const auto& pc = v.pieces[g.piece];
                    if (pc.flags & AnswerTables::HOST_MEETING) {
                        if (writer) {
                            fail(s, o, HostPiece);
                            split_at(i, 8, r0);
                        }
                        continue;
                    }
                    int entry = -1;
                    if (v.formula) {
                        if (pc.face >= 0) {
                            // A front hit on the incoming face was made directly
                            // at p.st. Keep that owner instead of projecting the
                            // same point back to st and rounding it a second time.
                            if (s.reuse_entry && !p.leave && !g.back && g.face == pc.face && p.face == pc.face) {
                                const int at = entered;
                                entry = at < 0 ? -1 : v.in_ref_piece[at];
                            } else {
                                bool leaves = false;
                                const int e = locate(v, pc.face, answer_kernel::face_coords(v.faces[pc.face], g.point),
                                                     d, &leaves);
                                entry = e < 0 ? -1 : leaves ? v.out_ref_piece[e] : v.in_ref_piece[e];
                            }
                        }
                        if (writer)
                            split_at(i, 5, last);
                        answer_kernel::PatchScan scan;
                        patch = answer_kernel::find_patch(v, g.piece, g.back ? -1 : 1, g.point, entry,
                                                          probing && writer ? &scan : nullptr);
                        if (writer)
                            split_at(i, 6, last);
                        if (probing && writer) {
                            probe.split[size_t(i) * splits + patch_branch] = scan.branch;
                            probe.split[size_t(i) * splits + patch_candidates] = scan.candidates;
                        }
                        if (patch >= 0 && !v.patches[patch].box)
                            kind = v.patches[patch].uniform ? SurfaceUniform : v.laws.numbers ? SurfaceLaw : Wrapped;
                    }
                    // The walker's outcome of the other meetings: no patch (or no formula) is an event with no
                    // rows and no law handle, absorbed when the cell does not draw and NoLaw when it does; a
                    // box patch or a law patch without numbers is the host's law.
                    if (kind == Wrapped) {
                        const int reason = patch < 0 ? (cell.draws ? NoLaw : Done) : HostLaw;
                        if (reason != Done) {
                            if (writer) {
                                fail(s, o, reason);
                                split_at(i, 8, r0);
                            }
                            continue;
                        }
                        kind = Ended;
                    }
                    // Keep Walker::record's face order at edges and corners.
                    // Only SurfaceLaw and SurfaceUniform consume this result,
                    // and both apply the same eligibility test.
                    const bool record = (kind == SurfaceLaw || kind == SurfaceUniform) &&
                                        (!s.reuse_entry || (cell.draws && !p.mixed && p.shared < s.v.cfg.depth));
                    for (int f = 0; record && f < v.face_count; ++f) {
                        const auto& face = v.faces[f];
                        const Vec3 z = g.point - face.origin;
                        if (fabsf(dot(face.normal, z)) > v.entry_settle * fmaxf(1, sqrtf(dot(z, z))))
                            continue;
                        const Vec2 st = answer_kernel::face_coords(face, g.point);
                        if (s.reuse_entry && f == pc.face) {
                            if (entry < 0) {
                                continue;
                            }
                            record_piece = entry;
                        } else {
                            bool out = false;
                            const int at = locate(v, f, st, d, &out);
                            if (at < 0) {
                                continue;
                            }
                            record_piece = out ? v.out_ref_piece[at] : v.in_ref_piece[at];
                        }
                        record_st = st;
                        break;
                    }
                }
                if (chain_passes && kind == Pass && !paired && !p.mixed) {
                    // The pass, as the visit and kind<Pass> book it, then the next cell's enter.
                    if (writer) {
                        atomicAdd(&s.origins[o].steps, 1);
                        if (p.leave)
                            atomicAdd(&s.origins[o].dispatched, 1);
                    }
                    Packet q = p;
                    q.steps = p.steps + 1;
                    q.point = c.origin + world(c, g.point);
                    q.face = g.face;
                    q.st = g.st;
                    q.leave = false;
                    const int next = chain_enter<Warp>(s, q, o, lsh, lane, writer, &entered);
                    if (next == 2 && writer)
                        push_child(s, q, o);
                    if (next) {
                        if (writer)
                            split_at(i, 8, r0);
                        continue;
                    }
                    p = q;
                    chained = true;
                    goto visit;
                }
                if (!writer)
                    continue;
                split_at(i, 7, last);
                if (chained)
                    b.put(i, p, o);
                if (kind == Wrapped) {
                    classify(s, i, Wrapped, (p.cell * 2 + int(p.leave)) & (bins - 1));
                    split_at(i, 8, r0);
                    continue;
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
                const int bin =
                    kind == Pass ? (p.cell * 31 + g.face) & (bins - 1) : (p.cell * 61 + g.piece) & (bins - 1);
                classify(s, i, kind, bin);
                split_at(i, 8, r0);
            }
        }

        template __global__ void route_ordinary<false>(Sweep s);
        template __global__ void route_ordinary<false, true>(Sweep s);
        template __global__ void route_ordinary<true>(Sweep s);
        void set_state_route(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
