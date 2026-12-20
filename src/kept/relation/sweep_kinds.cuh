#pragma once
// R4 per-answer-kind dense-range kernels for the bulk device-driven GPU sweep.
// Strictly material-agnostic: dispatches only by answer kind / structural flags.
// No per-lane stack or recursion, no AnswerSlot, no host-visible per-round parameters.
// Queued beams never carry Home (roots kernel handles home samples before queueing).

#include "sweep.cuh"
#include "sweep_locate.cuh"
#include "sweep_kind_launch.cuh"

namespace bolt::resident::sweep {

    namespace kind_detail {
        static_assert(law::draws == 16, "SurfaceLaw half-warp kernel requires law::draws == 16");

        // Warp-uniform / half-warp-uniform alive() checks: another warp can flip
        // origins[origin].reason at any time, so multi-lane kernels MUST read once
        // on lane 0 and broadcast to prevent warp splits before collectives.
        __device__ __forceinline__ bool alive16(const Sweep& s, int origin, unsigned mask16, int lane16) {
            const int a = (lane16 == 0) ? (alive(s, origin) ? 1 : 0) : 0;
            return __shfl_sync(mask16, a, threadIdx.x & 16) != 0;
        }
        __device__ __forceinline__ bool alive32(const Sweep& s, int origin, int lane) {
            const int a = (lane == 0) ? (alive(s, origin) ? 1 : 0) : 0;
            return __shfl_sync(0xffffffffu, a, 0) != 0;
        }

        __device__ __forceinline__ float sum16(unsigned mask16, float x) {
            x += __shfl_xor_sync(mask16, x, 8);
            x += __shfl_xor_sync(mask16, x, 4);
            x += __shfl_xor_sync(mask16, x, 2);
            x += __shfl_xor_sync(mask16, x, 1);
            return x;
        }

        __device__ __forceinline__ int sum16_int(unsigned mask16, int x) {
            x += __shfl_xor_sync(mask16, x, 8);
            x += __shfl_xor_sync(mask16, x, 4);
            x += __shfl_xor_sync(mask16, x, 2);
            x += __shfl_xor_sync(mask16, x, 1);
            return x;
        }

        __device__ __forceinline__ int exscan16_int(unsigned mask16, int lane16, int val, int& total) {
            int x = val;
            int t = __shfl_up_sync(mask16, x, 1);
            if (lane16 >= 1)
                x += t;
            t = __shfl_up_sync(mask16, x, 2);
            if (lane16 >= 2)
                x += t;
            t = __shfl_up_sync(mask16, x, 4);
            if (lane16 >= 4)
                x += t;
            t = __shfl_up_sync(mask16, x, 8);
            if (lane16 >= 8)
                x += t;
            total = __shfl_sync(mask16, x, (threadIdx.x & 16) + 15);
            return x - val;
        }

        __device__ __forceinline__ float exscan16_float(unsigned mask16, int lane16, float val, float& total) {
            float x = val;
            float t = __shfl_up_sync(mask16, x, 1);
            if (lane16 >= 1)
                x += t;
            t = __shfl_up_sync(mask16, x, 2);
            if (lane16 >= 2)
                x += t;
            t = __shfl_up_sync(mask16, x, 4);
            if (lane16 >= 4)
                x += t;
            t = __shfl_up_sync(mask16, x, 8);
            if (lane16 >= 8)
                x += t;
            total = __shfl_sync(mask16, x, (threadIdx.x & 16) + 15);
            return x - val;
        }

        // Earliest-index tie-breaking argmax over 16 lanes (matches strict `>` in WalkerImpl).
        __device__ __forceinline__ void argmax16(unsigned mask16, float val, int idx, float& best_val, int& best_idx) {
            best_val = val;
            best_idx = idx;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(mask16, best_val, off);
                const int oi = __shfl_xor_sync(mask16, best_idx, off);
                if (ov > best_val || (ov == best_val && oi >= 0 && (best_idx < 0 || oi < best_idx))) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
        }

        // Bit-exact zero-sqrt/div fast_locate for face-grid piece lookup.
        // Fast path: pure orient(a, b, st) >= 0 early-exit; falls back to answer_kernel::locate
        // only when closed != 1 (<0.1% boundary/corner hits).
        __device__ __forceinline__ int fast_locate(const answer_kernel::View& v, int face, Vec2 st, Vec3 w, bool* out) {
            const AnswerTables::Face& fc = v.faces[face];
            const Real wn = answer_kernel::k_dot(w, fc.frame.m);
            if (wn == Real(0) || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y))
                return -1;
            const bool leaving = wn > Real(0);
            *out = leaving;
            const int nu = fc.nu, nv = fc.nv;
            const int iu = answer_kernel::interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
            const int iv = answer_kernel::interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
            const int cell = fc.cells_first + iu + nu * iv;
            int found = -1, closed = 0;
            const int k_begin = v.cell_first[cell], k_end = v.cell_first[cell + 1];
            for (int k = k_begin; k < k_end; ++k) {
                const int pid = v.cell_pieces[k];
                bool inside_piece = false;
                for (int q = v.entry_poly_first[pid]; q < v.entry_poly_first[pid + 1]; ++q) {
                    const Vec2* poly = v.vertices + v.poly_vertex_first[q];
                    const int count = v.poly_vertex_first[q + 1] - v.poly_vertex_first[q];
                    bool ok = true;
                    for (int e = 0; e < count; ++e) {
                        const Vec2 a = poly[e], b = poly[(e + 1) < count ? (e + 1) : 0];
                        const Vec2 d = answer_kernel::sub2(b, a);
                        if (answer_kernel::dot2(d, d) == Real(0))
                            continue;
                        if (answer_kernel::orient(a, b, st) < Real(0)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        inside_piece = true;
                        break;
                    }
                }
                if (inside_piece) {
                    ++closed;
                    found = pid;
                    if (closed > 1)
                        break;
                }
            }
            if (closed == 1) {
                const int square = answer_kernel::face_square_of(fc.frame, w, v.K);
                return (leaving ? v.out_group_first[found] : v.in_group_first[found]) + square;
            }
            if (k_begin == k_end)
                return -1;
            return answer_kernel::locate(v, face, st, w, out);
        }

        // 32-lane warp-parallel bit-exact zero-sqrt/div fast_locate for thin rounds.
        // Tests face-grid pieces across all 32 lanes in parallel; falls back to answer_kernel::locate
        // in lane 0 only when closed != 1 (<0.1% boundary/corner hits).
        __device__ __forceinline__ int warp_fast_locate(const answer_kernel::View& v, int face, Vec2 st, Vec3 w,
                                                        bool* out, int lane) {
            const AnswerTables::Face& fc = v.faces[face];
            const Real wn = answer_kernel::k_dot(w, fc.frame.m);
            if (wn == Real(0) || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y))
                return -1;
            const bool leaving = wn > Real(0);
            *out = leaving;
            const int nu = fc.nu, nv = fc.nv;
            const int iu = answer_kernel::interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
            const int iv = answer_kernel::interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
            const int cell = fc.cells_first + iu + nu * iv;
            const int k_begin = v.cell_first[cell], k_end = v.cell_first[cell + 1];
            if (k_begin == k_end)
                return -1;
            int closed = 0, found = -1;
            for (int base = k_begin; base < k_end; base += 32) {
                const int k = base + lane;
                bool inside_piece = false;
                int pid = -1;
                if (k < k_end) {
                    pid = v.cell_pieces[k];
                    for (int q = v.entry_poly_first[pid]; q < v.entry_poly_first[pid + 1]; ++q) {
                        const Vec2* poly = v.vertices + v.poly_vertex_first[q];
                        const int count = v.poly_vertex_first[q + 1] - v.poly_vertex_first[q];
                        bool ok = true;
                        for (int e = 0; e < count; ++e) {
                            const Vec2 a = poly[e], b = poly[(e + 1) < count ? (e + 1) : 0];
                            const Vec2 d = answer_kernel::sub2(b, a);
                            if (answer_kernel::dot2(d, d) == Real(0))
                                continue;
                            if (answer_kernel::orient(a, b, st) < Real(0)) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            inside_piece = true;
                            break;
                        }
                    }
                }
                const unsigned hits = __ballot_sync(0xffffffffu, inside_piece);
                const int hc = __popc(hits);
                if (hc > 0) {
                    closed += hc;
                    if (closed == 1) {
                        const int win_lane = __ffs(hits) - 1;
                        found = __shfl_sync(0xffffffffu, pid, win_lane);
                    } else {
                        break;
                    }
                }
            }
            if (closed == 1) {
                const int square = answer_kernel::face_square_of(fc.frame, w, v.K);
                return (leaving ? v.out_group_first[found] : v.in_group_first[found]) + square;
            }
            int res = -1;
            if (lane == 0)
                res = answer_kernel::locate(v, face, st, w, out);
            return __shfl_sync(0xffffffffu, res, 0);
        }

        // 3-lane parallel glass_volume (lanes 0, 1, 2 evaluate R, G, B double exp2 simultaneously).
        __device__ __forceinline__ bool warp_glass_volume(const answer_detail::Glass& glass, Real distance,
                                                          Colour& volume, int lane) {
            float val = 0.0f;
            int retry = 0;
            if (lane < 3) {
                const Real sigma = (lane == 0) ? glass.sigma.x : (lane == 1) ? glass.sigma.y : glass.sigma.z;
                const Real power = -sigma * distance;
                if (power < -88.0f || power > 0.0f) {
                    retry = 1;
                } else {
                    const double z = double(power) * (double(0x1.71547652b82fep+0L) * 32.0);
                    const double k = nearbyint(z), r = z - k;
                    const double h =
                        (double(0x1.c6af84b912394p-5L) / 32768.0) * r + (double(0x1.ebfce50fac4f3p-3L) / 1024.0);
                    const double a = (double(0x1.62e42ff0c52d6p-1L) / 32.0) * r + 1.0;
                    const double x = (h * (r * r) + a) * exp2(k / 32.0);
                    val = float(x);
                    if (fabs(x - double(val)) >= double(0.499999L) * (nextafterf(val, INFINITY) - val))
                        retry = 1;
                }
            }
            if (__ballot_sync(0xffffffffu, retry != 0))
                return false;
            volume.x = __shfl_sync(0xffffffffu, val, 0);
            volume.y = __shfl_sync(0xffffffffu, val, 1);
            volume.z = __shfl_sync(0xffffffffu, val, 2);
            return true;
        }

        // Per-half-warp shared state for Kind::SurfaceLaw.
        // Eliminates 16x redundant event/rough/budget/lobe setup and keeps register count <= 80.
        // Unions the 32-slot half-warp receiver merge table (Step A) with Step C's child draw
        // staging so total smem stays <= 16 KB/block (3 blocks/SM = 48 KB -> 50% occupancy).
        static constexpr int kMergeSlots = 32;
        struct SurfaceLawShared {
            std::uint64_t w[4];
            law::Event event;
            RoughPrepared prep;
            alignas(8) Colour budget_ref;
            alignas(8) Colour budget_dif;
            Colour b_lobe;
            Vec3 world_point;
            int branches;
            int lines;
            int ok;
            int base_pos;
            union {
                struct {
                    int mkey[kMergeSlots];
                    float mx[kMergeSlots];
                    float my[kMergeSlots];
                    float mz[kMergeSlots];
                } merge;
                struct {
                    float shift_x, shift_y;
                    int wide_restore;
                    int wide_fail;
                    float split_dir[law::max_lobes][3];
                    float split_w[law::max_lobes][3];
                    int split_draw_idx[law::max_lobes];
                    int split_count;
                    float wide_dir[3];
                    float wide_w[3];
                    int wide_draw_idx;
                    int wide_valid;
                } child;
            };
        };

        __device__ __forceinline__ void clear_merge_table(SurfaceLawShared& sh, int lane16) {
            sh.merge.mkey[lane16] = -1;
            sh.merge.mx[lane16] = 0.0f;
            sh.merge.my[lane16] = 0.0f;
            sh.merge.mz[lane16] = 0.0f;
            sh.merge.mkey[lane16 + 16] = -1;
            sh.merge.mx[lane16 + 16] = 0.0f;
            sh.merge.my[lane16 + 16] = 0.0f;
            sh.merge.mz[lane16 + 16] = 0.0f;
        }

        // Flush all occupied slots of the 32-slot half-warp merge table with ONE reserve() call.
        __device__ __forceinline__ bool flush_merge_table(const Sweep& s, int origin, SurfaceLawShared& sh,
                                                          unsigned mask16, int lane16) {
            __syncwarp(mask16);
            const int k0 = sh.merge.mkey[lane16];
            const int k1 = sh.merge.mkey[lane16 + 16];
            const int my_cnt = (k0 >= 0 ? 1 : 0) + (k1 >= 0 ? 1 : 0);
            int total_u = 0;
            const int my_off = exscan16_int(mask16, lane16, my_cnt, total_u);
            if (total_u > 0) {
                if (lane16 == 0)
                    sh.base_pos = reserve(s, origin, total_u);
                __syncwarp(mask16);
                const int base_pos = sh.base_pos;
                if (base_pos < 0)
                    return false;
                int pos = base_pos + my_off;
                if (k0 >= 0) {
                    put_triple(s, pos++, origin, Row, k0,
                               Colour{sh.merge.mx[lane16], sh.merge.my[lane16], sh.merge.mz[lane16]});
                }
                if (k1 >= 0) {
                    put_triple(s, pos, origin, Row, k1,
                               Colour{sh.merge.mx[lane16 + 16], sh.merge.my[lane16 + 16], sh.merge.mz[lane16 + 16]});
                }
            }
            __syncwarp(mask16);
            clear_merge_table(sh, lane16);
            __syncwarp(mask16);
            return true;
        }

        // Insert one (recv, sw) pair into the 32-slot half-warp shared merge table; returns false if full.
        __device__ __forceinline__ bool try_insert_merge(SurfaceLawShared& sh, int recv, Colour sw) {
            unsigned slot = (unsigned(recv) * 2654435761u) & (kMergeSlots - 1);
            for (int probe = 0; probe < kMergeSlots; ++probe) {
                const int old = atomicCAS(&sh.merge.mkey[slot], -1, recv);
                if (old == -1 || old == recv) {
                    atomicAdd(&sh.merge.mx[slot], sw.x);
                    atomicAdd(&sh.merge.my[slot], sw.y);
                    atomicAdd(&sh.merge.mz[slot], sw.z);
                    return true;
                }
                slot = (slot + 1u) & (kMergeSlots - 1);
            }
            return false;
        }

        __device__ __forceinline__ Packet make_child_packet(const Packet& p, const kept_gpu::Cell& c, Vec3 world_point,
                                                            Vec3 local_d, std::uint64_t key, std::uint64_t handle_word0,
                                                            int a_lines, int draw_i, Vec3 dir, Colour w, Real share,
                                                            Colour taken) {
            Packet child = p;
            child.leave = true;
            child.point = world_point;
            if (draw_i == a_lines) {
                if (share > 0.0f) {
                    w = taken;
                    ++child.shared;
                } else {
                    child.mixed = true;
                }
            }
            child.w = w;
            child.events++;
            child.handle = handle_word0;
            child.key = mix64(key ^ (0x2545f4914f6cdd1dULL * (draw_i + 1)));
            if (draw_i == a_lines || !(dir.x == local_d.x && dir.y == local_d.y && dir.z == local_d.z)) {
                child.d = world(c, dir);
                child.turned = true;
            }
            return child;
        }

        // Evaluate and emit wide-lobe Row triples for one lobe across a 16-lane half-warp.
        // Merge=true (main Step A): merges equal receivers across all wide lobes in shared memory before reserve().
        // Merge=false (cold <0.1% restore): emits directly without touching sh.child union.
        template <bool Merge>
        __device__ __forceinline__ bool
        emit_wide_lobe_halfwarp(const Sweep& s, int origin, const answer_kernel::View& av, const Meta& cell_meta,
                                const AnswerTables::Piece& pc, int piece, int side, int patch_idx, Vec3 hit_point,
                                Colour carried, Real scale, const law::Draw& dk, SurfaceLawShared& sh, unsigned mask16,
                                int lane16, Colour& local_sum, Colour& local_taken, Real share, int& total_items) {
            int my_cnt = 0;
            int my_idx[4] = {-1, -1, -1, -1};
            Colour my_w[4] = {{}, {}, {}, {}};
            int bad_recv = 0;
            if (law::positive(dk.weight)) {
                const Vec3 d = dk.direction;
                const int dside = dot(d, pc.frame.m) >= 0.0f ? 1 : -1;
                const int q_idx =
                    dside == side ? patch_idx : answer_kernel::find_patch(av, piece, dside, hit_point, -1);
                if (q_idx >= 0) {
                    const auto& qpatch = av.patches[q_idx];
                    const int first = qpatch.leaving_first;
                    const Colour weight = dk.weight * carried;
                    if (qpatch.uniform || !av.laws.tent) {
                        const int st = answer_kernel::law_state(av, qpatch, first, d);
                        if (st >= 0) {
                            const int recv = cell_meta.base + st;
                            if (unsigned(recv) >= (1u << 30)) {
                                bad_recv = 1;
                            } else {
                                my_idx[0] = recv;
                                my_w[0] = weight;
                                my_cnt = 1;
                            }
                        }
                    } else if (dot(d, qpatch.m) > 0.0f) {
                        const Vec2 sq = answer_kernel::law_square(av, qpatch, d);
                        const answer_kernel::Tent u(sq.x, av.K), t(sq.y, av.K);
#pragma unroll
                        for (int bb = 0; bb < 2; ++bb) {
#pragma unroll
                            for (int aa = 0; aa < 2; ++aa) {
                                const Real tw = u.w[aa] * t.w[bb];
                                if (tw > 0.0f) {
                                    const int recv = cell_meta.base + first + u.i[aa] + av.K * t.i[bb];
                                    if (unsigned(recv) >= (1u << 30)) {
                                        bad_recv = 1;
                                    } else {
                                        const int slot = aa + 2 * bb;
                                        my_idx[slot] = recv;
                                        my_w[slot] = tw * weight;
                                        ++my_cnt;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (sum16_int(mask16, bad_recv) > 0) {
                if (lane16 == 0)
                    fail(s, origin, Space);
                return false;
            }
            if constexpr (Merge) {
                const int lobe_items = sum16_int(mask16, my_cnt);
                if (lobe_items > 0) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const bool has_item = (my_idx[m] >= 0);
                        const Colour sw = has_item ? (scale * my_w[m]) : Colour{};
                        if (has_item) {
                            local_sum = local_sum + sw;
                            if (share > 0.0f)
                                local_taken = local_taken + (share * my_w[m]);
                        }
                        bool pending = has_item;
                        while (true) {
                            if (pending && try_insert_merge(sh, my_idx[m], sw)) {
                                pending = false;
                            }
                            if (sum16_int(mask16, pending ? 1 : 0) == 0)
                                break;
                            if (!flush_merge_table(s, origin, sh, mask16, lane16))
                                return false;
                        }
                    }
                }
                total_items += lobe_items;
            } else {
                int lobe_items = 0;
                const int my_off = exscan16_int(mask16, lane16, my_cnt, lobe_items);
                if (lobe_items > 0) {
                    if (lane16 == 0)
                        sh.base_pos = reserve(s, origin, lobe_items);
                    __syncwarp(mask16);
                    const int base_pos = sh.base_pos;
                    if (base_pos < 0)
                        return false;
                    int written = 0;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (my_idx[m] >= 0) {
                            const Colour sw = scale * my_w[m];
                            put_triple(s, base_pos + my_off + written++, origin, Row, my_idx[m], sw);
                            local_sum = local_sum + sw;
                            if (share > 0.0f)
                                local_taken = local_taken + (share * my_w[m]);
                        }
                    }
                }
                total_items += lobe_items;
            }
            return true;
        }
        // Lightweight register-passed sinks for cold __noinline__ helpers so NVCC never
        // copies the 250-byte Sweep struct or Packet onto the caller's .local stack frame.
        struct TripleSink {
            Round* round;
            OriginState* origins;
            Entry* triples;
            Chunk* chunks;
            int* head;
            int triple_cap;
            int chunk_cap;
        };

        __device__ __forceinline__ int sink_reserve(const TripleSink& ts, int origin, int count) {
            const int first = warp_reserve(&ts.round->triples, count);
            if (!count)
                return first;
            const int block = warp_reserve(&ts.round->chunks, 1);
            if (first + count > ts.triple_cap || block >= ts.chunk_cap) {
                atomicExch(&ts.round->overflow, 1);
                atomicCAS(&ts.origins[origin].reason, 0, Space);
                return -1;
            }
            ts.chunks[block] = {first, count, atomicExch(&ts.head[origin], block)};
            return first;
        }

        // Cold (<0.1%) helper for rare restore on SurfaceLaw when eff_share > 0 and wide draw is zero.
        // Outlined with TripleSink (no const Sweep& ref) to keep hot-path registers and .local frame minimal.
        __device__ __noinline__ bool surface_law_restore(TripleSink ts, int origin, const Meta* cells, int cell_idx,
                                                         int piece, int side, int patch_idx, Vec3 hit_point,
                                                         Colour carried, Real eff_share, int lines, int branches,
                                                         std::uint32_t narrow_mask, SurfaceLawShared* shp,
                                                         unsigned mask16, int lane16) {
            auto& sh = *shp;
            const auto& cell_meta = cells[cell_idx];
            const auto& av = cell_meta.answer;
            const auto& pc = av.pieces[piece];
            for (int lobe = 0; lobe <= lines; ++lobe) {
                if ((branches | int(narrow_mask)) & (1 << lobe))
                    continue;
                Colour raw{};
                law::Draw dk =
                    law::surface_line(av.laws, sh.event, sh.prep, lobe, lines, av.laws.numbers[lane16], &raw);
                const Colour total{sum16(mask16, raw.x), sum16(mask16, raw.y), sum16(mask16, raw.z)};
                if (lane16 == 0) {
                    const RoughBudgets b_loc{sh.budget_ref, sh.budget_dif};
                    sh.b_lobe = law::surface_lobe(av.laws, sh.event, b_loc, lobe, lines);
                }
                __syncwarp(mask16);
                const Colour b_lobe = sh.b_lobe;
                const Colour sc{b_lobe.x > 0.0f && total.x > 0.0f ? b_lobe.x / total.x : Real(0),
                                b_lobe.y > 0.0f && total.y > 0.0f ? b_lobe.y / total.y : Real(0),
                                b_lobe.z > 0.0f && total.z > 0.0f ? b_lobe.z / total.z : Real(0)};
                dk.weight = dk.weight * sc;

                int my_cnt = 0;
                int my_idx[4] = {-1, -1, -1, -1};
                Colour my_w[4] = {{}, {}, {}, {}};
                int bad_recv = 0;
                if (law::positive(dk.weight)) {
                    const Vec3 d = dk.direction;
                    const int dside = dot(d, pc.frame.m) >= 0.0f ? 1 : -1;
                    const int q_idx =
                        dside == side ? patch_idx : answer_kernel::find_patch(av, piece, dside, hit_point, -1);
                    if (q_idx >= 0) {
                        const auto& qpatch = av.patches[q_idx];
                        const int first = qpatch.leaving_first;
                        const Colour weight = dk.weight * carried;
                        if (qpatch.uniform || !av.laws.tent) {
                            const int st = answer_kernel::law_state(av, qpatch, first, d);
                            if (st >= 0) {
                                const int recv = cell_meta.base + st;
                                if (unsigned(recv) >= (1u << 30))
                                    bad_recv = 1;
                                else {
                                    my_idx[0] = recv;
                                    my_w[0] = weight;
                                    my_cnt = 1;
                                }
                            }
                        } else if (dot(d, qpatch.m) > 0.0f) {
                            const Vec2 sq = answer_kernel::law_square(av, qpatch, d);
                            const answer_kernel::Tent u(sq.x, av.K), t(sq.y, av.K);
#pragma unroll
                            for (int bb = 0; bb < 2; ++bb) {
#pragma unroll
                                for (int aa = 0; aa < 2; ++aa) {
                                    const Real tw = u.w[aa] * t.w[bb];
                                    if (tw > 0.0f) {
                                        const int recv = cell_meta.base + first + u.i[aa] + av.K * t.i[bb];
                                        if (unsigned(recv) >= (1u << 30))
                                            bad_recv = 1;
                                        else {
                                            const int slot = aa + 2 * bb;
                                            my_idx[slot] = recv;
                                            my_w[slot] = tw * weight;
                                            ++my_cnt;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (sum16_int(mask16, bad_recv) > 0) {
                    if (lane16 == 0)
                        atomicCAS(&ts.origins[origin].reason, 0, Space);
                    return false;
                }
                int lobe_items = 0;
                const int my_off = exscan16_int(mask16, lane16, my_cnt, lobe_items);
                if (lobe_items > 0) {
                    if (lane16 == 0)
                        sh.base_pos = sink_reserve(ts, origin, lobe_items);
                    __syncwarp(mask16);
                    const int base_pos = sh.base_pos;
                    if (base_pos < 0)
                        return false;
                    int written = 0;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (my_idx[m] >= 0) {
                            const Colour sw = eff_share * my_w[m];
                            ts.triples[base_pos + my_off + written++] = {unsigned(my_idx[m]) | unsigned(Row) << 30, sw};
                        }
                    }
                }
            }
            return true;
        }

        // Cold helper for narrow-lobe (16-lane lattice draw) child emission in SurfaceLaw.
        // Outlined without const Sweep& or const Packet& so the hot wide-lobe path in
        // kind<SurfaceLaw, false/true> stays register-clean with minimal spills.
        struct NarrowChildCtx {
            Round* round;
            OriginState* origins;
            const Meta* cells;
            const kept_gpu::Cell* geo_cells;
            Beams live;
            Beams next;
            int capacity;
            std::uint64_t stream;
        };

        __device__ __forceinline__ void ctx_push_child(const NarrowChildCtx& ctx, const Packet& p, int origin) {
            const int slot = warp_reserve(&ctx.round->next, 1);
            if (slot >= ctx.capacity) {
                atomicExch(&ctx.round->overflow, 1);
                atomicCAS(&ctx.origins[origin].reason, 0, Space);
                return;
            }
            ctx.next.put(slot, p, origin);
        }

        __device__ __noinline__ Colour surface_law_narrow_children(NarrowChildCtx ctx, int slot_i, int origin,
                                                                   int lines, int split_branches,
                                                                   std::uint32_t narrow_mask, int a_lines,
                                                                   std::uint64_t key, Vec3 local_d, Real eff_share,
                                                                   Colour taken, SurfaceLawShared* shp, unsigned mask16,
                                                                   int lane16) {
            auto& sh = *shp;
            const Packet p = ctx.live.get(slot_i);
            const auto& cell_meta = ctx.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = ctx.geo_cells[p.cell];

            Real total_peak = 0.0f;
            int total_children = 0;
            Real best_peak = -1.0f;
            int best_ord = -1;
            bool any_retry = false;

            for (int sidx = 0; sidx < sh.child.split_count; ++sidx) {
                const Real pk =
                    peak(p.w * Colour{sh.child.split_w[sidx][0], sh.child.split_w[sidx][1], sh.child.split_w[sidx][2]});
                total_peak += pk;
                if (pk > best_peak) {
                    best_peak = pk;
                    best_ord = total_children;
                }
                ++total_children;
            }

            law::Draw cached_narrow{};
            int narrow_lobe_seen = 0;
            int draw_base = split_branches;
            for (int lobe = 0; lobe <= lines; ++lobe) {
                if (!(narrow_mask & (1u << lobe)))
                    continue;
                const Vec2 u{(lane16 % law::lattice + sh.child.shift_x) / law::lattice,
                             (lane16 / law::lattice + sh.child.shift_y) / law::lattice};
                bool lretry = false;
                Colour raw{};
                law::Draw dk = law::surface_line(av.laws, sh.event, sh.prep, lobe, lines,
                                                 number(sh.event, lobe, lines, u, lretry), &raw);
                if (sum16_int(mask16, lretry ? 1 : 0) > 0) {
                    any_retry = true;
                    break;
                }
                const Colour total{sum16(mask16, raw.x), sum16(mask16, raw.y), sum16(mask16, raw.z)};
                if (lane16 == 0) {
                    const RoughBudgets b_loc{sh.budget_ref, sh.budget_dif};
                    sh.b_lobe = law::surface_lobe(av.laws, sh.event, b_loc, lobe, lines);
                }
                __syncwarp(mask16);
                const Colour b_lobe = sh.b_lobe;
                const Colour sc{b_lobe.x > 0.0f && total.x > 0.0f ? b_lobe.x / total.x : Real(0),
                                b_lobe.y > 0.0f && total.y > 0.0f ? b_lobe.y / total.y : Real(0),
                                b_lobe.z > 0.0f && total.z > 0.0f ? b_lobe.z / total.z : Real(0)};
                dk.weight = dk.weight * sc;
                if (narrow_lobe_seen == 0)
                    cached_narrow = dk;
                ++narrow_lobe_seen;

                const Real my_pk = peak(p.w * dk.weight);
                const int my_pos = my_pk > 0.0f ? 1 : 0;
                int lobe_pos = 0;
                const int my_ord_off = exscan16_int(mask16, lane16, my_pos, lobe_pos);
                const Real lobe_pk = sum16(mask16, my_pos ? my_pk : Real(0));
                Real lbest_v = -1.0f;
                int lbest_i = -1;
                argmax16(mask16, my_pos ? my_pk : Real(-1), my_pos ? (total_children + my_ord_off) : -1, lbest_v,
                         lbest_i);
                if (lbest_v > best_peak) {
                    best_peak = lbest_v;
                    best_ord = lbest_i;
                }
                total_peak += lobe_pk;
                total_children += lobe_pos;
                draw_base += law::draws;
            }
            if (any_retry) {
                if (lane16 == 0)
                    atomicCAS(&ctx.origins[origin].reason, 0, Lattice);
                return Colour{};
            }

            int wide_ord = -1;
            if (sh.child.wide_valid) {
                const Colour ww = (eff_share > 0.0f)
                                      ? taken
                                      : (p.w * Colour{sh.child.wide_w[0], sh.child.wide_w[1], sh.child.wide_w[2]});
                const Real pk = peak(ww);
                wide_ord = total_children;
                total_peak += pk;
                if (pk > best_peak) {
                    best_peak = pk;
                    best_ord = wide_ord;
                }
                ++total_children;
            }

            const bool do_roulette = p.one && (total_children > 1);
            const Real u_target = do_roulette ? (total_peak * keyed_uniform(ctx.stream, 0, key, 98)) : Real(0);

            Real running_pk = 0.0f;
            int cur_ord = 0;
            Colour local_carried{};

            for (int sidx = 0; sidx < sh.child.split_count; ++sidx) {
                const Vec3 d_dir{sh.child.split_dir[sidx][0], sh.child.split_dir[sidx][1], sh.child.split_dir[sidx][2]};
                const Colour cw =
                    p.w * Colour{sh.child.split_w[sidx][0], sh.child.split_w[sidx][1], sh.child.split_w[sidx][2]};
                const Real pk = peak(cw);
                const bool is_last = (cur_ord + 1 == total_children);
                const bool pick = !do_roulette || (u_target >= running_pk && (is_last || u_target < running_pk + pk));
                if (lane16 == 0 && pick) {
                    Packet ch = make_child_packet(p, c, sh.world_point, local_d, key, sh.w[0], a_lines,
                                                  sh.child.split_draw_idx[sidx], d_dir, cw, eff_share, taken);
                    if (do_roulette) {
                        const Real opk = peak(ch.w);
                        ch.w = opk > 0.0f ? (total_peak / opk) * ch.w : Colour{};
                    } else if (total_children > 1) {
                        ch.one = (cur_ord != best_ord);
                    }
                    local_carried = local_carried + ch.w;
                    ctx_push_child(ctx, ch, origin);
                }
                running_pk += pk;
                ++cur_ord;
            }

            draw_base = split_branches;
            int lobe_k = 0;
            for (int lobe = 0; lobe <= lines; ++lobe) {
                if (!(narrow_mask & (1u << lobe)))
                    continue;
                law::Draw dk;
                if (lobe_k == 0) {
                    dk = cached_narrow;
                } else {
                    const Vec2 u{(lane16 % law::lattice + sh.child.shift_x) / law::lattice,
                                 (lane16 / law::lattice + sh.child.shift_y) / law::lattice};
                    bool lretry = false;
                    Colour raw{};
                    dk = law::surface_line(av.laws, sh.event, sh.prep, lobe, lines,
                                           number(sh.event, lobe, lines, u, lretry), &raw);
                    const Colour total{sum16(mask16, raw.x), sum16(mask16, raw.y), sum16(mask16, raw.z)};
                    if (lane16 == 0) {
                        const RoughBudgets b_loc{sh.budget_ref, sh.budget_dif};
                        sh.b_lobe = law::surface_lobe(av.laws, sh.event, b_loc, lobe, lines);
                    }
                    __syncwarp(mask16);
                    const Colour b_lobe = sh.b_lobe;
                    const Colour sc{b_lobe.x > 0.0f && total.x > 0.0f ? b_lobe.x / total.x : Real(0),
                                    b_lobe.y > 0.0f && total.y > 0.0f ? b_lobe.y / total.y : Real(0),
                                    b_lobe.z > 0.0f && total.z > 0.0f ? b_lobe.z / total.z : Real(0)};
                    dk.weight = dk.weight * sc;
                }
                ++lobe_k;

                const Colour cw = p.w * dk.weight;
                const Real my_pk = peak(cw);
                const int my_pos = my_pk > 0.0f ? 1 : 0;
                int lobe_pos = 0;
                const int my_ord_off = exscan16_int(mask16, lane16, my_pos, lobe_pos);
                Real lobe_pk = 0.0f;
                const Real my_pk_off = exscan16_float(mask16, lane16, my_pos ? my_pk : Real(0), lobe_pk);
                if (my_pos) {
                    const int my_ord = cur_ord + my_ord_off;
                    const Real my_lo = running_pk + my_pk_off;
                    const bool is_last = (my_ord + 1 == total_children);
                    const bool pick = !do_roulette || (u_target >= my_lo && (is_last || u_target < my_lo + my_pk));
                    if (pick) {
                        Packet ch = make_child_packet(p, c, sh.world_point, local_d, key, sh.w[0], a_lines,
                                                      draw_base + lane16, dk.direction, cw, eff_share, taken);
                        if (do_roulette) {
                            const Real opk = peak(ch.w);
                            ch.w = opk > 0.0f ? (total_peak / opk) * ch.w : Colour{};
                        } else if (total_children > 1) {
                            ch.one = (my_ord != best_ord);
                        }
                        local_carried = local_carried + ch.w;
                        ctx_push_child(ctx, ch, origin);
                    }
                }
                running_pk += lobe_pk;
                cur_ord += lobe_pos;
                draw_base += law::draws;
            }

            if (sh.child.wide_valid) {
                const Colour cw = p.w * Colour{sh.child.wide_w[0], sh.child.wide_w[1], sh.child.wide_w[2]};
                const Vec3 w_dir{sh.child.wide_dir[0], sh.child.wide_dir[1], sh.child.wide_dir[2]};
                const bool pick = !do_roulette || (u_target >= running_pk);
                if (lane16 == 0 && pick) {
                    Packet ch = make_child_packet(p, c, sh.world_point, local_d, key, sh.w[0], a_lines,
                                                  sh.child.wide_draw_idx, w_dir, cw, eff_share, taken);
                    if (do_roulette) {
                        const Real opk = peak(ch.w);
                        ch.w = opk > 0.0f ? (total_peak / opk) * ch.w : Colour{};
                    } else if (total_children > 1) {
                        ch.one = (wide_ord != best_ord);
                    }
                    local_carried = local_carried + ch.w;
                    ctx_push_child(ctx, ch, origin);
                }
            }

            __syncwarp(mask16);
            return Colour{sum16(mask16, local_carried.x), sum16(mask16, local_carried.y),
                          sum16(mask16, local_carried.z)};
        }

        // Pick the k-th set bit of a lobe bitmask without a stack-allocated array.
        __device__ __forceinline__ int kth_set_bit(unsigned mask, int k) {
            int rem = k;
            for (int bit = 0; bit < law::max_lobes; ++bit) {
                if (mask & (1u << bit)) {
                    if (rem == 0)
                        return bit;
                    --rem;
                }
            }
            return 0;
        }

        // Cold helper for SurfaceUniform shared draw (eff_share > 0, ~5% final, 0% pilot).
        // Kept inline so NVCC does not copy Sweep/Packet/Meeting onto every thread's .local stack.
        __device__ inline bool surface_uniform_shared_draw(const Sweep& s, int origin, const Packet& p,
                                                           const Meeting& m, const Meta& cell_meta,
                                                           const answer_kernel::View& av, const kept_gpu::Cell& c,
                                                           const AnswerTables::Piece& pc, bool back, Vec3 local_d,
                                                           std::uint64_t key, Colour rho, Colour row_w, Colour inc_w,
                                                           int g, Real eff_share, Colour taken, Colour& sum,
                                                           Colour& carried_out) {
            std::uint64_t w_loc[4];
            answer_kernel::pack_surface(pc, m.piece, back, m.point, local_d, false, m.distance, w_loc);
            law::Event ev{};
            const int handle = pc.lines;
            if (handle == 0 && !back) {
                ev = law::lambert_event(pc.frame, pc.frame.m, {}, 1.0f, rho);
            } else if (handle < 0 || !answer_kernel::law_event(av, m.piece, w_loc, ev)) {
                fail(s, origin, NoLaw);
                return false;
            }
            const auto program = law::prepare(av.laws, ev, handle);
            const auto& prep = program.prep;
            const int branches = program.branches;
            unsigned wide_mask = 0;
            int wn = 0;
            for (int l = 0; l <= handle; ++l) {
                if (!(branches & (1 << l))) {
                    wide_mask |= (1u << l);
                    ++wn;
                }
            }
            if (wn > 1 && (wide_mask & (1u << handle))) {
                if (!(peak(law::surface_lobe(av.laws, ev, program.budget, handle, handle)) > 0.0f)) {
                    wide_mask &= ~(1u << handle);
                    --wn;
                }
            }
            bool restore = (wn == 0);
            law::Draw item{};
            if (wn > 0) {
                const Real x = keyed_uniform(s.v.cfg.stream, 0, key, 100) * wn;
                const int k = int(x) < wn ? int(x) : wn - 1;
                const int wk = kth_set_bit(wide_mask, k);
                const Vec2 u{x - k, keyed_uniform(s.v.cfg.stream, 0, key, 101)};
                bool retry = false;
                Colour raw{};
                item = law::surface_line(av.laws, ev, prep, wk, handle, number(ev, wk, handle, u, retry), &raw);
                if (retry) {
                    fail(s, origin, WideTrig);
                    return false;
                }
                restore = !(peak(p.w * item.weight) > 0.0f);
                if (restore && wn > 1 && item.density > 0.0f) {
                    fail(s, origin, Shared);
                    return false;
                }
            }
            if (restore) {
                const Colour rw_row = eff_share * row_w;
                const Colour rw_inc = eff_share * inc_w;
                if (!emit(s, origin, Row, g, rw_row) || !emit(s, origin, Incident, g, rw_inc) ||
                    (s.v.cfg.flight && !p.turned && !emit(s, origin, Straight, g, rw_inc))) {
                    return false;
                }
                sum = sum + taken;
            } else {
                using namespace answer_kernel::plain_law;
                const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                                   ? Vec2{fixed(w_loc[1] >> 32, 3), fixed(w_loc[1] & 0xffffffffu, 3)}
                                   : Vec2{unpack(w_loc[1]), unpack(w_loc[2])};
                const Vec3 world_point =
                    c.origin + world(c, pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]));
                Packet ch = make_child_packet(p, c, world_point, local_d, key, w_loc[0], 0, 0, item.direction,
                                              p.w * item.weight, eff_share, taken);
                carried_out = ch.w;
                push_child(s, ch, origin);
                if (!alive(s, origin))
                    return false;
            }
            return true;
        }

        // Cold helpers for Pass (glass interior volume and mixed-beam stop, <1% of passes).
        // Kept inline so NVCC does not spill Sweep/Packet onto every thread's .local stack.
        __device__ inline bool pass_glass_volume(const Sweep& s, int origin, const Meta& cell_meta, Real distance,
                                                 Packet& p) {
            Colour volume{};
            if (!glass_volume(cell_meta.glass, distance, volume)) {
                fail(s, origin, Volume);
                return false;
            }
            const Colour through = p.w * volume;
            add(&s.origins[origin].absorbed, p.w - through);
            p.w = through;
            return true;
        }

        __device__ inline void pass_mixed_stop(const Sweep& s, int origin, const Meta& cell_meta, const Packet& p,
                                               Vec3 local_d) {
            bool out = false;
            const int j = fast_locate(cell_meta.answer, p.face, p.st, local_d, &out);
            if (!out || j < 0) {
                fail(s, origin, Channel);
                return;
            }
            const Stop st_rec{{p.point, p.d, p.w, p.st, p.key, p.cut, p.face, s.v.map[cell_meta.out + j], p.turned},
                              local_d,
                              p.cell,
                              j,
                              p.in_face,
                              p.steps,
                              p.events,
                              p.one};
            stop(s, origin, st_rec);
        }
    }  // namespace kind_detail


    // =========================================================================
    // 1. Kind::SurfaceLaw (fat: 16-lane half-warp per hit; thin: 32-lane full warp)
    // =========================================================================
    // The fat rounds' SurfaceLaw is the flat map of sweep_law.cuh.

    // =========================================================================
    // 2. Kind::SurfaceUniform — batched single reserve(2 or 3) (fat: 1 thread/beam; thin: 32 lanes/beam)
    // =========================================================================
    template <>
    __global__ void __launch_bounds__(KindLaunch<SurfaceUniform>::block,
                                      KindLaunch<SurfaceUniform>::min_blocks) kind<SurfaceUniform, false>(Sweep s) {
        if (s.round->n < s.warp_below)
            return;
        const auto range = s.round->range[SurfaceUniform];
        const int n = range.end - range.begin;
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int stride = gridDim.x * blockDim.x;

        for (int idx = tid; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!alive(s, origin))
                continue;

            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const auto& pc = av.pieces[m.piece];
            const bool back = m.side < 0;
            const Vec3 local_d = kept_gpu::local(c, p.d);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));

            if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                fail(s, origin, HostPiece);
                continue;
            }
            if (cell_meta.base < 0) {
                fail(s, origin, Unsupported);
                continue;
            }

            const auto& patch = av.patches[m.patch];
            const Colour rho = answer_kernel::surface_colour(av, m.piece, m.point);
            const Colour row_w = rho * p.w;
            const Colour inc_w = p.w;
            const int g = cell_meta.base + patch.leaving_first;
            if (unsigned(g) >= (1u << 30)) {
                fail(s, origin, Space);
                continue;
            }

            const bool can_record = (cell_meta.draws && !p.mixed && p.shared < s.v.cfg.depth);
            const Real raw_share = (can_record && s.v.shares && m.record_piece >= 0)
                                       ? s.v.shares[cell_meta.pieces + m.record_piece]
                                       : Real(0);
            const Real eff_share = raw_share > 0.0f ? raw_share : Real(0);
            const Real emit_scale = eff_share > 0.0f ? (1.0f - eff_share) : Real(1);

            const Colour sw_row = emit_scale * row_w;
            const Colour sw_inc = emit_scale * inc_w;
            const bool want_straight = s.v.cfg.flight && !p.turned;
            const int base_pos = reserve(s, origin, want_straight ? 3 : 2);
            if (base_pos < 0)
                continue;
            put_triple(s, base_pos, origin, Row, g, sw_row);
            put_triple(s, base_pos + 1, origin, Incident, g, sw_inc);
            if (want_straight)
                put_triple(s, base_pos + 2, origin, Straight, g, sw_inc);

            Colour sum = sw_row;
            const Colour taken = eff_share > 0.0f ? (eff_share * row_w) : Colour{};

            if (can_record && !s.v.shares && m.record_piece >= 0) {
                if (!event(s, origin, Event{p.cell, m.record_piece, m.record_st, p.w})) {
                    continue;
                }
            }

            // Shared child draw (only when eff_share > 0, ~5% final, 0% pilot) — cold __noinline__ helper.
            Colour carried_out{};
            if (cell_meta.draws && eff_share > 0.0f) {
                if (!kind_detail::surface_uniform_shared_draw(s, origin, p, m, cell_meta, av, c, pc, back, local_d, key,
                                                              rho, row_w, inc_w, g, eff_share, taken, sum,
                                                              carried_out)) {
                    continue;
                }
            }

            add(&s.origins[origin].absorbed, p.w - sum - carried_out);
        }
    }

    // Thin-round 32-lane full-warp SurfaceLaw:
    // - Lanes 0..lines-1 run split_law in parallel (__ballot_sync).
    // - For the dominant 2-lobe ROUGH/coated case (lines == 1 && !(branches & 1)):
    //   half-warp 0 (lanes 0..15) evaluates lobe 0 AND half-warp 1 (lanes 16..31) evaluates lobe 1
    //   SIMULTANEOUSLY, merging into one shared 32-slot table and flushing ONCE via reserve().
    // - For lines != 1, falls back to half-warp 0 cleanly with zero code duplication.
    template <>
    __global__ void __launch_bounds__(KindLaunch<SurfaceLaw>::block,
                                      KindLaunch<SurfaceLaw>::min_blocks) kind<SurfaceLaw, true>(Sweep s) {
        if (s.round->n >= s.warp_below)
            return;
        constexpr int kWarps = KindLaunch<SurfaceLaw>::block / 32;
        __shared__ kind_detail::SurfaceLawShared warp_sh[kWarps];

        const auto range = s.round->range[SurfaceLaw];
        const int n = range.end - range.begin;
        const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int stride = (gridDim.x * blockDim.x) >> 5;
        const int lane = threadIdx.x & 31;
        const int lane16 = lane & 15;
        const int hw = lane >> 4;  // 0 for lanes 0..15, 1 for lanes 16..31
        const unsigned mask16 = hw ? 0xffff0000u : 0x0000ffffu;
        auto& sh = warp_sh[threadIdx.x >> 5];

        for (int idx = warp_id; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!kind_detail::alive32(s, origin, lane))
                continue;

            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const auto& pc = av.pieces[m.piece];
            const bool back = m.side < 0;
            const int side = back ? -1 : 1;
            // A masked cell draws one Lambert lobe (handle 0) and its first field draw is number 1.
            const bool masked = cell_meta.mask.factor > 0;
            const int lines = masked ? 0 : pc.lines;
            const Vec3 local_d = kept_gpu::local(c, p.d);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));

            // Lane 0 prepares event, rough_prepare, rough_budgets, world_point.
            if (lane == 0) {
                int ok = 0;
                if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                    fail(s, origin, HostPiece);
                } else if (cell_meta.base < 0) {
                    fail(s, origin, Unsupported);
                } else if (lines < 0 || lines >= law::max_lobes || !av.laws.numbers) {
                    fail(s, origin, HostLaw);
                } else {
                    // A masked cell's event is its mask law at the quantised point, with the piece as handle.
                    std::uint64_t w_loc[4] = {std::uint64_t(m.piece), 0, 0, 0};
                    law::Event ev{};
                    if (masked)
                        ev = mask_law(av, m.piece, back, mask_point(pc, m.point), local_d);
                    else
                        answer_kernel::pack_surface(pc, m.piece, back, m.point, local_d, false, m.distance, w_loc);
                    if (!masked && !answer_kernel::law_event(av, m.piece, w_loc, ev)) {
                        fail(s, origin, HostLaw);
                    } else {
                        for (int k = 0; k < 4; ++k)
                            sh.w[k] = w_loc[k];
                        sh.event = ev;
                        const auto program = law::prepare(av.laws, ev, lines);
                        sh.prep = program.prep;
                        const RoughBudgets b_tmp = program.budget;
                        sh.budget_ref = b_tmp.reflected;
                        sh.budget_dif = b_tmp.diffuse;
                        using namespace answer_kernel::plain_law;
                        const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                                           ? Vec2{fixed(w_loc[1] >> 32, 3), fixed(w_loc[1] & 0xffffffffu, 3)}
                                           : Vec2{unpack(w_loc[1]), unpack(w_loc[2])};
                        sh.world_point = c.origin + world(c, masked ? mask_point(pc, m.point)
                                                                    : pc.p[0] + b.x * (pc.p[1] - pc.p[0]) +
                                                                          b.y * (pc.p[2] - pc.p[0]));
                        sh.lines = lines;
                        ok = 1;
                    }
                }
                sh.ok = ok;
            }
            __syncwarp(0xffffffffu);
            if (!sh.ok)
                continue;

            // Parallel split_law across lanes 0..lines-1!
            bool is_split = false;
            if (lane < lines) {
                Colour raw{};
                const Vec3 a =
                    law::surface_line(av.laws, sh.event, sh.prep, lane, lines, av.laws.numbers[law::split_a], &raw)
                        .direction;
                const Vec3 b =
                    law::surface_line(av.laws, sh.event, sh.prep, lane, lines, av.laws.numbers[law::split_b], &raw)
                        .direction;
                is_split = (a.x == b.x && a.y == b.y && a.z == b.z);
            }
            const int branches = int(__ballot_sync(0xffffffffu, is_split));
            if (lane == 0)
                sh.branches = branches;

            const int patch_idx = m.patch;
            const auto& patch = av.patches[patch_idx];
            const Colour carried = p.w;
            const Real square = PI / static_cast<Real>(av.K * av.K);
            const int split_branches = __popc(branches);
            const bool along = dot(patch.m, patch.m) > 0.0f;
            const bool can_record = (cell_meta.draws && !p.mixed && p.shared < s.v.cfg.depth);
            const Real raw_share = (can_record && s.v.shares && m.record_piece >= 0)
                                       ? s.v.shares[cell_meta.pieces + m.record_piece]
                                       : Real(0);
            const Real eff_share = raw_share > 0.0f ? raw_share : Real(0);
            const Real emit_scale = eff_share > 0.0f ? (1.0f - eff_share) : Real(1);

            // Clear 32-slot merge table in 1 instruction across all 32 lanes!
            sh.merge.mkey[lane] = -1;
            sh.merge.mx[lane] = 0.0f;
            sh.merge.my[lane] = 0.0f;
            sh.merge.mz[lane] = 0.0f;
            __syncwarp(0xffffffffu);

            int narrow_count = 0;
            std::uint32_t narrow_mask = 0;
            int total_items = 0;
            Colour local_sum{}, local_taken{};
            bool failed = false;

            if (lines == 1 && !(branches & 1)) {
                // FAST 2-LOBE SIMULTANEOUS PATH: half-warp 0 evaluates lobe 0, half-warp 1 evaluates lobe 1!
                const int lobe = hw;
                Colour raw{};
                law::Draw dk = law::surface_line(av.laws, sh.event, sh.prep, lobe, 1, av.laws.numbers[lane16], &raw);
                const Colour total{kind_detail::sum16(mask16, raw.x), kind_detail::sum16(mask16, raw.y),
                                   kind_detail::sum16(mask16, raw.z)};
                const Real dp = dk.density > 0.0f ? dk.density : Real(0);
                const Real p_sum = kind_detail::sum16(mask16, dp);
                const Real c_sum = kind_detail::sum16(
                    mask16, dp > 0.0f ? dp * (along ? fabsf(dot(dk.direction, patch.m)) : Real(1)) : Real(0));
                const int cnt = kind_detail::sum16_int(mask16, dp > 0.0f ? 1 : 0);
                const Real projected =
                    (cnt && p_sum > 0.0f) ? (static_cast<Real>(cnt) / p_sum) * (c_sum / p_sum) : Real(0);
                const bool my_narrow = (projected > 0.0f && projected < square);
                const unsigned nballot = __ballot_sync(0xffffffffu, my_narrow && lane16 == 0);
                if (nballot & 1u) {
                    narrow_mask |= 1u;
                    ++narrow_count;
                }
                if (nballot & (1u << 16)) {
                    narrow_mask |= 2u;
                    ++narrow_count;
                }

                int my_cnt = 0;
                int my_idx[4] = {-1, -1, -1, -1};
                Colour my_w[4] = {{}, {}, {}, {}};
                int bad_recv = 0;
                if (!my_narrow) {
                    Colour b_lobe{};
                    if (lane16 == 0) {
                        const RoughBudgets b_loc{sh.budget_ref, sh.budget_dif};
                        b_lobe = law::surface_lobe(av.laws, sh.event, b_loc, lobe, 1);
                    }
                    const int src0 = hw << 4;
                    b_lobe.x = __shfl_sync(mask16, b_lobe.x, src0);
                    b_lobe.y = __shfl_sync(mask16, b_lobe.y, src0);
                    b_lobe.z = __shfl_sync(mask16, b_lobe.z, src0);
                    const Colour sc{b_lobe.x > 0.0f && total.x > 0.0f ? b_lobe.x / total.x : Real(0),
                                    b_lobe.y > 0.0f && total.y > 0.0f ? b_lobe.y / total.y : Real(0),
                                    b_lobe.z > 0.0f && total.z > 0.0f ? b_lobe.z / total.z : Real(0)};
                    dk.weight = dk.weight * sc;
                    if (law::positive(dk.weight)) {
                        const Vec3 d = dk.direction;
                        const int dside = dot(d, pc.frame.m) >= 0.0f ? 1 : -1;
                        const int q_idx =
                            dside == side ? patch_idx : answer_kernel::find_patch(av, m.piece, dside, m.point, -1);
                        if (q_idx >= 0) {
                            const auto& qpatch = av.patches[q_idx];
                            const int first = qpatch.leaving_first;
                            const Colour weight = dk.weight * carried;
                            if (qpatch.uniform || !av.laws.tent) {
                                const int st = answer_kernel::law_state(av, qpatch, first, d);
                                if (st >= 0) {
                                    const int recv = cell_meta.base + st;
                                    if (unsigned(recv) >= (1u << 30))
                                        bad_recv = 1;
                                    else {
                                        my_idx[0] = recv;
                                        my_w[0] = weight;
                                        my_cnt = 1;
                                    }
                                }
                            } else if (dot(d, qpatch.m) > 0.0f) {
                                const Vec2 sq = answer_kernel::law_square(av, qpatch, d);
                                const answer_kernel::Tent u(sq.x, av.K), t(sq.y, av.K);
#pragma unroll
                                for (int bb = 0; bb < 2; ++bb) {
#pragma unroll
                                    for (int aa = 0; aa < 2; ++aa) {
                                        const Real tw = u.w[aa] * t.w[bb];
                                        if (tw > 0.0f) {
                                            const int recv = cell_meta.base + first + u.i[aa] + av.K * t.i[bb];
                                            if (unsigned(recv) >= (1u << 30))
                                                bad_recv = 1;
                                            else {
                                                const int slot = aa + 2 * bb;
                                                my_idx[slot] = recv;
                                                my_w[slot] = tw * weight;
                                                ++my_cnt;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (__ballot_sync(0xffffffffu, bad_recv != 0)) {
                    if (lane == 0)
                        fail(s, origin, Space);
                    continue;
                }
                // Count total items across all 32 lanes.
                int tot_w = my_cnt;
                for (int off = 16; off >= 1; off >>= 1)
                    tot_w += __shfl_xor_sync(0xffffffffu, tot_w, off);
                total_items = tot_w;
                // Merge all 32 lanes into sh.merge and flush ONCE across all 32 lanes.
                if (total_items > 0) {
#pragma unroll
                    for (int mm = 0; mm < 4; ++mm) {
                        const bool has_item = (my_idx[mm] >= 0);
                        const Colour sw = has_item ? (emit_scale * my_w[mm]) : Colour{};
                        if (has_item) {
                            local_sum = local_sum + sw;
                            if (eff_share > 0.0f)
                                local_taken = local_taken + (eff_share * my_w[mm]);
                        }
                        bool pending = has_item;
                        while (true) {
                            if (pending && kind_detail::try_insert_merge(sh, my_idx[mm], sw))
                                pending = false;
                            if (!__ballot_sync(0xffffffffu, pending))
                                break;
                            // 32-lane flush
                            __syncwarp(0xffffffffu);
                            const int kk = sh.merge.mkey[lane];
                            const unsigned occ = __ballot_sync(0xffffffffu, kk >= 0);
                            const int total_u = __popc(occ);
                            if (total_u > 0) {
                                if (lane == 0)
                                    sh.base_pos = reserve(s, origin, total_u);
                                __syncwarp(0xffffffffu);
                                if (sh.base_pos < 0) {
                                    failed = true;
                                    break;
                                }
                                if (kk >= 0) {
                                    const int pos = sh.base_pos + __popc(occ & ((1u << lane) - 1));
                                    put_triple(s, pos, origin, Row, kk,
                                               Colour{sh.merge.mx[lane], sh.merge.my[lane], sh.merge.mz[lane]});
                                }
                            }
                            __syncwarp(0xffffffffu);
                            sh.merge.mkey[lane] = -1;
                            sh.merge.mx[lane] = 0.0f;
                            sh.merge.my[lane] = 0.0f;
                            sh.merge.mz[lane] = 0.0f;
                            __syncwarp(0xffffffffu);
                        }
                        if (failed)
                            break;
                    }
                    if (failed)
                        continue;
                    // Final 32-lane flush.
                    __syncwarp(0xffffffffu);
                    const int kk = sh.merge.mkey[lane];
                    const unsigned occ = __ballot_sync(0xffffffffu, kk >= 0);
                    const int total_u = __popc(occ);
                    if (total_u > 0) {
                        if (lane == 0)
                            sh.base_pos = reserve(s, origin, total_u);
                        __syncwarp(0xffffffffu);
                        if (sh.base_pos < 0)
                            continue;
                        if (kk >= 0) {
                            const int pos = sh.base_pos + __popc(occ & ((1u << lane) - 1));
                            put_triple(s, pos, origin, Row, kk,
                                       Colour{sh.merge.mx[lane], sh.merge.my[lane], sh.merge.mz[lane]});
                        }
                    }
                    __syncwarp(0xffffffffu);
                }
            } else {
                // General lines != 1 path (0-lobe Lambert or 2+-lobe coated): half-warp 0 runs lobe loop.
                if (hw == 0) {
                    for (int lobe = 0; lobe <= lines; ++lobe) {
                        if (branches & (1 << lobe))
                            continue;
                        Colour raw{};
                        law::Draw dk =
                            law::surface_line(av.laws, sh.event, sh.prep, lobe, lines, av.laws.numbers[lane16], &raw);
                        const Colour total{kind_detail::sum16(mask16, raw.x), kind_detail::sum16(mask16, raw.y),
                                           kind_detail::sum16(mask16, raw.z)};
                        const Real dp = dk.density > 0.0f ? dk.density : Real(0);
                        const Real p_sum = kind_detail::sum16(mask16, dp);
                        const Real c_sum = kind_detail::sum16(
                            mask16, dp > 0.0f ? dp * (along ? fabsf(dot(dk.direction, patch.m)) : Real(1)) : Real(0));
                        const int cnt = kind_detail::sum16_int(mask16, dp > 0.0f ? 1 : 0);
                        const Real projected =
                            (cnt && p_sum > 0.0f) ? (static_cast<Real>(cnt) / p_sum) * (c_sum / p_sum) : Real(0);
                        if (projected > 0.0f && projected < square) {
                            narrow_mask |= 1u << lobe;
                            ++narrow_count;
                            continue;
                        }
                        if (lane16 == 0) {
                            const RoughBudgets b_loc{sh.budget_ref, sh.budget_dif};
                            sh.b_lobe = law::surface_lobe(av.laws, sh.event, b_loc, lobe, lines);
                        }
                        __syncwarp(mask16);
                        const Colour b_lobe = sh.b_lobe;
                        const Colour sc{b_lobe.x > 0.0f && total.x > 0.0f ? b_lobe.x / total.x : Real(0),
                                        b_lobe.y > 0.0f && total.y > 0.0f ? b_lobe.y / total.y : Real(0),
                                        b_lobe.z > 0.0f && total.z > 0.0f ? b_lobe.z / total.z : Real(0)};
                        dk.weight = dk.weight * sc;
                        if (!kind_detail::emit_wide_lobe_halfwarp<true>(
                                s, origin, av, cell_meta, pc, m.piece, side, patch_idx, m.point, carried, emit_scale,
                                dk, sh, mask16, lane16, local_sum, local_taken, eff_share, total_items)) {
                            failed = true;
                            break;
                        }
                    }
                    if (!failed && total_items > 0) {
                        if (!kind_detail::flush_merge_table(s, origin, sh, mask16, lane16))
                            failed = true;
                    }
                }
                __syncwarp(0xffffffffu);
                if (__shfl_sync(0xffffffffu, failed ? 1 : 0, 0))
                    continue;
                narrow_mask = __shfl_sync(0xffffffffu, narrow_mask, 0);
                narrow_count = __shfl_sync(0xffffffffu, narrow_count, 0);
                total_items = __shfl_sync(0xffffffffu, total_items, 0);
            }

            // Reduce sum and taken across all 32 lanes.
            Colour sum = local_sum;
            Colour taken = local_taken;
            for (int off = 16; off >= 1; off >>= 1) {
                sum.x += __shfl_xor_sync(0xffffffffu, sum.x, off);
                sum.y += __shfl_xor_sync(0xffffffffu, sum.y, off);
                sum.z += __shfl_xor_sync(0xffffffffu, sum.z, off);
                taken.x += __shfl_xor_sync(0xffffffffu, taken.x, off);
                taken.y += __shfl_xor_sync(0xffffffffu, taken.y, off);
                taken.z += __shfl_xor_sync(0xffffffffu, taken.z, off);
            }

            const bool row = (total_items > 0);
            if (masked && narrow_mask) {
                // mask_query refuses a narrow lobe: the host's piece.
                if (lane == 0)
                    fail(s, origin, HostPiece);
                continue;
            }
            const int a_lines = (masked ? 1 : 0) + split_branches + narrow_count * law::draws;

            // Step B: pilot survey Event emission.
            if (lane == 0 && can_record && !s.v.shares && row && m.record_piece >= 0) {
                if (!event(s, origin, Event{p.cell, m.record_piece, m.record_st, p.w}))
                    sh.ok = 0;
            }
            __syncwarp(0xffffffffu);
            if (!sh.ok)
                continue;

            // Step C: children (half-warp 0 handles narrow/split/wide identically to fat path).
            Colour carried_out{};
            const bool need_children = cell_meta.draws && (a_lines > 0 || !row || eff_share > 0.0f);
            if (need_children && hw == 0) {
                if (lane16 == 0) {
                    if (narrow_mask) {
                        std::uint64_t h = mix64(key);
                        h = mix64(h ^ answer_kernel::bits_of(m.point.x));
                        h = mix64(h ^ answer_kernel::bits_of(m.point.y));
                        h = mix64(h ^ answer_kernel::bits_of(m.point.z));
                        h = mix64(h ^ answer_kernel::bits_of(local_d.x));
                        h = mix64(h ^ answer_kernel::bits_of(local_d.y));
                        h = mix64(h ^ answer_kernel::bits_of(local_d.z));
                        sh.child.shift_x = keyed_uniform(h, 0, 0, 41);
                        sh.child.shift_y = keyed_uniform(h, 0, 0, 42);
                    }
                    int draw = 0, scount = 0;
                    bool retry = false;
                    for (int lobe = 0; lobe < lines; ++lobe) {
                        if (branches & (1 << lobe)) {
                            Colour raw{};
                            const Vec2 u{keyed_uniform(s.v.cfg.stream, 0, key, 100 + 2 * draw),
                                         keyed_uniform(s.v.cfg.stream, 0, key, 101 + 2 * draw)};
                            const law::Draw d_item = law::surface_line(av.laws, sh.event, sh.prep, lobe, lines,
                                                                       number(sh.event, lobe, lines, u, retry), &raw);
                            if (peak(p.w * d_item.weight) > 0.0f) {
                                sh.child.split_dir[scount][0] = d_item.direction.x;
                                sh.child.split_dir[scount][1] = d_item.direction.y;
                                sh.child.split_dir[scount][2] = d_item.direction.z;
                                sh.child.split_w[scount][0] = d_item.weight.x;
                                sh.child.split_w[scount][1] = d_item.weight.y;
                                sh.child.split_w[scount][2] = d_item.weight.z;
                                sh.child.split_draw_idx[scount] = draw;
                                ++scount;
                            }
                            ++draw;
                        }
                    }
                    sh.child.split_count = scount;
                    sh.child.wide_valid = 0;
                    sh.child.wide_restore = 0;
                    sh.child.wide_fail = retry ? Lattice : Done;

                    if (sh.child.wide_fail == Done && (!row || eff_share > 0.0f)) {
                        unsigned wide_mask = 0;
                        int wn = 0;
                        for (int lobe = 0; lobe <= lines; ++lobe) {
                            if (!((branches | int(narrow_mask)) & (1 << lobe))) {
                                wide_mask |= (1u << lobe);
                                ++wn;
                            }
                        }
                        if (wn > 1 && (wide_mask & (1u << lines))) {
                            const RoughBudgets b_loc{sh.budget_ref, sh.budget_dif};
                            if (!(peak(law::surface_lobe(av.laws, sh.event, b_loc, lines, lines)) > 0.0f)) {
                                wide_mask &= ~(1u << lines);
                                --wn;
                            }
                        }
                        bool restore = !wn && eff_share > 0.0f;
                        if (wn > 0) {
                            if (wn > 1 && !(eff_share > 0.0f)) {
                                sh.child.wide_fail = Wide;
                            } else {
                                const int wdraw_i = a_lines;
                                const Real x = keyed_uniform(s.v.cfg.stream, 0, key, 100 + 2 * wdraw_i) * wn;
                                const int k = int(x) < wn ? int(x) : wn - 1;
                                const int wk = kind_detail::kth_set_bit(wide_mask, k);
                                const Vec2 u{x - k, keyed_uniform(s.v.cfg.stream, 0, key, 101 + 2 * wdraw_i)};
                                Colour raw{};
                                bool wretry = false;
                                const law::Draw item = law::surface_line(av.laws, sh.event, sh.prep, wk, lines,
                                                                         number(sh.event, wk, lines, u, wretry), &raw);
                                if (wretry) {
                                    sh.child.wide_fail = WideTrig;
                                } else {
                                    restore = eff_share > 0.0f && !(peak(p.w * item.weight) > 0.0f);
                                    if (restore && wn > 1 && item.density > 0.0f) {
                                        sh.child.wide_fail = Shared;
                                    } else if (peak(p.w * item.weight) > 0.0f) {
                                        sh.child.wide_dir[0] = item.direction.x;
                                        sh.child.wide_dir[1] = item.direction.y;
                                        sh.child.wide_dir[2] = item.direction.z;
                                        sh.child.wide_w[0] = item.weight.x;
                                        sh.child.wide_w[1] = item.weight.y;
                                        sh.child.wide_w[2] = item.weight.z;
                                        sh.child.wide_draw_idx = wdraw_i;
                                        sh.child.wide_valid = 1;
                                    }
                                }
                            }
                        }
                        sh.child.wide_restore = restore ? 1 : 0;
                    }
                    if (sh.child.wide_fail != Done)
                        fail(s, origin, sh.child.wide_fail);
                }
                __syncwarp(mask16);
                if (sh.child.wide_fail == Done) {
                    if (sh.child.wide_restore && total_items > 0) {
                        const kind_detail::TripleSink ts{s.round, s.origins,    s.triples,  s.chunks,
                                                         s.head,  s.triple_cap, s.chunk_cap};
                        if (kind_detail::surface_law_restore(ts, origin, s.v.cells, p.cell, m.piece, side, patch_idx,
                                                             m.point, carried, eff_share, lines, branches, narrow_mask,
                                                             &sh, mask16, lane16)) {
                            sum = sum + taken;
                        } else {
                            if (lane16 == 0)
                                sh.child.wide_fail = Space;
                        }
                    }
                    if (sh.child.wide_fail == Done && !narrow_mask) {
                        if (lane16 == 0) {
                            const int nchild = sh.child.split_count + (sh.child.wide_valid ? 1 : 0);
                            int heavy = 0;
                            Real best_pk = -1.0f, tot_pk = 0.0f;
                            for (int sidx = 0; sidx < sh.child.split_count; ++sidx) {
                                const Real pk = peak(p.w * Colour{sh.child.split_w[sidx][0], sh.child.split_w[sidx][1],
                                                                  sh.child.split_w[sidx][2]});
                                tot_pk += pk;
                                if (pk > best_pk) {
                                    best_pk = pk;
                                    heavy = sidx;
                                }
                            }
                            if (sh.child.wide_valid) {
                                const Real pk = peak(
                                    eff_share > 0.0f
                                        ? taken
                                        : (p.w * Colour{sh.child.wide_w[0], sh.child.wide_w[1], sh.child.wide_w[2]}));
                                tot_pk += pk;
                                if (pk > best_pk) {
                                    best_pk = pk;
                                    heavy = sh.child.split_count;
                                }
                            }
                            int pick = -1;
                            if (nchild > 1 && p.one) {
                                Real u = tot_pk * keyed_uniform(s.v.cfg.stream, 0, key, 98);
                                pick = 0;
                                for (int k = 0; k + 1 < nchild; ++k) {
                                    const Real pk =
                                        (k < sh.child.split_count)
                                            ? peak(p.w * Colour{sh.child.split_w[k][0], sh.child.split_w[k][1],
                                                                sh.child.split_w[k][2]})
                                            : peak(eff_share > 0.0f
                                                       ? taken
                                                       : (p.w * Colour{sh.child.wide_w[0], sh.child.wide_w[1],
                                                                       sh.child.wide_w[2]}));
                                    if (u < pk)
                                        break;
                                    u -= pk;
                                    ++pick;
                                }
                            }
                            for (int k = 0; k < nchild; ++k) {
                                if (pick >= 0 && k != pick)
                                    continue;
                                const bool is_wide = (k == sh.child.split_count);
                                const Vec3 d_dir =
                                    is_wide ? Vec3{sh.child.wide_dir[0], sh.child.wide_dir[1], sh.child.wide_dir[2]}
                                            : Vec3{sh.child.split_dir[k][0], sh.child.split_dir[k][1],
                                                   sh.child.split_dir[k][2]};
                                const Colour d_w =
                                    is_wide ? Colour{sh.child.wide_w[0], sh.child.wide_w[1], sh.child.wide_w[2]}
                                            : Colour{sh.child.split_w[k][0], sh.child.split_w[k][1],
                                                     sh.child.split_w[k][2]};
                                const int draw_i = is_wide ? sh.child.wide_draw_idx : sh.child.split_draw_idx[k];
                                Packet ch =
                                    kind_detail::make_child_packet(p, c, sh.world_point, local_d, key, sh.w[0], a_lines,
                                                                   draw_i, d_dir, p.w * d_w, eff_share, taken);
                                if (pick >= 0) {
                                    const Real opk = peak(ch.w);
                                    ch.w = opk > 0.0f ? (tot_pk / opk) * ch.w : Colour{};
                                } else if (nchild > 1) {
                                    ch.one = (k != heavy);
                                }
                                carried_out = carried_out + ch.w;
                                push_child(s, ch, origin);
                            }
                        }
                    } else if (sh.child.wide_fail == Done) {
                        // Narrow-lobe 16-lane lattice draws (shared outlined helper).
                        const kind_detail::NarrowChildCtx nctx{s.round,  s.origins, s.v.cells,  s.v.geo.cells,
                                                               s.live(), s.next(),  s.capacity, s.v.cfg.stream};
                        carried_out = kind_detail::surface_law_narrow_children(nctx, i, origin, lines, split_branches,
                                                                               narrow_mask, a_lines, key, local_d,
                                                                               eff_share, taken, &sh, mask16, lane16);
                    }
                }
            }
            __syncwarp(0xffffffffu);
            if (!kind_detail::alive32(s, origin, lane))
                continue;

            if (lane == 0) {
                add(&s.origins[origin].absorbed, p.w - sum - carried_out);
            }
        }
    }

    // Thin-round warp-per-visit SurfaceUniform: 32 lanes per beam.
    // Single batched reserve(2 or 3); lanes 0..2 write Row/Incident/Straight in parallel,
    // lane 3 emits pilot event, lane 4 runs optional shared draw.
    template <>
    __global__ void __launch_bounds__(KindLaunch<SurfaceUniform>::block,
                                      KindLaunch<SurfaceUniform>::min_blocks) kind<SurfaceUniform, true>(Sweep s) {
        if (s.round->n >= s.warp_below)
            return;
        const auto range = s.round->range[SurfaceUniform];
        const int n = range.end - range.begin;
        const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int stride = (gridDim.x * blockDim.x) >> 5;
        const int lane = threadIdx.x & 31;

        for (int idx = warp_id; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!kind_detail::alive32(s, origin, lane))
                continue;

            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const auto& pc = av.pieces[m.piece];
            const bool back = m.side < 0;
            const Vec3 local_d = kept_gpu::local(c, p.d);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));

            if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                if (lane == 0)
                    fail(s, origin, HostPiece);
                continue;
            }
            if (cell_meta.base < 0) {
                if (lane == 0)
                    fail(s, origin, Unsupported);
                continue;
            }

            const auto& patch = av.patches[m.patch];
            const int g = cell_meta.base + patch.leaving_first;
            if (unsigned(g) >= (1u << 30)) {
                if (lane == 0)
                    fail(s, origin, Space);
                continue;
            }

            Colour rho{};
            if (lane == 0)
                rho = answer_kernel::surface_colour(av, m.piece, m.point);
            rho.x = __shfl_sync(0xffffffffu, rho.x, 0);
            rho.y = __shfl_sync(0xffffffffu, rho.y, 0);
            rho.z = __shfl_sync(0xffffffffu, rho.z, 0);

            const Colour row_w = rho * p.w;
            const Colour inc_w = p.w;
            const bool can_record = (cell_meta.draws && !p.mixed && p.shared < s.v.cfg.depth);
            const Real raw_share = (can_record && s.v.shares && m.record_piece >= 0)
                                       ? s.v.shares[cell_meta.pieces + m.record_piece]
                                       : Real(0);
            const Real eff_share = raw_share > 0.0f ? raw_share : Real(0);
            const Real emit_scale = eff_share > 0.0f ? (1.0f - eff_share) : Real(1);
            const Colour sw_row = emit_scale * row_w;
            const Colour sw_inc = emit_scale * inc_w;
            const bool want_straight = s.v.cfg.flight && !p.turned;
            const int n_triples = want_straight ? 3 : 2;

            int base_pos = 0;
            if (lane == 0)
                base_pos = reserve(s, origin, n_triples);
            base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            if (base_pos < 0)
                continue;

            if (lane == 0)
                put_triple(s, base_pos, origin, Row, g, sw_row);
            else if (lane == 1)
                put_triple(s, base_pos + 1, origin, Incident, g, sw_inc);
            else if (lane == 2 && want_straight)
                put_triple(s, base_pos + 2, origin, Straight, g, sw_inc);

            int ev_ok = 1;
            if (lane == 0 && can_record && !s.v.shares && m.record_piece >= 0) {
                if (!event(s, origin, Event{p.cell, m.record_piece, m.record_st, p.w}))
                    ev_ok = 0;
            }
            if (!__shfl_sync(0xffffffffu, ev_ok, 0))
                continue;

            Colour sum = sw_row;
            const Colour taken = eff_share > 0.0f ? (eff_share * row_w) : Colour{};
            Colour carried_out{};
            if (cell_meta.draws && eff_share > 0.0f) {
                int draw_ok = 1;
                if (lane == 0) {
                    if (!kind_detail::surface_uniform_shared_draw(s, origin, p, m, cell_meta, av, c, pc, back, local_d,
                                                                  key, rho, row_w, inc_w, g, eff_share, taken, sum,
                                                                  carried_out)) {
                        draw_ok = 0;
                    }
                }
                if (!__shfl_sync(0xffffffffu, draw_ok, 0))
                    continue;
            }
            if (lane == 0)
                add(&s.origins[origin].absorbed, p.w - sum - carried_out);
        }
    }

    // =========================================================================
    // 3. Kind::Pass — cell portal exit, glass interior volume, Stop, or next round
    // =========================================================================
    template <>
    __global__ void __launch_bounds__(KindLaunch<Pass>::block,
                                      KindLaunch<Pass>::min_blocks) kind<Pass, false>(Sweep s) {
        if (s.round->n < s.warp_below)
            return;
        const auto range = s.round->range[Pass];
        const int n = range.end - range.begin;
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int stride = gridDim.x * blockDim.x;

        for (int idx = tid; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!alive(s, origin))
                continue;

            Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& c = s.v.geo.cells[p.cell];
            const Vec3 local_d = kept_gpu::local(c, p.d);

            if (cell_meta.glass.ior > 0.0f && p.leave &&
                dot(local_d, cell_meta.answer.pieces[std::uint32_t(p.handle)].frame.m) < 0.0f) {
                if (!kind_detail::pass_glass_volume(s, origin, cell_meta, m.distance, p))
                    continue;
            }

            p.point = c.origin + world(c, m.point);
            p.face = m.face;
            p.st = m.st;

            if (p.mixed) {
                kind_detail::pass_mixed_stop(s, origin, cell_meta, p, local_d);
                continue;
            }

            p.leave = false;
            push_child(s, p, origin);
        }
    }

    // Thin-round warp-per-visit Pass: 3-lane parallel glass_volume + 32-lane warp_locate for p.mixed.
    template <>
    __global__ void __launch_bounds__(KindLaunch<Pass>::block, KindLaunch<Pass>::min_blocks) kind<Pass, true>(Sweep s) {
        if (s.round->n >= s.warp_below)
            return;
        __shared__ LocateScratch loc_sh[KindLaunch<Pass>::block / 32];
        const auto range = s.round->range[Pass];
        const int n = range.end - range.begin;
        const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int stride = (gridDim.x * blockDim.x) >> 5;
        const int lane = threadIdx.x & 31;
        auto& sh = loc_sh[threadIdx.x >> 5];

        for (int idx = warp_id; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!kind_detail::alive32(s, origin, lane))
                continue;

            Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& c = s.v.geo.cells[p.cell];
            const Vec3 local_d = kept_gpu::local(c, p.d);

            if (cell_meta.glass.ior > 0.0f && p.leave &&
                dot(local_d, cell_meta.answer.pieces[std::uint32_t(p.handle)].frame.m) < 0.0f) {
                Colour volume{};
                if (!kind_detail::warp_glass_volume(cell_meta.glass, m.distance, volume, lane)) {
                    if (lane == 0)
                        fail(s, origin, Volume);
                    continue;
                }
                const Colour through = p.w * volume;
                if (lane == 0)
                    add(&s.origins[origin].absorbed, p.w - through);
                p.w = through;
            }

            p.point = c.origin + world(c, m.point);
            p.face = m.face;
            p.st = m.st;

            if (p.mixed) {
                bool out = false;
                const int j = warp_locate(cell_meta.answer, p.face, p.st, local_d, &out, sh, lane);
                if (lane == 0) {
                    if (!out || j < 0) {
                        fail(s, origin, Channel);
                    } else {
                        const Stop st_rec{
                            {p.point, p.d, p.w, p.st, p.key, p.cut, p.face, s.v.map[cell_meta.out + j], p.turned},
                            local_d,
                            p.cell,
                            j,
                            p.in_face,
                            p.steps,
                            p.events,
                            p.one};
                        stop(s, origin, st_rec);
                    }
                }
                continue;
            }

            p.leave = false;
            if (lane == 0)
                push_child(s, p, origin);
        }
    }

    // =========================================================================
    // 4. Kind::Ended — terminated beam absorption accounting
    // =========================================================================
    template <>
    __global__ void __launch_bounds__(KindLaunch<Ended>::block,
                                      KindLaunch<Ended>::min_blocks) kind<Ended, false>(Sweep s) {
        const auto range = s.round->range[Ended];
        const int n = range.end - range.begin;
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int stride = gridDim.x * blockDim.x;

        for (int idx = tid; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!alive(s, origin))
                continue;

            const Packet p = s.live().get(i);
            add(&s.origins[origin].absorbed, p.w);
        }
    }

    // =========================================================================
    // 5. Kind::GlassEvent — dielectric pair split (reflection + transmission)
    // =========================================================================
    template <>
    __global__ void __launch_bounds__(KindLaunch<GlassEvent>::block,
                                      KindLaunch<GlassEvent>::min_blocks) kind<GlassEvent, false>(Sweep s) {
        if (s.round->n < s.warp_below)
            return;
        const auto range = s.round->range[GlassEvent];
        const int n = range.end - range.begin;
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int stride = gridDim.x * blockDim.x;

        for (int idx = tid; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!alive(s, origin))
                continue;

            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const auto& pc = av.pieces[m.piece];
            const bool back = m.side < 0;
            const Vec3 local_d = kept_gpu::local(c, p.d);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));

            const int chain = p.leave ? int(p.handle >> 40) : 0;
            if (chain >= s.v.cfg.glass_limit) {
                add(&s.origins[origin].unresolved, p.w);
                continue;
            }
            if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                fail(s, origin, HostPiece);
                continue;
            }
            if (!cell_meta.draws) {
                add(&s.origins[origin].absorbed, p.w);
                continue;
            }
            if (pc.lines != 2) {
                fail(s, origin, GlassShape);
                continue;
            }

            std::uint64_t w_loc[4];
            answer_kernel::pack_surface(pc, m.piece, back, m.point, local_d, false, m.distance, w_loc);
            w_loc[0] |= std::uint64_t(chain + 1) << 40;

            law::Draw pair[2]{};
            const auto surf = answer_kernel::surface_inputs(av, m.piece, w_loc);
            const Vec3 geom_n = back ? (-1.0f * pc.frame.m) : pc.frame.m;
            if (!split_glass(cell_meta.glass, surf, geom_n, back, m.distance, pair)) {
                fail(s, origin, GlassSplit);
                continue;
            }

            using namespace answer_kernel::plain_law;
            const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                               ? Vec2{fixed(w_loc[1] >> 32, 3), fixed(w_loc[1] & 0xffffffffu, 3)}
                               : Vec2{unpack(w_loc[1]), unpack(w_loc[2])};
            const Vec3 world_point =
                c.origin + world(c, pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]));

            Packet c0{}, c1{};
            int nchild = 0;
            int heavy = 0;
            Real pk0 = 0.0f, pk1 = 0.0f;
            {
                const Colour cw0 = p.w * pair[0].weight;
                const Real pk = peak(cw0);
                if (pk > 0.0f) {
                    c0 = kind_detail::make_child_packet(p, c, world_point, local_d, key, w_loc[0], 2, 0,
                                                        pair[0].direction, cw0, Real(0), Colour{});
                    pk0 = pk;
                    nchild = 1;
                }
            }
            {
                const Colour cw1 = p.w * pair[1].weight;
                const Real pk = peak(cw1);
                if (pk > 0.0f) {
                    const Packet ch = kind_detail::make_child_packet(p, c, world_point, local_d, key, w_loc[0], 2, 1,
                                                                     pair[1].direction, cw1, Real(0), Colour{});
                    if (nchild == 0) {
                        c0 = ch;
                        pk0 = pk;
                        nchild = 1;
                    } else {
                        c1 = ch;
                        pk1 = pk;
                        if (pk1 > pk0)
                            heavy = 1;
                        nchild = 2;
                    }
                }
            }
            if (nchild == 2) {
                if (p.one) {
                    const Real tot = pk0 + pk1;
                    const Real u = tot * keyed_uniform(s.v.cfg.stream, 0, key, 98);
                    const bool pick1 = !(u < pk0);
                    Packet one = pick1 ? c1 : c0;
                    const Real opk = pick1 ? pk1 : pk0;
                    one.w = opk > 0.0f ? (tot / opk) * one.w : Colour{};
                    c0 = one;
                    nchild = 1;
                } else {
                    c0.one = (0 != heavy);
                    c1.one = (1 != heavy);
                }
            }

            Colour carried_out{};
            if (nchild >= 1) {
                carried_out = carried_out + c0.w;
                push_child(s, c0, origin);
            }
            if (nchild >= 2) {
                carried_out = carried_out + c1.w;
                push_child(s, c1, origin);
            }
            if (!alive(s, origin))
                continue;

            add(&s.origins[origin].absorbed, p.w - carried_out);
        }
    }

    // Thin-round warp-per-visit GlassEvent: 32 lanes per beam.
    // 3-lane parallel warp_glass_volume when inside glass; lane 0 runs Fresnel/Snell split + child push.
    template <>
    __global__ void __launch_bounds__(KindLaunch<GlassEvent>::block,
                                      KindLaunch<GlassEvent>::min_blocks) kind<GlassEvent, true>(Sweep s) {
        if (s.round->n >= s.warp_below)
            return;
        const auto range = s.round->range[GlassEvent];
        const int n = range.end - range.begin;
        const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int stride = (gridDim.x * blockDim.x) >> 5;
        const int lane = threadIdx.x & 31;

        for (int idx = warp_id; idx < n; idx += stride) {
            const int i = s.order[range.begin + idx];
            const int origin = s.live().origin[i];
            if (!kind_detail::alive32(s, origin, lane))
                continue;

            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const auto& pc = av.pieces[m.piece];
            const bool back = m.side < 0;
            const Vec3 local_d = kept_gpu::local(c, p.d);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));

            const int chain = p.leave ? int(p.handle >> 40) : 0;
            if (chain >= s.v.cfg.glass_limit) {
                if (lane == 0)
                    add(&s.origins[origin].unresolved, p.w);
                continue;
            }
            if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                if (lane == 0)
                    fail(s, origin, HostPiece);
                continue;
            }
            if (!cell_meta.draws) {
                if (lane == 0)
                    add(&s.origins[origin].absorbed, p.w);
                continue;
            }
            if (pc.lines != 2) {
                if (lane == 0)
                    fail(s, origin, GlassShape);
                continue;
            }

            // 3-lane parallel glass_volume when inside glass (avoids 3 serial double exp2 calls).
            Colour volume{1.0f, 1.0f, 1.0f};
            if (back) {
                if (!kind_detail::warp_glass_volume(cell_meta.glass, m.distance, volume, lane)) {
                    if (lane == 0)
                        fail(s, origin, GlassSplit);
                    continue;
                }
            }

            if (lane == 0) {
                std::uint64_t w_loc[4];
                answer_kernel::pack_surface(pc, m.piece, back, m.point, local_d, false, m.distance, w_loc);
                w_loc[0] |= std::uint64_t(chain + 1) << 40;

                const auto surf = answer_kernel::surface_inputs(av, m.piece, w_loc);
                const Vec3 geom_n = back ? (-1.0f * pc.frame.m) : pc.frame.m;
                // Compute Fresnel/Snell pair with precomputed volume (identical to split_glass).
                law::Draw pair[2]{};
                const Real ni = back ? cell_meta.glass.ior : Real(1);
                const Real nt = back ? Real(1) : cell_meta.glass.ior;
                const Vec3 sd = surf.along, sn = surf.law.m;
                const Real cs = -dot(sd, sn);
                pair[0].direction = sd + (2.0f * cs) * sn;
                const Real eta = nt / ni;
                const Real sin2 = (1.0f - cs * cs) / (eta * eta);
                Real f = 1.0f;
                if (sin2 <= 1.0f) {
                    const Real ct = sqrtf(1.0f - sin2);
                    pair[1].direction = normalize((1.0f / eta) * sd + (cs / eta - ct) * sn);
                    const Real st2 = (1.0f - cs * cs) * (ni * ni) / (nt * nt);
                    if (st2 <= 1.0f) {
                        const Real co = sqrtf(1.0f - st2);
                        const Real rs = (ni * cs - nt * co) / (ni * cs + nt * co);
                        const Real rp = (nt * cs - ni * co) / (nt * cs + ni * co);
                        f = 0.5f * (rs * rs + rp * rp);
                    }
                }
                pair[0].weight = f * volume;
                pair[1].weight =
                    ((1.0f - f) * Colour{sqrtf(surf.rho.x), sqrtf(surf.rho.y), sqrtf(surf.rho.z)}) * volume;
                if (surf.shaded) {
                    if ((dot(pair[0].direction, geom_n) > 0.0f) != (dot(pair[0].direction, sn) > 0.0f))
                        pair[0].weight = {};
                    if ((dot(pair[1].direction, geom_n) > 0.0f) != (dot(pair[1].direction, sn) > 0.0f))
                        pair[1].weight = {};
                }

                using namespace answer_kernel::plain_law;
                const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                                   ? Vec2{fixed(w_loc[1] >> 32, 3), fixed(w_loc[1] & 0xffffffffu, 3)}
                                   : Vec2{unpack(w_loc[1]), unpack(w_loc[2])};
                const Vec3 world_point =
                    c.origin + world(c, pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]));

                Packet c0{}, c1{};
                int nchild = 0, heavy = 0;
                Real pk0 = 0.0f, pk1 = 0.0f;
                {
                    const Colour cw0 = p.w * pair[0].weight;
                    const Real pk = peak(cw0);
                    if (pk > 0.0f) {
                        c0 = kind_detail::make_child_packet(p, c, world_point, local_d, key, w_loc[0], 2, 0,
                                                            pair[0].direction, cw0, Real(0), Colour{});
                        pk0 = pk;
                        nchild = 1;
                    }
                }
                {
                    const Colour cw1 = p.w * pair[1].weight;
                    const Real pk = peak(cw1);
                    if (pk > 0.0f) {
                        const Packet ch = kind_detail::make_child_packet(p, c, world_point, local_d, key, w_loc[0], 2,
                                                                         1, pair[1].direction, cw1, Real(0), Colour{});
                        if (nchild == 0) {
                            c0 = ch;
                            pk0 = pk;
                            nchild = 1;
                        } else {
                            c1 = ch;
                            pk1 = pk;
                            if (pk1 > pk0)
                                heavy = 1;
                            nchild = 2;
                        }
                    }
                }
                if (nchild == 2) {
                    if (p.one) {
                        const Real tot = pk0 + pk1;
                        const Real u = tot * keyed_uniform(s.v.cfg.stream, 0, key, 98);
                        const bool pick1 = !(u < pk0);
                        Packet one = pick1 ? c1 : c0;
                        const Real opk = pick1 ? pk1 : pk0;
                        one.w = opk > 0.0f ? (tot / opk) * one.w : Colour{};
                        c0 = one;
                        nchild = 1;
                    } else {
                        c0.one = (0 != heavy);
                        c1.one = (1 != heavy);
                    }
                }

                Colour carried_out{};
                if (nchild >= 1) {
                    carried_out = carried_out + c0.w;
                    push_child(s, c0, origin);
                }
                if (nchild >= 2) {
                    carried_out = carried_out + c1.w;
                    push_child(s, c1, origin);
                }
                if (alive(s, origin))
                    add(&s.origins[origin].absorbed, p.w - carried_out);
            }
        }
    }
}  // namespace bolt::resident::sweep
