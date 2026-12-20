#pragma once
// What the sweep's kernel files share: the unnamed-namespace device helpers and state (one copy a file, as
// in the one file before the split: probe, probing, roulette), and the declarations of the kernels the pass
// launches, each defined in one kernel file (sweep_<part>.cu). The host writes the state of every file at
// once (set_state).
#include "sweep.cuh"
#include "bolt/unified/kept_arena.cuh"
#include "sweep_mask.cuh"
#include "sweep_law.cuh"
#include "sweep_locate.cuh"
#include "sweep_march.cuh"
#include "bolt/core/gpu_fast.hpp"
#include <stdexcept>
#include <string>

namespace bolt::resident::sweep {
    // The full walker step of one visit, as the wave's scratch slot holds it.
    struct Visit {
        static constexpr int row_limit = 2 + 3 * (width + 1);
        AnswerSlot a;
        Entry rows[row_limit];
        Packet stack[law::max_lobes * law::draws + law::max_lobes + 1], home[1];
        Event events[1];
        Stop stops[1];
    };
    // Per-visit cost probe of the timed host loop (BOLT_KEPT_SWEEP_LOG=2):
    // clock64 cycles per beam slot and the chain's running sum.
    struct Probe {
        long long *enter, *query, *trace, *chain[2];
        int *work, *children, *rows, *cell, *nodes, *tests, *tree;
        long long *cross, *march;
        // Per slot, splits: enter cross, locate, rows, sums; route march,
        // locate, patch, record, total.
        long long* split;
        unsigned long long* chain_max;
    };
    struct Roulette {
        Real theta = 0, q = 1;
        int s0 = 0;
    };
    // The two crossing rows of an entry.
    struct Crossings {
        static constexpr int row_limit = 2;
        Entry rows[row_limit];
    };
    // Pause at the first eligible answer, after crossing/step accounting
    // and before emitting any of its rows or children. A directional hit
    // is a candidate here: only the law itself can know if its row is empty.
    struct Deferred {
        Packet packet;
        Meeting meeting;
    };
    namespace {
        inline void check(cudaError_t error) {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string("KEPT_SWEEP ") + cudaGetErrorString(error));
        }
        constexpr int threads = 128;
        constexpr int bins = Round::bins;
        constexpr int fat_round_beams = 32768;
        __device__ Probe probe;
        __device__ __constant__ bool probing;
        // Unbiased termination (BOLT_KEPT_ROULETTE=1, docs: architecture 4.4). A beam whose
        // largest channel is below theta of its start weight survives with probability
        // weight / (theta start); a beam past s0 steps survives each step with probability q.
        // A survivor's weight is divided by its probability, so every row keeps its mean.
        // theta: the roulette adds at most sqrt(theta F(theta)) of relative noise to an unknown,
        // F(theta) the row weight written below theta of the start (census: F(2^-10) = 5.5e-4);
        // 2^-10 is the largest power of two that keeps it under half an 8-bit step (1/510).
        // s0, q: the tail is glass chains losing ~3% a visit (census); past 32 steps and events
        // (beyond the ~13 fat rounds and the chains' first bounces) a beam survives a visit with
        // one half, so its expected further depth is two rounds (census rr1: no gate cost).
        constexpr Real roulette_theta = Real(1) / Real(1024), roulette_q = Real(1) / Real(2);
        constexpr int roulette_s0 = 32;
        __device__ __constant__ Roulette roulette;
        // BOLT_KEPT_SWEEP_CHAIN=1: a plain pass between ordinary cells goes on inside the round.
        __device__ __constant__ bool chain_passes;
        constexpr int patch_branch = 12;
        constexpr int patch_candidates = 13;
        constexpr int splits = 14;
        __device__ inline void split_at(int slot, int k, long long& last) {
            if (probing) {
                const long long t = clock64();
                probe.split[size_t(slot) * splits + k] = t - last;
                last = t;
            }
        }
        // Polygon vertices a locate scans at (face, st): the cost of its loop.
        __device__ inline int locate_work(const answer_kernel::View& v, int face, Vec2 st) {
            if (face < 0 || face >= v.face_count)
                return 0;
            const auto& fc = v.faces[face];
            if (!(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y))
                return 0;
            const int iu = answer_kernel::interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), fc.nu);
            const int iv = answer_kernel::interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), fc.nv);
            const int cell = fc.cells_first + iu + fc.nu * iv;
            const answer_kernel::Candidates c = answer_kernel::candidates_of(v, fc, cell, iu, iv, st);
            int work = 0;
            for (int k = c.begin; k < c.end; ++k) {
                int pid, q0, nq;
                c.at(v, k, &pid, &q0, &nq);
                work += 1;
                for (int f = q0; f < q0 + nq; ++f) {
                    const int q = c.polygon(v, f);
                    work += v.poly_vertex_first[q + 1] - v.poly_vertex_first[q];
                }
            }
            return work;
        }
        // answer_kernel::nearest's traversal from the cell's entry point,
        // counting the nodes popped and the triangles tested.
        __device__ inline void count_march(const answer_kernel::View& v, Vec3 o, Vec3 d, int& nodes, int& tests) {
            nodes = tests = 0;
            Real ex_distance = 0;
            int ex_face = -1;
            Vec2 ex_st{};
            Vec3 ex_point{};
            if (!answer_kernel::ray_exit(v, o, d, &ex_distance, &ex_face, &ex_st, &ex_point) || !v.node_count)
                return;
            Real t = fmaxf(0, ex_distance);
            const Vec3 inv{Real(1.0f / d.x), Real(1.0f / d.y), Real(1.0f / d.z)};
            int stack[128], top = 0, hit = -1;
            stack[top++] = 0;
            while (top > 0) {
                const auto& n = v.nodes[stack[--top]];
                ++nodes;
                if (answer_kernel::box_entry(o, inv, n.lo, n.hi) > t)
                    continue;
                if (n.count == 0) {
                    if (top + 2 > 128)
                        return;
                    stack[top++] = n.first;
                    stack[top++] = n.second;
                    continue;
                }
                for (int k = n.first; k < n.first + n.count; ++k) {
                    const int i = v.members[k];
                    Real ti;
                    ++tests;
                    if (answer_kernel::ray_triangle(o, d, v.pieces[i], ti) && ti > 0 &&
                        (ti < t || (ti == t && i < hit))) {
                        t = ti;
                        hit = i;
                    }
                }
            }
        }
        __device__ inline bool nonzero(Colour c) {
            return c.x != 0 || c.y != 0 || c.z != 0;
        }
        __device__ inline int global_thread() {
            return blockIdx.x * blockDim.x + threadIdx.x;
        }
        template <class Storage> __device__ void flush_rows(const Sweep& s, int o, const Storage& lane, int count) {
            if (!count)
                return;
            const int first = reserve(s, o, count);
            if (first < 0)
                return;
            for (int k = 0; k < count; ++k) {
                const auto& e = lane.rows[k];
                put_triple(s, first + k, o, e.group(), e.key(), e.weight);
            }
        }
        __device__ void flush_sums(const Sweep& s, int o, const Result& r) {
            auto& st = s.origins[o];
            if (nonzero(r.cut))
                add(&st.cut, r.cut);
            if (nonzero(r.absorbed))
                add(&st.absorbed, r.absorbed);
            if (nonzero(r.sink))
                add(&st.sink, r.sink);
            if (nonzero(r.unresolved))
                add(&st.unresolved, r.unresolved);
            if (nonzero(r.sample))
                add(&st.sample, r.sample);
            if (r.steps)
                atomicAdd(&st.steps, r.steps);
            if (r.dispatched)
                atomicAdd(&st.dispatched, r.dispatched);
        }
        // The roulette of one visit (see Roulette): true when the beam ends. A survivor's
        // weight is raised; the ledger books the gain or the ended weight against the cut.
        __device__ inline bool roulette_ends(const Sweep& s, Packet& p, Result& r) {
            if (!(p.cell >= 0 && peak(p.w) > 0 && (roulette.theta > 0 || roulette.s0 > 0) && s.v.cfg.cut > 0))
                return false;
            // The start weight: p.cut is cfg.cut of it.
            const Real floor_w = roulette.theta * (p.cut / s.v.cfg.cut);
            Real survive = peak(p.w) < floor_w ? peak(p.w) / floor_w : Real(1);
            if (roulette.s0 > 0 && p.steps + p.events >= roulette.s0)
                survive *= roulette.q;
            if (!(survive < 1))
                return false;
            const std::uint64_t event =
                mix64(p.key ^ mix64(std::uint64_t(p.steps) * 4096 + std::uint64_t(p.events) + 1));
            const Colour before = p.w;
            if (keyed_uniform(s.v.cfg.stream, 0, event, PURPOSE_ROULETTE) < survive) {
                p.w = (Real(1) / survive) * p.w;
                r.cut = r.cut + (before - p.w);
                return false;
            }
            r.cut = r.cut + before;
            return true;
        }
        // alive(), the same in every lane of a warp that steps one beam: another
        // warp may fail the origin between two lanes' reads.
        template <bool Warp> __device__ inline bool uniform_alive(const Sweep& s, int origin) {
            if constexpr (Warp)
                return __shfl_sync(~0u, int(alive(s, origin)), 0) != 0;
            else
                return alive(s, origin);
        }
        // WalkerImpl::cross with the warp's locate.
        __device__ inline int warp_cross(WalkerImpl<Crossings>& w, Packet& p, int expected, LocateScratch& sh,
                                         int lane) {
            const auto& v = w.v;
            const auto& m = v.cells[p.cell];
            if (!m.traceable)
                return Unsupported;
            const auto d = kept_gpu::local(v.geo.cells[p.cell], p.d);
            bool out = false;
            const int i = warp_locate(m.answer, p.face, p.st, d, &out, sh, lane);
            if (!out || i < 0)
                return Channel;
            const int g = v.map[m.out + i];
            if (expected >= 0 && g != expected)
                return Channel;
            if (!w.add(Crossing, g, p.w))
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
                w.r.sink = w.r.sink + p.w;
            return Done;
        }
        __device__ inline void classify(const Sweep& s, int i, int kind, int bin) {
            s.meet[i].kind = kind;
            s.meet[i].bin = bin;
            atomicAdd(&s.round->histogram[kind * bins + bin], 1);
        }
    }  // namespace

    // The unnamed-namespace state of one file, as the host writes it: a null member is left as it is.
    struct State {
        const Probe* probe = nullptr;
        const bool* probing = nullptr;
        const Roulette* roulette = nullptr;
        const bool* chain_passes = nullptr;
    };
    namespace {
        inline void set_state_here(const State& state) {
            if (state.probe)
                check(cudaMemcpyToSymbol(probe, state.probe, sizeof(Probe)));
            if (state.probing)
                check(cudaMemcpyToSymbol(probing, state.probing, sizeof(bool)));
            if (state.roulette)
                check(cudaMemcpyToSymbol(roulette, state.roulette, sizeof(Roulette)));
            if (state.chain_passes)
                check(cudaMemcpyToSymbol(chain_passes, state.chain_passes, sizeof(bool)));
        }
    }  // namespace

    inline namespace kernels {
        template <bool Extended> __global__ void roots(Sweep s, Lane* lanes, const int* active, int n, int begin);
        __global__ void paired_roots(Sweep s, Lane* lanes, const int* active, int n);
        template <bool Warp, bool StrictInterior = false> __global__ void __launch_bounds__(threads) enter(Sweep s);
        template <int First, int Last> __global__ void __launch_bounds__(1024) offsets(Sweep s);
        template <int First, int Last> __global__ void __launch_bounds__(threads) scatter(Sweep s);
        __global__ void defer_hits(Sweep s, Deferred* saved, Event* samples, int* origins);
        __global__ void resume_hits(Sweep s, const Deferred* saved, const int* origins);
        __global__ void prepare_resume(Sweep s, cudaGraphConditionalHandle first_round, int limit);
        template <int First, int Last> __global__ void __launch_bounds__(threads) forward(Sweep s);
        template <bool graph>
        __global__ void __launch_bounds__(1024)
            close(Sweep s, cudaGraphConditionalHandle loop, int limit, int frontier = 0);
        __global__ void fail_live(Sweep s);
        template <bool Warp, bool Packed = false> __global__ void __launch_bounds__(threads) route_ordinary(Sweep s);
        template <bool Extended> __global__ void __launch_bounds__(threads) wrapped(Sweep s, Visit* scratch);
        void set_state_enter(const State& state);
        void set_state_mask(const State& state);
        void set_state_roots_extended(const State& state);
        void set_state_roots_pair(const State& state);
        void set_state_roots_plain(const State& state);
        void set_state_rounds(const State& state);
        void set_state_route(const State& state);
        void set_state_wrapped_extended(const State& state);
        void set_state_wrapped_plain(const State& state);
    }  // namespace kernels
    __global__ void __launch_bounds__(128) route_masked(Sweep s);  // sweep_mask.cuh
    __global__ void __launch_bounds__(256) law_events(Sweep s);    // sweep_law.cuh
    __global__ void __launch_bounds__(128) law_items(Sweep s);     // sweep_law.cuh
    __global__ void __launch_bounds__(256) law_finish(Sweep s);    // sweep_law.cuh
}  // namespace bolt::resident::sweep
