#include "bolt/core/gpu_fast.hpp"
#include "bolt/core/solve_fast.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "response.hpp"

#ifdef BOLT_CUDA_SOLVE
#include <algorithm>
#include <bit>
#include <numeric>
#include <optional>
#include "bolt/unified/kept_arena.hpp"
#include <future>
#include <exception>
#include <omp.h>

#include "bolt/backend/solve/cuda_solver.hpp"
#include "bolt/backend/solve/solve_dump.hpp"
#include "async_setup.hpp"
#include "src/solve/loop/mixed_groups.cuh"
#include "operator_checks.hpp"
#endif

namespace bolt::gpu {

#ifdef BOLT_CUDA_SOLVE
    namespace {
        struct RawB {
            std::vector<cuda::RawBlock> sparse;
            std::unique_ptr<cuda::MixedGroupInput> mixed;
            int terms = 0;
        };
    }  // namespace
#endif
    namespace {
        bool on(const char* v) {
            return v != nullptr && std::strcmp(v, "0") != 0 && v[0] != '\0';
        }
        bool env_on(const char* name) {
            return on(std::getenv(name));
        }
    }  // namespace

    struct Context {
#ifdef BOLT_CUDA_SOLVE
        std::unique_ptr<cuda::Solver> solver;
        cuda::WireCsr wire_b, wire_h;
        std::unique_ptr<RawB> prepared_b;
        std::shared_ptr<cuda::StagedH> staged_h;
        std::future<std::shared_ptr<cuda::StagedH>> pending_h;
        std::vector<char> b_selection;
        std::future<std::unique_ptr<cuda::Solver>> pending_b;
        std::future<std::unique_ptr<cuda::Solver>> pending_target;
        std::unique_ptr<std::promise<std::shared_ptr<const DeviceRelation>>> pending_delta;
        bool flight_ready = false, seed_ready = false;
        std::vector<Colour> emit, boundary, lamp;
        bool has_boundary = false, has_lamp = false;
#endif
        // Whether the operators were tried and are held (false after a refusal or a failed upload).
        bool tried = false, held = false;
        // The coarse level held (its serial) and its rows (their serial); the basis held (its feedback).
        unsigned long coarse_serial = 0, coarse_rows_serial = 0;
        const response::Feedback* basis_of = nullptr;
        int basis_m = 0;
        long projection_inputs = 0;
        std::size_t ph_terms = 0;
    };

#ifdef BOLT_CUDA_SOLVE
    namespace {
        std::string dump_dir();
    }
#endif
    bool stage_h(Context& h, const AssembledScene& scene) {
#ifdef BOLT_CUDA_SOLVE
        if (!env_on("BOLT_GPU_STAGE_H") || !env_on("BOLT_GPU_RAW_CSR") || solve_fast("BOLT_GPU_SOLVE_EXACT") ||
            !stream_upload_enabled() || check_against_cpu() || !dump_dir().empty() || scene.numbering.entry_count < 1)
            return false;
        if (h.tried || h.staged_h || h.pending_h.valid())
            throw std::logic_error("H already bound");
        // H is made beside channels and kept; the operators wait for it.
        h.pending_h = std::async(std::launch::async, [&scene, wire = h.wire_h] {
            const auto& a = scene.handover;
            const auto& b = scene.table.G;
            return std::shared_ptr<cuda::StagedH>(
                cuda::stage_h(scene.numbering.entry_count, {a.rows, a.cols, a.vals}, {b.rows, b.cols, b.vals}, wire));
        });
        return true;
#else
        (void)h;
        (void)scene;
        return false;
#endif
    }

    std::shared_ptr<Context> make_context() {
        return std::make_shared<Context>();
    }

    cuda::Solver& bound_solver(Context& h) {
#ifdef BOLT_CUDA_SOLVE
        if (h.held)
            return *h.solver;
#else
        (void)h;
#endif
        throw std::logic_error("resident solve requires a prepared device context");
    }

    bool enabled() {
#ifdef BOLT_CUDA_SOLVE
        return on(gpu_setting("BOLT_GPU_SOLVE"));
#else
        return false;
#endif
    }

    bool inside_enabled() {
        return enabled() && on(solve_setting("BOLT_GPU_SOLVE_INSIDE")) && !env_on("BOLT_GPU_HALF");
    }

#ifdef BOLT_CUDA_SOLVE
    namespace {
        using Pending = std::future<std::unique_ptr<cuda::Solver>>;
        thread_local std::weak_ptr<Pending> frame_solver;

        std::unique_ptr<cuda::Solver> acquire_solver() {
            if (auto pending = frame_solver.lock(); pending && pending->valid()) {
                auto solver = pending->get();
                if (solver->current_device())
                    return solver;
                // A caller using a different device must create its own stream there.
            }
            return std::make_unique<cuda::Solver>();
        }
    }  // namespace
#endif

    std::shared_ptr<void> warm_frame() {
#ifdef BOLT_CUDA_SOLVE
        if (inside_enabled()) {
            auto pending = std::make_shared<Pending>(detail::async_setup([] {
                const auto t = std::chrono::steady_clock::now();
                auto solver = std::make_unique<cuda::Solver>();
                solver->preallocate_staging();
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                std::printf("GPU_WARM context_and_staging_ms=%.1f\n", ms);
                return solver;
            }));
            frame_solver = pending;
            return pending;
        }
#endif
        return {};
    }

    void ordered(Context& h, Product product, const std::vector<Colour>& x, std::vector<Colour>& y) {
#ifdef BOLT_CUDA_SOLVE
        if (!h.held || x.size() != static_cast<std::size_t>(h.solver->unknowns()))
            throw std::logic_error("ordered product without matching GPU operators");
        y.resize(x.size());
        h.solver->ordered(reinterpret_cast<const float*>(x.data()), reinterpret_cast<float*>(y.data()),
                          product == Product::Transport, product == Product::PrivateG);
#else
        (void)h;
        (void)product;
        (void)x;
        (void)y;
        throw std::logic_error("ordered product requires CUDA solve");
#endif
    }

    bool flight_chain() {
        return resident_post() && env_on("BOLT_GPU_FLIGHT_CHAIN") && !solve_fast("BOLT_GPU_SOLVE_EXACT") &&
               !check_against_cpu();
    }

    bool resident_post() {
        return inside_enabled() && on(solve_setting("BOLT_GPU_RESIDENT_POST"));
    }

    void prepare_flight(Context& h, const EntryNumbering& num, const EntryRelation& relation) {
#ifdef BOLT_CUDA_SOLVE
        if (h.flight_ready)
            return;
        static_assert(sizeof(RelationValue) == 20 && offsetof(RelationValue, in) == 0 &&
                      offsetof(RelationValue, out) == 4 && offsetof(RelationValue, weight) == 8);
        const auto begin = std::chrono::steady_clock::now();
        std::vector<char> incoming(num.unknown_count);
        for (const auto& cell : num.in_global)
            for (const int i : cell)
                incoming[i] = 1;
        h.solver->prepare_flight(incoming, relation.straight_out.data(), relation.straight_out.size(),
                                 relation.straight_inc.data(), relation.straight_inc.size());
        h.flight_ready = true;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        std::printf("GPU_POST straight_out=%zu straight_inc=%zu prepare_ms=%.2f\n", relation.straight_out.size(),
                    relation.straight_inc.size(), ms);
#else
        (void)h;
        (void)num;
        (void)relation;
#endif
    }

    bool reuse_flight_inputs(const Context& h, const SolveOptions& options) {
#ifdef BOLT_CUDA_SOLVE
        const auto same = [](const auto& saved, const auto* current) {
            return !current || (saved.size() == current->size() &&
                                !std::memcmp(saved.data(), current->data(), saved.size() * sizeof(Colour)));
        };
        return h.seed_ready && h.has_boundary == bool(options.first_boundary) &&
               h.has_lamp == bool(options.lamp_exit) && same(h.emit, options.emit) &&
               same(h.boundary, options.first_boundary) && same(h.lamp, options.lamp_exit);
#else
        (void)h;
        (void)options;
        return false;
#endif
    }

    bool flight(Context& h, const SolveOptions& options, const std::vector<Colour>& frontier,
                const std::vector<Colour>& send, int& rounds, std::vector<Colour>& incoming, std::vector<Colour>& input,
                std::vector<Colour>& exits, std::vector<Colour>& incident) {
#ifdef BOLT_CUDA_SOLVE
        const auto n = static_cast<std::size_t>(h.solver->unknowns());
        const bool reuse = frontier.empty() && send.empty() && h.seed_ready;
        if (!h.flight_ready || (!reuse && (frontier.size() != n || send.size() != n)) || !options.emit ||
            options.emit->size() != n || (options.first_in_delta && options.first_in_delta->size() != n) ||
            (options.first_out_delta && options.first_out_delta->size() != n))
            throw std::invalid_argument("cuda solve: flight input size");
        if (!reuse) {
            h.seed_ready = false;
            h.emit = *options.emit;
            h.has_boundary = options.first_boundary != nullptr;
            h.has_lamp = options.lamp_exit != nullptr;
            if (h.has_boundary)
                h.boundary = *options.first_boundary;
            if (h.has_lamp)
                h.lamp = *options.lamp_exit;
        }
        incoming.resize(n);
        input.resize(n);
        exits.resize(n);
        incident.resize(n);
        const auto src = [](const auto& v) { return reinterpret_cast<const float*>(v.data()); };
        const auto dst = [](auto& v) { return reinterpret_cast<float*>(v.data()); };
        const bool done = h.solver->flight(reuse ? nullptr : src(frontier), src(send), src(*options.emit),
                                           options.first_in_delta ? src(*options.first_in_delta) : nullptr,
                                           options.first_out_delta ? src(*options.first_out_delta) : nullptr,
                                           h.has_boundary, options.max_rounds, rounds, dst(incoming), dst(input),
                                           dst(exits), dst(incident), flight_chain());
        h.seed_ready = true;
        return done;
#else
        (void)h;
        (void)options;
        (void)frontier;
        (void)send;
        (void)rounds;
        (void)incoming;
        (void)input;
        (void)exits;
        (void)incident;
        throw std::logic_error("flight requires CUDA solve");
#endif
    }

    void begin_landing(Context& h) {
#ifdef BOLT_CUDA_SOLVE
        h.solver->begin_landing();
#else
        (void)h;
#endif
    }

    void read_landing(Context& h, std::vector<Colour>& y) {
#ifdef BOLT_CUDA_SOLVE
        y.resize(h.solver->unknowns());
        h.solver->read_landing(reinterpret_cast<float*>(y.data()));
#else
        (void)h;
        (void)y;
#endif
    }

    bool stream_upload_enabled() {
        return enabled() && on(solve_setting("BOLT_GPU_STREAM_UPLOAD")) && !env_on("BOLT_GPU_HALF");
    }

    bool check_against_cpu() {
        return enabled() && env_on("BOLT_GPU_SOLVE_CHECK");
    }

    void report_difference(const char* what, const std::vector<Colour>& a, const std::vector<Colour>& ref) {
        const bool same =
            a.size() == ref.size() && (a.empty() || !std::memcmp(a.data(), ref.data(), a.size() * sizeof(Colour)));
        std::printf("GPU_BITS %s equal=%d\n", what, int(same));
        double diff[3] = {0, 0, 0}, total[3] = {0, 0, 0}, worst = 0;
        std::size_t at = 0;
        for (std::size_t i = 0; i < a.size() && i < ref.size(); ++i) {
            for (int ch = 0; ch < 3; ++ch) {
                const double d = std::fabs(double(a[i][ch]) - double(ref[i][ch]));
                diff[ch] += d;
                total[ch] += std::fabs(double(ref[i][ch]));
                if (d > worst) {
                    worst = d;
                    at = i;
                }
            }
        }
        std::printf("GPU_CHECK %s n=%zu relL1 R=%.3e G=%.3e B=%.3e max_abs=%.3e at %zu\n", what, a.size(),
                    total[0] > 0 ? diff[0] / total[0] : diff[0], total[1] > 0 ? diff[1] / total[1] : diff[1],
                    total[2] > 0 ? diff[2] / total[2] : diff[2], worst, at);
    }

#ifndef BOLT_CUDA_SOLVE
    void stream_operators(Context&, const Operators&, const AssembledScene&, const EntryRelation*,
                          const std::function<const Transport&()>&, bool) {
    }
    void dark_mask(Context&, const std::vector<Colour>&, const std::vector<Colour>&, int, FieldSolution&) {
        throw std::logic_error("device dark mask requires CUDA");
    }
    bool apply(Context&, const Operators&, const AssembledScene&, const EntryRelation*, const Transport&,
               const std::vector<Colour>&, bool, std::vector<Colour>&) {
        return false;
    }
    bool standard(Context&, const Operators&, const AssembledScene&, const EntryRelation*, const Transport&,
                  const CoarseLevel*, const SolveOptions&, const std::vector<Colour>&, Real, FieldSolution&,
                  std::vector<Colour>&, int) {
        return false;
    }
    bool compressed(Context&, const Operators&, const AssembledScene&, const EntryRelation*, const Transport&,
                    const response::Feedback&, const SolveOptions&, const std::vector<Colour>&, Real, FieldSolution&,
                    std::vector<Colour>&, CompressedStats&) {
        return false;
    }
#else
    static_assert(sizeof(Real) == sizeof(float), "the GPU solve is single precision");
    static_assert(sizeof(Colour) == 3 * sizeof(float), "a colour is three floats");

    namespace {
        using Clock = std::chrono::steady_clock;
        double ms_since(Clock::time_point t) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        }

        bool taken(const Block& b, bool chosen) {
            if (b.from.kind == SetKind::PRODUCT || b.to.kind == SetKind::PRODUCT)
                return false;
            if (chosen && b.arrival == Arrival::KEPT && b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT)
                return false;
            return true;
        }

        bool can_flatten(const Operators& ops, const EntryRelation* relation, bool raw_groups = false) {
            const int cells = static_cast<int>(ops.parts.size());
            for (int c = 0; c < cells; ++c) {
                if (!ops.parts[c])
                    continue;
                const bool chosen = relation && relation->chosen(static_cast<std::size_t>(c));
                for (const Block& b : ops.parts[c]->blocks) {
                    if (!taken(b, chosen))
                        continue;
                    if (raw_groups && (b.format() == BlockFormat::DENSE || b.format() == BlockFormat::LOW_RANK))
                        continue;
                    if (b.format() != BlockFormat::SPARSE) {
                        std::printf("GPU_SOLVE refuse: cell %d holds a non-sparse block (format %d)\n", c,
                                    static_cast<int>(b.format()));
                        return false;
                    }
                    detail::check_sparse_triplets(std::get<SparseBlock>(b.payload), c);
                }
            }
            if (relation && relation->device_g && relation->col_in.empty()) {
                // A device-only publication: the raw upload reads the device view by target.
                const auto& g = *relation->device_g;
                if (g.unknowns != relation->unknowns || !g.by_target.start ||
                    (g.nnz && (!g.by_target.index || !g.by_target.rgb)))
                    throw std::invalid_argument("solve: inconsistent device relation columns");
            } else if (relation) {
                // Both the upload and the snapshot take their length from these offsets.
                detail::check_relation_offsets(relation->unknowns, relation->col_start, relation->col_in,
                                               relation->col_weight, "columns");
            }
            return true;
        }

        struct BlockRows {
            std::vector<std::int64_t> start;
            std::unique_ptr<int[]> cols;
            std::unique_ptr<float[]> vals;
        };

        // B = the cells' taken blocks by destination unknown, in block order (the chosen cells'
        // exits scaled). All taken blocks are SPARSE.
        void flatten_f(const Operators& ops, const AssembledScene& scene, const EntryRelation* relation, BlockRows& f) {
            const EntryNumbering& num = scene.numbering;
            const int n = num.unknown_count;
            const int cells = static_cast<int>(ops.parts.size());
            std::vector<std::int64_t> count(static_cast<std::size_t>(n) + 1, 0);
            auto dest = [&](int c, const SetId& to, int row) {
                return to.kind == SetKind::OUT ? num.out_global[c][row] : num.private_first[c][to.index] + row;
            };
            auto source = [&](int c, const SetId& from, int col) {
                return from.kind == SetKind::IN ? num.in_global[c][col] : num.private_first[c][from.index] + col;
            };
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < cells; ++c) {
                if (!ops.parts[c])
                    continue;
                const bool chosen = relation && relation->chosen(static_cast<std::size_t>(c));
                for (const Block& b : ops.parts[c]->blocks) {
                    if (!taken(b, chosen))
                        continue;
                    const SparseBlock& m = std::get<SparseBlock>(b.payload);
                    for (const int r : m.rows)
                        ++count[static_cast<std::size_t>(dest(c, b.to, r)) + 1];
                }
            }
            for (int i = 0; i < n; ++i)
                count[i + 1] += count[i];
            f.start = count;
            const std::size_t nnz = static_cast<std::size_t>(count[n]);
            // Every destination belongs to one cell. Its cursor writes each slot exactly once
            // in block and triplet order, so the fill can first-touch these pages in parallel.
            f.cols = std::make_unique_for_overwrite<int[]>(nnz);
            f.vals = std::make_unique_for_overwrite<float[]>(3 * nnz);
            std::vector<std::int64_t>& cursor = count;  // reused as the fill cursor
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < cells; ++c) {
                if (!ops.parts[c])
                    continue;
                const bool chosen = relation && relation->chosen(static_cast<std::size_t>(c));
                const bool scaled = chosen && !relation->exit_scale.empty();
                for (const Block& b : ops.parts[c]->blocks) {
                    if (!taken(b, chosen))
                        continue;
                    const SparseBlock& m = std::get<SparseBlock>(b.payload);
                    const bool exit = scaled && b.from.kind == SetKind::PRIVATE && b.to.kind == SetKind::OUT;
                    for (std::size_t k = 0; k < m.vals.size(); ++k) {
                        const int row = dest(c, b.to, m.rows[k]);
                        const std::size_t a = static_cast<std::size_t>(cursor[row]++);
                        f.cols[a] = source(c, b.from, m.cols[k]);
                        Colour w = m.vals[k];
                        if (exit)
                            w = relation->scale_of(row) * w;
                        f.vals[3 * a] = w.x;
                        f.vals[3 * a + 1] = w.y;
                        f.vals[3 * a + 2] = w.z;
                    }
                }
            }
        }

        // In place of a second, 16-byte copy of every B term, retain just its
        // ordinal in the destination row. The triplet ranges of different cells
        // are disjoint, as are the rows they contribute to. No atomics or sort.
        struct BlockPlan {
            const Operators& ops;
            const EntryNumbering& num;
            const EntryRelation* relation;
            std::vector<int> cell_start, start;
            std::unique_ptr<int[]> ordinal;

            int dest(int c, const SetId& to, int r) const {
                return to.kind == SetKind::OUT ? num.out_global[c][r] : num.private_first[c][to.index] + r;
            }

            BlockPlan(const Operators& o, const EntryNumbering& numbering, const EntryRelation* g)
                : ops(o), num(numbering), relation(g), cell_start(o.parts.size() + 1),
                  start(static_cast<std::size_t>(num.unknown_count) + 1) {
                const int cells = static_cast<int>(ops.parts.size());
                int nnz = 0;
                for (int c = 0; c < cells; ++c) {
                    const bool chosen = relation && relation->chosen(c);
                    if (ops.parts[c]) {
                        for (const Block& b : ops.parts[c]->blocks) {
                            if (!taken(b, chosen))
                                continue;
                            const auto terms = std::get<SparseBlock>(b.payload).rows.size();
                            if (terms > static_cast<std::size_t>(INT32_MAX - nnz))
                                throw std::runtime_error("cuda solve: B has over 2^31 terms");
                            nnz += static_cast<int>(terms);
                        }
                    }
                    cell_start[c + 1] = nnz;
                }
                ordinal = std::make_unique_for_overwrite<int[]>(nnz);
                // Transport and the dark graph also have OpenMP teams here.
                const int threads = std::min(4, omp_get_max_threads());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) if (nnz > 65536)
                for (int c = 0; c < cells; ++c) {
                    if (!ops.parts[c])
                        continue;
                    const bool chosen = relation && relation->chosen(c);
                    int i = cell_start[c];
                    for (const Block& b : ops.parts[c]->blocks) {
                        if (!taken(b, chosen))
                            continue;
                        for (int r : std::get<SparseBlock>(b.payload).rows)
                            ordinal[i++] = start[dest(c, b.to, r) + 1]++;
                    }
                }
                for (int i = 0; i < num.unknown_count; ++i)
                    start[i + 1] += start[i];
            }

            // Independent ranges, even if two threads cut the same row or block.
            void pack(int begin, int end, const int* merged, cuda::IndexedTerm* dst) const {
                int c = static_cast<int>(std::upper_bound(cell_start.begin(), cell_start.end(), begin) -
                                         cell_start.begin() - 1);
                for (; cell_start[c] < end; ++c) {
                    if (!ops.parts[c])
                        continue;
                    const bool chosen = relation && relation->chosen(c);
                    const bool scaled = chosen && !relation->exit_scale.empty();
                    int base = cell_start[c];
                    for (const Block& b : ops.parts[c]->blocks) {
                        if (!taken(b, chosen))
                            continue;
                        const SparseBlock& m = std::get<SparseBlock>(b.payload);
                        const int next = base + static_cast<int>(m.rows.size());
                        const bool exit = scaled && b.from.kind == SetKind::PRIVATE && b.to.kind == SetKind::OUT;
                        for (int i = std::max(begin, base); i < std::min(end, next); ++i) {
                            const int k = i - base;
                            const int row = dest(c, b.to, m.rows[k]);
                            const int col = b.from.kind == SetKind::IN ? num.in_global[c][m.cols[k]]
                                                                       : num.private_first[c][b.from.index] + m.cols[k];
                            Colour w = m.vals[k];
                            if (exit)
                                w = relation->scale_of(row) * w;
                            dst[i - begin] = {w.x, w.y, w.z, col, merged[row] + ordinal[i]};
                        }
                        if (next >= end)
                            return;
                        base = next;
                    }
                }
            }
        };

        cuda::HostCsr scalar_csr(const SparseRows& h) {
            cuda::HostCsr out;
            out.rows = h.rows();
            out.start.assign(h.start.begin(), h.start.end());
            out.cols = h.cols;
            out.vals.assign(h.vals.begin(), h.vals.end());
            return out;
        }

        // BOLT_GPU_DUMP=DIR: the snapshot's folder (empty: none).
        std::string dump_dir() {
            const char* d = std::getenv("BOLT_GPU_DUMP");
            return d ? std::string(d) : std::string();
        }
        int& dump_calls() {
            static int k = 0;
            return k;
        }

        // Reuse OpenMP workers across chunks. The CUDA library can also run standalone
        // (e.g. solve_replay), without linking an OpenMP runtime.
        void pack_parallel(int parts, const std::function<void(int)>& pack) {
            const int threads = std::min(parts, omp_get_max_threads());
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int p = 0; p < parts; ++p)
                pack(p);
        }

        struct ExitData {
            std::vector<int> offsets;
            std::vector<cuda::ExitTerm> terms;
        };
        void dump_operators(const ExitData& exits, int n, const cuda::RelationView& f, const cuda::RelationView& g,
                            const SparseRows& H) {
            dump::Writer w(dump_dir() + "/operators.bin");
            w.scalar("n", n);
            w.csr("B", f);
            w.csr("G", g);
            // Keep the replay format (int64 starts), borrowing the original columns and weights.
            w.scalar("H.rows", H.rows());
            w.put("H.start", std::vector<std::int64_t>(H.start.begin(), H.start.end()));
            w.put("H.cols", H.cols);
            w.put("H.vals", H.vals);
            if (!exits.terms.empty()) {
                w.put("exit.start", exits.offsets);
                w.put("exit.terms", exits.terms);
            }
        }

        // Retain unscaled weights only for private exit blocks. The main CSR
        // stays compatible with the flight product and with legacy snapshots.
        ExitData exact_exits(cuda::Solver& solver, const Operators& ops, const EntryNumbering& num,
                             const EntryRelation* relation) {
            if (!solve_fast("BOLT_GPU_SOLVE_EXACT") || !relation || relation->exit_scale.empty())
                return {};
            std::vector<int> offsets(size_t(num.unknown_count) + 1);
            auto scaled = [](const Block& b) { return b.from.kind == SetKind::PRIVATE && b.to.kind == SetKind::OUT; };
            for (size_t c = 0; c < ops.parts.size(); ++c) {
                if (!ops.parts[c] || !relation->chosen(c))
                    continue;
                for (const auto& b : ops.parts[c]->blocks)
                    if (taken(b, true) && scaled(b))
                        for (int r : std::get<SparseBlock>(b.payload).rows)
                            ++offsets[num.out_global[c][r] + 1];
            }
            for (int i = 0; i < num.unknown_count; ++i)
                offsets[i + 1] += offsets[i];
            if (!offsets.back())
                return {};
            std::vector<cuda::ExitTerm> terms(offsets.back());
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < int(ops.parts.size()); ++c) {
                if (!ops.parts[c] || !relation->chosen(c))
                    continue;
                const auto& out = num.out_global[c];
                std::vector<int> ordinal(out.size()), used(out.size());
                for (const auto& b : ops.parts[c]->blocks) {
                    if (!taken(b, true) || b.to.kind != SetKind::OUT)
                        continue;
                    const auto& m = std::get<SparseBlock>(b.payload);
                    if (!scaled(b)) {
                        for (int r : m.rows)
                            ++ordinal[r];
                        continue;
                    }
                    std::vector<int> prev(out.size(), -1);
                    for (size_t k = 0; k < m.rows.size(); ++k) {
                        const int r = m.rows[k], row = out[r], a = offsets[row] + used[r]++;
                        const auto w = m.vals[k];
                        if (prev[r] >= 0)
                            terms[prev[r]].last = 0;
                        prev[r] = a;
                        terms[a] = {ordinal[r]++, 1, w.x, w.y, w.z, relation->scale_of(row)};
                    }
                }
            }
            solver.set_exits(offsets, terms);
            std::printf("GPU_EXITS terms=%zu\n", terms.size());
            if (dump_dir().empty())
                return {};
            return {std::move(offsets), std::move(terms)};
        }

        // Upload once per frame. B and G share a single packed row layout.
        bool hold_operators(Context& h, const Operators& ops, const AssembledScene& scene,
                            const EntryRelation* relation, const Transport& transport) {
            if (h.tried) {
                return h.held;
            }
            h.tried = true;
            if (transport.mode.format != BlockFormat::SPARSE) {
                std::printf("GPU_SOLVE refuse: transport is not sparse\n");
                return false;
            }
            if (!can_flatten(ops, relation))
                return false;
            const auto t = Clock::now();
            const int n = scene.numbering.unknown_count;
            // The first Solver creation includes CUDA context startup. Build B and pack H
            // during that wait, keeping all CUDA calls on the thread that selected the device.
            double ms_b = 0;
            auto make_b = [&ops, &scene, relation, &ms_b]() {
                const auto begin = Clock::now();
                BlockRows b;
                flatten_f(ops, scene, relation, b);
                ms_b = ms_since(begin);
                return b;
            };
            auto blocks = detail::async_setup(make_b);
            const SparseRows& H = transport.H;
            double ms_pack = 0;
            auto pack_h = [&H, &ms_pack]() {
                const auto begin = Clock::now();
                cuda::PackedScalar packed(H.start, H.cols, H.vals);
                ms_pack = ms_since(begin);
                return packed;
            };
            std::future<cuda::PackedScalar> pending;
            if (H.vals.size() > 65536)
                pending = detail::async_setup(pack_h);
            const auto init = Clock::now();
            auto solver = acquire_solver();
            const double ms_init = ms_since(init);
            auto b = blocks.get();
            const cuda::RelationView f{n, std::move(b.start), b.cols.get(), b.vals.get()};
            const double ms_flatten = ms_since(t);
            cuda::RelationView g;
            if (relation) {
                g.rows = relation->unknowns;
                g.start.assign(relation->col_start.begin(), relation->col_start.end());
                g.cols = relation->col_in.data();
                g.vals = reinterpret_cast<const float*>(relation->col_weight.data());
            }
            ExitData exits;
            double ms_upload = 0, ms_wait = 0;
            {
                const auto wait = Clock::now();
                const auto packed = pending.valid() ? pending.get() : pack_h();
                ms_wait = ms_since(wait);
                solver->upload_merged(n, f, g, packed, &ms_upload, pack_parallel);
                exits = exact_exits(*solver, ops, scene.numbering, relation);
            }
            if (!dump_dir().empty())
                dump_operators(exits, n, f, g, H);
            std::printf("GPU_PREP cuda_init_ms=%.1f B_ms=%.1f\n", ms_init, ms_b);
            std::printf("GPU_SOLVE operators n=%d B_nnz=%lld G_nnz=%zu H_nnz=%zu flatten_ms=%.1f upload_ms=%.1f "
                        "total_ms=%.1f H_pack_ms=%.1f H_wait_ms=%.1f\n",
                        n, static_cast<long long>(f.start[n]), relation ? relation->col_in.size() : std::size_t{0},
                        H.vals.size(), ms_flatten, ms_upload, ms_since(t), ms_pack, ms_wait);
            h.solver = std::move(solver);
            h.held = true;
            return true;
        }

        void coarse_solve(void* context, int ch, float* r, int nc) {
            const CoarseLevel* c = static_cast<const CoarseLevel*>(context);
            std::vector<Real> b(r, r + nc);
            c->solve_channel(ch, b);
            std::memcpy(r, b.data(), static_cast<std::size_t>(nc) * sizeof(float));
        }

        // The coarse level on the device: nothing when this level is held, its shares and factors
        // alone when its rows are.
        void hold_coarse(Context& h, const CoarseLevel& c) {
            if (h.coarse_serial == c.serial() && dump_dir().empty()) {
                return;
            }
            const bool rows_held = h.coarse_rows_serial == c.rows_serial();
            cuda::HostCoarse hc;
            if (!rows_held || !dump_dir().empty()) {
                hc.rt = scalar_csr(c.rt_rows());
                hc.rt.vals.resize(3 * c.rt_values().size());
                std::memcpy(hc.rt.vals.data(), c.rt_values().data(), hc.rt.vals.size() * sizeof(float));
                hc.group_start.push_back(0);
                for (const auto& g : c.groups()) {
                    hc.group_members.insert(hc.group_members.end(), g.begin(), g.end());
                    hc.group_start.push_back(static_cast<int>(hc.group_members.size()));
                }
            }
            hc.share.assign(c.shares().begin(), c.shares().end());
            // Exact live calls use the host factors in place. A replay has no
            // callback, so its snapshot still needs the factors and permutation.
            if (!std::getenv("BOLT_GPU_COARSE_HOST") && (!solve_fast("BOLT_GPU_SOLVE_EXACT") || !dump_dir().empty())) {
                const int nc = c.unknowns();
                for (int ch = 0; ch < 3; ++ch) {
                    hc.lu[ch].assign(c.lu(ch).begin(), c.lu(ch).end());
                    // The interchanges applied in order to the identity: b'[k] = b[perm[k]].
                    std::vector<int> perm(static_cast<std::size_t>(nc));
                    for (int k = 0; k < nc; ++k)
                        perm[k] = k;
                    for (int k = 0; k < nc; ++k)
                        std::swap(perm[k], perm[c.pivots(ch)[k]]);
                    hc.perm[ch] = std::move(perm);
                }
            }
            if (!dump_dir().empty()) {
                dump::Writer w(dump_dir() + "/coarse_" + std::to_string(dump_calls()) + ".bin");
                w.csr("RT", hc.rt);
                w.put("group_start", hc.group_start);
                w.put("group_members", hc.group_members);
                w.put("share", hc.share);
                for (int ch = 0; ch < 3; ++ch) {
                    w.put("lu" + std::to_string(ch), hc.lu[ch]);
                    w.put("perm" + std::to_string(ch), hc.perm[ch]);
                }
            }
            if (rows_held) {
                hc.rt = cuda::HostCsr{};
                hc.group_start.clear();
                hc.group_members.clear();
            }
            double ms = 0;
            // Not held while the upload is under way (a failed one leaves nothing held).
            h.coarse_serial = 0;
            h.solver->upload_coarse(hc, &ms);
            h.coarse_serial = c.serial();
            h.coarse_rows_serial = c.rows_serial();
            std::printf("GPU_SOLVE coarse nc=%d RT_nnz=%zu rows %s upload_ms=%.1f\n", c.unknowns(),
                        c.rt_rows().cols.size(), rows_held ? "held" : "uploaded", ms);
        }

        void throw_status(const cuda::LoopStats& st, const char* who) {
            if (st.status == 2) {
                throw std::runtime_error(std::string(who) + ": nonfinite iterate at round " +
                                         std::to_string(st.failed_round));
            }
            if (st.status == 1) {
                throw std::runtime_error(std::string(who) + ": not converged in " + std::to_string(st.rounds) +
                                         " rounds (the last round changed the solution by " +
                                         std::to_string(st.last_change) + ")");
            }
        }
    }  // namespace

    namespace {
        RawB raw_blocks(const Operators& ops, const AssembledScene& scene, const std::vector<char>* selected) {
            const auto& num = scene.numbering;
            RawB result;
            struct GroupBuilder {
                cuda::MixedGroupInput mixed;
                std::vector<cuda::DenseGroupDesc> out_dense;
                std::vector<cuda::LowRankGroupDesc> out_factors;
                std::vector<cuda::MixedRowRef> supplied_refs;
            };
            std::optional<GroupBuilder> groups;
            const auto append_rgb = [](auto& to, const auto& from) {
                for (const auto& rgb : from)
                    to.push_back({rgb.x, rgb.y, rgb.z});
            };
            for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                if (!ops.parts[c])
                    continue;
                const bool chosen = selected && c < selected->size() && (*selected)[c];
                for (const auto& b : ops.parts[c]->blocks) {
                    if (!taken(b, chosen))
                        continue;
                    const bool out = b.to.kind == SetKind::OUT, in = b.from.kind == SetKind::IN;
                    const int row_base = out ? 0 : num.private_first[c][b.to.index];
                    const int col_base = in ? 0 : num.private_first[c][b.from.index];
                    const bool scale = chosen && out && b.from.kind == SetKind::PRIVATE;
                    if (b.format() != BlockFormat::SPARSE) {
                        if (!groups)
                            groups.emplace();
                        auto& [mixed, out_dense, out_factors, supplied_refs] = *groups;
                        const auto map_group = [&](const auto& group, auto& desc) {
                            desc.rows = int(group.rows.size());
                            desc.cols = int(group.cols.size());
                            desc.row_offset = int(mixed.row_ids.size());
                            desc.col_offset = int(mixed.col_ids.size());
                            desc.partial_base = int(supplied_refs.size());
                            for (const int row : group.rows) {
                                mixed.row_ids.push_back(out ? num.out_global[c][row] : row_base + row);
                                supplied_refs.push_back({int(supplied_refs.size()), scale});
                            }
                            for (const int col : group.cols)
                                mixed.col_ids.push_back(in ? num.in_global[c][col] : col_base + col);
                        };
                        const auto add_dense = [&](const DenseGroup& group) {
                            if (group.rows.empty())
                                return;
                            cuda::DenseGroupDesc desc;
                            map_group(group, desc);
                            desc.coeff_offset = mixed.dense_rgb.size();
                            append_rgb(mixed.dense_rgb, group.values);
                            (out ? out_dense : mixed.dense).push_back(desc);
                        };
                        if (const auto* dense = std::get_if<DenseBlock>(&b.payload)) {
                            for (const auto& group : dense->groups)
                                add_dense(group);
                            continue;
                        }
                        if (const auto* factor = std::get_if<LowRankBlock>(&b.payload)) {
                            for (const auto& group : factor->groups) {
                                if (group.rows.empty())
                                    continue;
                                cuda::LowRankGroupDesc desc;
                                map_group(group, desc);
                                desc.rank = group.rank;
                                desc.left_offset = mixed.left_rgb.size();
                                desc.right_offset = mixed.right_rgb.size();
                                append_rgb(mixed.left_rgb, group.left);
                                append_rgb(mixed.right_rgb, group.right);
                                (out ? out_factors : mixed.factors).push_back(desc);
                            }
                            for (const auto& group : factor->dense)
                                add_dense(group);
                            continue;
                        }
                        throw std::logic_error("raw B cannot bind apply blocks");
                    }
                    const auto& m = std::get<SparseBlock>(b.payload);
                    detail::check_sparse_triplets(m, c);
                    if (m.rows.empty())
                        continue;
                    if (m.rows.size() > static_cast<std::size_t>(INT32_MAX - result.terms))
                        throw std::runtime_error("cuda solve: too many B terms");
                    result.sparse.push_back({static_cast<int>(m.rows.size()), m.rows.data(), m.cols.data(),
                                             reinterpret_cast<const float*>(m.vals.data()),
                                             out ? &num.out_global[c] : nullptr, in ? &num.in_global[c] : nullptr,
                                             row_base, col_base, scale});
                    result.terms += static_cast<int>(m.rows.size());
                }
            }
            if (groups && !groups->supplied_refs.empty()) {
                auto& [mixed, out_dense, out_factors, supplied_refs] = *groups;
                mixed.private_dense = int(mixed.dense.size());
                mixed.private_factors = int(mixed.factors.size());
                mixed.dense.insert(mixed.dense.end(), out_dense.begin(), out_dense.end());
                mixed.factors.insert(mixed.factors.end(), out_factors.begin(), out_factors.end());
                mixed.row_start.resize(size_t(num.unknown_count) + 1);
                for (const int row : mixed.row_ids)
                    ++mixed.row_start[row + 1];
                std::partial_sum(mixed.row_start.begin(), mixed.row_start.end(), mixed.row_start.begin());
                auto next = mixed.row_start;
                mixed.refs.resize(supplied_refs.size());
                for (const auto& ref : supplied_refs)
                    mixed.refs[next[mixed.row_ids[ref.partial]]++] = ref;
                result.mixed = std::make_unique<cuda::MixedGroupInput>(std::move(mixed));
            }
            return result;
        }
    }  // namespace

    namespace {
        // A CSR made by a counting sort over the team: the terms (0..total, in the order of the serial loop) in as many contiguous chunks as there are
        // threads, a histogram a chunk, and each chunk's place in a row after the chunks before it. A row's terms stay in the serial order: the same bytes as
        // the loop of one thread, which was 0.28 s of the card's second for 5 M terms. visit(lo, hi, f) calls f(row, extra...) for the terms lo..hi-1 in order.
        template <class Visit, class Place>
        void csr_by_team(int* starts, int n, std::size_t total, Visit visit, Place place) {
            const int threads = int(std::clamp<std::size_t>(total / 100000, 1, std::size_t(std::min(16, omp_get_max_threads()))));
            std::vector<std::vector<int>> hist(threads);
            std::exception_ptr error;
            auto guarded = [&](auto&& body) {
                try {
                    body();
                } catch (...) {
#pragma omp critical(csr_by_team_error)
                    if (!error)
                        error = std::current_exception();
                }
            };
            auto lo_of = [&](int t) { return total * std::size_t(t) / std::size_t(threads); };
#pragma omp parallel for num_threads(threads) schedule(static, 1)
            for (int t = 0; t < threads; ++t) {
                hist[t].assign(std::size_t(n), 0);
                guarded([&] { visit(lo_of(t), lo_of(t + 1), [&](int row, auto&&...) { ++hist[t][row]; }); });
            }
            if (error)
                std::rethrow_exception(error);
            std::vector<int> per_row_sum(static_cast<std::size_t>(n), 0);
#pragma omp parallel for schedule(static)
            for (int r = 0; r < n; ++r) {
                int run = 0;
                for (int t = 0; t < threads; ++t) {
                    const int c = hist[t][r];
                    hist[t][r] = run;
                    run += c;
                }
                per_row_sum[r] = run;
            }
            starts[0] = 0;
            for (int r = 0; r < n; ++r)
                starts[r + 1] = starts[r] + per_row_sum[r];
#pragma omp parallel for schedule(static)
            for (int r = 0; r < n; ++r)
                for (int t = 0; t < threads; ++t)
                    hist[t][r] += starts[r];
#pragma omp parallel for num_threads(threads) schedule(static, 1)
            for (int t = 0; t < threads; ++t)
                guarded([&] {
                    visit(lo_of(t), lo_of(t + 1), [&](int row, auto&&... payload) { place(hist[t][row]++, payload...); });
                });
            if (error)
                std::rethrow_exception(error);
        }
    }  // namespace

    void prepare_operators(Context& h, SceneImage& image, const Operators& ops, const AssembledScene& scene,
                           const std::vector<char>& chosen) {
#ifdef __FLT16_MANT_DIG__
        const auto* pack = std::getenv("BOLT_GPU_ROUND_PACK");
        if (!pack || std::strcmp(pack, "6") || !env_on("BOLT_GPU_RAW_CSR") || !env_on("BOLT_GPU_STAGE_B") ||
            !env_on("BOLT_GPU_STAGE_H") || solve_fast("BOLT_GPU_SOLVE_EXACT"))
            return;
        const int n = scene.numbering.unknown_count, entries = scene.numbering.entry_count;
        if (n <= 0 || n > (1 << 20) || entries <= 0 || entries > (1 << 19))
            return;
        const auto half = [](float x) { return std::bit_cast<unsigned short>(static_cast<_Float16>(x)); };
        auto raw = raw_blocks(ops, scene, &chosen);
        const int bn = raw.terms;
        const auto& a = scene.handover;
        const auto& b = scene.table.G;
        const size_t hn = a.cols.size() + b.cols.size();
        if (hn > INT32_MAX || (!bn && !raw.mixed) || !hn)
            return;
        auto blocks = std::move(raw.sparse);
        if (raw.mixed)
            h.prepared_b = std::make_unique<RawB>(RawB{blocks, std::move(raw.mixed), bn});
        const size_t bbytes = (n + 1) * sizeof(int) + bn * sizeof(cuda::WireRgb);
        const size_t hbytes = (entries + 1) * sizeof(int) + hn * sizeof(unsigned);
        size_t maps = 0;
        for (const auto& block : blocks)
            maps += sizeof(int) * ((block.out ? block.out->size() : 0) + (block.in ? block.in->size() : 0));
        std::printf("OPERATOR_WIRE b_raw=%zu h_raw=%zu b_bytes=%zu h_bytes=%zu\n", bn * size_t(20) + maps, hn * 12,
                    bbytes, hbytes);
        if (bn)
            image.reserve_host(bbytes, [&h, half, n, bbytes, blocks = std::move(blocks)](char* data) {
                auto* starts = reinterpret_cast<int*>(data);
                auto* terms = reinterpret_cast<cuda::WireRgb*>(starts + n + 1);
                auto row = [](const auto& m, int i) { return m.out ? m.out->at(m.rows[i]) : m.row_base + m.rows[i]; };
                std::vector<std::size_t> first(blocks.size() + 1, 0);
                for (std::size_t b = 0; b < blocks.size(); ++b)
                    first[b + 1] = first[b] + std::size_t(blocks[b].size);
                auto visit = [&](std::size_t lo, std::size_t hi, auto&& f) {
                    std::size_t b = std::size_t(std::upper_bound(first.begin(), first.end(), lo) - first.begin()) - 1;
                    for (std::size_t k = lo; k < hi; ++k) {
                        while (k >= first[b + 1])
                            ++b;
                        const auto& m = blocks[b];
                        const int i = int(k - first[b]);
                        f(row(m, i), m, i);
                    }
                };
                csr_by_team(starts, n, first.back(), visit, [&](int at, const auto& m, int i) {
                    const int col = m.in ? m.in->at(m.cols[i]) : m.col_base + m.cols[i];
                    const unsigned code = m.scale ? ~unsigned(col) : unsigned(col);
                    const auto* rgb = m.rgb + 3 * size_t(i);
                    terms[at] = {half(rgb[0]), half(rgb[1]), half(rgb[2]), static_cast<unsigned short>(code),
                                 static_cast<unsigned short>(code >> 16)};
                });
                h.wire_b = {data, bbytes};
            }, 1);
        image.reserve_host(hbytes, [&h, &a, &b, half, entries, hbytes](char* data) {
            auto* starts = reinterpret_cast<int*>(data);
            auto* terms = reinterpret_cast<unsigned*>(starts + entries + 1);
            for (const auto* m : {&a, &b})
                if (m->rows.size() != m->cols.size() || m->vals.size() != m->rows.size())
                    throw std::logic_error("H triplet shape");
            const std::size_t na = a.rows.size(), total = na + b.rows.size();
            auto visit = [&](std::size_t lo, std::size_t hi, auto&& f) {
                for (std::size_t k = lo; k < hi; ++k) {
                    const auto& m = k < na ? a : b;
                    const std::size_t j = k < na ? k : k - na;
                    const int row = m.rows[j], col = m.cols[j];
                    const float value = m.vals[j];
                    if (unsigned(row) >= unsigned(entries) || unsigned(col) >= (1u << 19) || !(value >= 0))
                        throw std::logic_error("invalid compact H term");
                    f(row, col, value);
                }
            };
            csr_by_team(starts, entries, total, visit,
                        [&](int at, int col, float value) { terms[at] = (unsigned(col) << 13) | ((half(value) + 4) >> 3); });
            h.wire_h = {data, hbytes};
        }, 2);
#endif
    }

    void stage_b(Context& h, const Operators& ops, const AssembledScene& scene, const std::vector<char>& chosen) {
        if (!env_on("BOLT_GPU_STAGE_B"))
            return;
        if (h.tried || h.pending_b.valid() || !env_on("BOLT_GPU_RAW_CSR") || solve_fast("BOLT_GPU_SOLVE_EXACT") ||
            !dump_dir().empty() || check_against_cpu())
            throw std::logic_error("B staging requires raw CSR");
        h.b_selection = chosen;
        h.pending_b = std::async(
            std::launch::async, [selected = chosen, &ops, &scene, wire = h.wire_b, prepared = std::move(h.prepared_b)] {
                const auto begin = Clock::now();
                auto solver = std::make_unique<cuda::Solver>();
                const auto local = prepared ? RawB{} : raw_blocks(ops, scene, &selected);
                const auto& b = prepared ? *prepared : local;
                const double metadata = ms_since(begin);
                solver->stage_b(scene.numbering.unknown_count, b.terms, b.sparse, wire, b.mixed.get());
                std::printf("STAGED_B terms=%d blocks=%zu metadata_ms=%.3f total_ms=%.3f\n", b.terms, b.sparse.size(),
                            metadata, ms_since(begin));
                return solver;
            });
    }

    void stage_target(Context& h, std::shared_ptr<const DeviceRelation> relation, const std::vector<char>& by_lines) {
        if (h.pending_delta) {
            h.pending_delta->set_value(std::move(relation));
            h.pending_delta.reset();
            return;
        }
        if (!h.pending_b.valid() || !h.pending_h.valid() || h.b_selection != by_lines)
            return;
        std::future<std::shared_ptr<const DeviceRelation>> delta;
        if (relation->target_provisional) {
            h.pending_delta = std::make_unique<std::promise<std::shared_ptr<const DeviceRelation>>>();
            delta = h.pending_delta->get_future();
        }
        h.pending_target =
            std::async(std::launch::async, [g = std::move(relation), b = std::move(h.pending_b),
                                            transport = std::move(h.pending_h), delta = std::move(delta)]() mutable {
                auto solver = b.get();
                auto staged = transport.get();
                solver->upload_target(*g, *staged);
                if (delta.valid())
                    solver->commit_target(*delta.get());
                return solver;
            });
    }

    void stream_operators(Context& h, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                          const std::function<const Transport&()>& get_transport, bool mixed_field) {
        if (h.tried)
            return;
        h.tried = true;
        if (h.pending_target.valid()) {
            h.solver = h.pending_target.get();
            h.held = true;
            return;
        }
        const int n = scene.numbering.unknown_count;
        if (relation && relation->unknowns != n)
            throw std::invalid_argument("cuda solve: relation size does not match the unknowns");
        const auto validation = Clock::now();
        if (h.pending_b.valid() && (!relation || h.b_selection != relation->by_lines))
            throw std::logic_error("staged cells differ from kept publication");
        const bool raw = env_on("BOLT_GPU_RAW_CSR") && !solve_fast("BOLT_GPU_SOLVE_EXACT") && dump_dir().empty() &&
                         !check_against_cpu();
        if (!can_flatten(ops, relation, raw && mixed_field))
            return;
        const auto t = Clock::now();
        if (raw) {
            const bool staged_b = h.pending_b.valid();
            auto solver = h.pending_b.valid() ? h.pending_b.get() : acquire_solver();
            if (!solver->current_device())
                throw std::logic_error("B staged on another CUDA device");
            const auto b = staged_b ? RawB{} : raw_blocks(ops, scene, relation ? &relation->by_lines : nullptr);
            const double setup = ms_since(t);
            std::printf("RAW_BIND validation_ms=%.3f metadata_wait_ms=%.3f device_g=%d\n", ms_since(validation) - setup,
                        setup, int(relation && relation->device_g));
            if (!staged_b && b.mixed)
                solver->stage_b(n, b.terms, b.sparse, {}, b.mixed.get());
            const int bn = staged_b ? solver->staged_b_terms() : b.terms;
            solver->upload_raw(
                n, bn, b.sparse, relation ? &relation->exit_scale : nullptr,
                relation && !relation->device_g ? relation->col_start.data() : nullptr,
                relation ? relation->col_in.data() : nullptr,
                relation ? reinterpret_cast<const float*>(relation->col_weight.data()) : nullptr,
                relation ? relation->device_g.get() : nullptr,
                [&] {
                    const auto& H = get_transport().H;
                    return cuda::ScalarView{H.start, H.cols, H.vals};
                },
                (h.pending_h.valid() ? (h.staged_h = h.pending_h.get()) : h.staged_h).get());
            std::printf("GPU_SOLVE operators raw=1 n=%d B_nnz=%d G_nnz=%zu blocks=%zu metadata_ms=%.2f total_ms=%.2f\n",
                        n, bn,
                        relation && relation->device_g             ? size_t(relation->device_g->nnz)
                        : relation && !relation->col_start.empty() ? size_t(relation->col_start.back())
                                                                   : std::size_t{0},
                        b.sparse.size(), setup, ms_since(t));
            h.solver = std::move(solver);
            h.held = true;
            return;
        }
        double ms_b = 0;
        auto pending = detail::async_setup([&] {
            const auto begin = Clock::now();
            BlockPlan plan(ops, scene.numbering, relation);
            ms_b = ms_since(begin);
            return plan;
        });
        const auto init = Clock::now();
        auto solver = acquire_solver();
        const double ms_init = ms_since(init);
        auto plan = pending.get();
        const double ms_flatten = ms_since(t);
        const auto upload = Clock::now();
        const SparseRows* H = nullptr;
        const cuda::StreamInput input{
            plan.start,
            relation ? relation->col_start.data() : nullptr,
            relation ? relation->col_in.data() : nullptr,
            relation ? reinterpret_cast<const float*>(relation->col_weight.data()) : nullptr,
            [&](int begin, int end, const int* merged, cuda::IndexedTerm* dst) { plan.pack(begin, end, merged, dst); },
            scene.handover.vals.size() + scene.table.G.vals.size(),
            [&] {
                H = &get_transport().H;
                return cuda::ScalarView{H->start, H->cols, H->vals};
            }};
        const auto stats = solver->upload_streamed(input, pack_parallel);
        auto exits = exact_exits(*solver, ops, scene.numbering, relation);
        const double ms_upload = ms_since(upload);
        plan.ordinal.reset();
        if (!dump_dir().empty() || (inside_enabled() && check_against_cpu())) {
            // Build the reference CSR only for capture or verification. Check device
            // bytes against it before publishing the same replay representation.
            BlockRows b;
            flatten_f(ops, scene, relation, b);
            const cuda::RelationView f{n, std::move(b.start), b.cols.get(), b.vals.get()};
            cuda::RelationView g;
            if (relation) {
                g.rows = n;
                g.start.assign(relation->col_start.begin(), relation->col_start.end());
                g.cols = input.g_cols;
                g.vals = input.g_vals;
            }
            solver->check_streamed(f, g, {H->start, H->cols, H->vals});
            if (!dump_dir().empty())
                dump_operators(exits, n, f, g, *H);
        }
        std::printf("GPU_PREP cuda_init_ms=%.1f B_ms=%.1f\n", ms_init, ms_b);
        std::printf("GPU_SOLVE operators n=%d B_nnz=%d G_nnz=%zu H_nnz=%zu flatten_ms=%.1f upload_ms=%.1f "
                    "total_ms=%.1f H_pack_ms=%.1f H_wait_ms=%.1f stream_slots=%d pin_bytes=%zu chunks=%zu "
                    "alloc_ms=%.1f pin_ms=%.1f B_pack_ms=%.1f G_pack_ms=%.1f slot_wait_ms=%.1f "
                    "submit_ms=%.1f drain_ms=%.1f bins_ms=%.1f\n",
                    n, plan.start.back(), relation ? relation->col_in.size() : std::size_t{0}, H->vals.size(),
                    ms_flatten, ms_upload, ms_since(t), stats.pack_h, stats.wait_h, stats.slots, stats.pin_bytes,
                    stats.chunks, stats.alloc, stats.pin, stats.pack_b, stats.pack_g, stats.wait_slot, stats.submit,
                    stats.drain, stats.bins);
        h.solver = std::move(solver);
        h.held = true;
    }

    // Replay the first unequal component on the host, varying just the lane
    // grouping and contraction. Each comparison starts with identical inputs.
    static void trace_product(const char* name, const Operators& ops, const AssembledScene& scene,
                              const EntryRelation* rel, const SparseRows* h, const std::vector<Colour>& x,
                              const std::vector<Colour>& cpu, const std::vector<Colour>& device) {
        for (size_t i = 0; i < x.size(); ++i)
            for (int ch = 0; ch < 3; ++ch) {
                if (cpu[i][ch] == device[i][ch])
                    continue;
                std::vector<std::pair<float, float>> terms;
                if (h) {
                    if (i < size_t(h->rows()))
                        for (int k = h->start[i]; k < h->start[i + 1]; ++k)
                            terms.emplace_back(h->vals[k], x[h->cols[k]][ch]);
                } else {
                    BlockRows b;
                    flatten_f(ops, scene, rel, b);
                    for (auto k = b.start[i]; k < b.start[i + 1]; ++k)
                        terms.emplace_back(b.vals[3 * k + ch], x[b.cols[k]][ch]);
                }
                auto split = terms.size();
                if (rel)
                    for (int k = rel->col_start[i]; k < rel->col_start[i + 1]; ++k)
                        terms.emplace_back(rel->col_weight[k][ch], x[rel->col_in[k]][ch]);
                std::printf("GPU_TRACE %s row=%zu ch=%d cpu=%a device=%a terms=%zu+%zu", name, i, ch, cpu[i][ch],
                            device[i][ch], split, terms.size() - split);
                for (int w : {1, 4, 8, 16, 32})
                    for (bool fused : {false, true}) {
                        float s[32]{};
                        for (size_t j = 0; j < terms.size(); ++j) {
                            auto [a, b] = terms[j];
                            float& z = s[j % w];
                            volatile float product = a * b;
                            z = fused ? std::fma(a, b, z) : z + product;
                        }
                        for (int off = w / 2; off; off /= 2)
                            for (int k = 0; k < off; ++k)
                                s[k] += s[k + off];
                        std::printf(" w%d%s=%a", w, fused ? "fma" : "", h ? x[i][ch] + s[0] : s[0]);
                    }
                std::puts("");
                return;
            }
        std::printf("GPU_TRACE %s equal\n", name);
    }

    void dark_mask(Context& h, const std::vector<Colour>& rhs, const std::vector<Colour>& laid, int entries,
                   FieldSolution& result) {
        result.dark.resize(rhs.size());
        long long counts[3] = {};
        h.solver->dark_mask(reinterpret_cast<const float*>(rhs.data()), reinterpret_cast<const float*>(laid.data()),
                            entries, result.dark.data(), counts);
        result.dark_edges = counts[0];
        result.dark_entries = counts[1];
        result.dark_private = counts[2];
    }

    bool apply(Context& h, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
               const Transport& transport, const std::vector<Colour>& x, bool with_relation, std::vector<Colour>& y) {
        if (x.size() != static_cast<std::size_t>(scene.numbering.unknown_count))
            return false;
        if (!hold_operators(h, ops, scene, relation, transport))
            return false;
        y.resize(x.size());
        double ms = 0;
        h.solver->apply(reinterpret_cast<const float*>(x.data()), reinterpret_cast<float*>(y.data()),
                        with_relation && relation != nullptr, &ms);
        if (env_on("BOLT_GPU_SOLVE_TRACE") && with_relation)
            trace_product("deposit", ops, scene, relation, nullptr, x, bolt::apply(ops, scene, x, FORMAT_ALL, relation),
                          y);
        std::printf("GPU_SOLVE apply%s ms=%.2f\n", with_relation ? "" : "_blocks", ms);
        return true;
    }

    bool standard(Context& h, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                  const Transport& transport, const CoarseLevel* coarse, const SolveOptions& options,
                  const std::vector<Colour>& b, Real stop, FieldSolution& fs, std::vector<Colour>& u, int fine_rounds) {
        if (coarse && coarse->has_apply()) {
            std::printf("GPU_SOLVE refuse: the coarse level holds APPLY blocks\n");
            return false;
        }
        if (!hold_operators(h, ops, scene, relation, transport))
            return false;
        if (coarse)
            hold_coarse(h, *coarse);
        const std::size_t n = b.size();
        const bool start = options.initial != nullptr && options.initial->size() == n;
        u.resize(n);
        cuda::LoopStats st;
        if (env_on("BOLT_GPU_SOLVE_TRACE")) {
            const auto& initial = start ? *options.initial : b;
            std::vector<Colour> cpu, device(n);
            apply_transport(transport, initial, cpu);
            for (size_t i = 0; i < n; ++i)
                cpu[i] = initial[i] + cpu[i];
            h.solver->trace_xu(reinterpret_cast<const float*>(initial.data()), reinterpret_cast<float*>(device.data()));
            trace_product("u+Hu", ops, scene, nullptr, &transport.H, initial, cpu, device);
            h.solver->apply(reinterpret_cast<const float*>(cpu.data()), reinterpret_cast<float*>(device.data()),
                            relation != nullptr, nullptr);
            trace_product("F", ops, scene, relation, nullptr, cpu, bolt::apply(ops, scene, cpu, FORMAT_ALL, relation),
                          device);
        }
        h.solver->standard(reinterpret_cast<const float*>(b.data()),
                           start ? reinterpret_cast<const float*>(options.initial->data()) : nullptr, stop,
                           options.max_rounds, coarse != nullptr, &coarse_solve, const_cast<CoarseLevel*>(coarse),
                           reinterpret_cast<float*>(u.data()), &st, fine_rounds);
        std::printf("GPU_SOLVE standard rounds=%d corrections=%d last_change=%.3e io_ms=%.2f loop_ms=%.2f\n", st.rounds,
                    st.corrections, st.last_change, st.ms_upload, st.ms_loop);
        if (!dump_dir().empty()) {
            dump::Writer w(dump_dir() + "/call_" + std::to_string(dump_calls()++) + ".bin");
            w.scalar("mode", 0);
            w.scalar("coarse", coarse != nullptr ? 1 : 0);
            w.scalar("stop", stop);
            w.scalar("max_rounds", options.max_rounds);
            w.scalar("rounds", st.rounds);
            w.put("b", b);
            if (start)
                w.put("initial", *options.initial);
            w.put("u", u);
        }
        throw_status(st, "solve");
        fs.rounds = st.rounds;
        fs.last_change = static_cast<Real>(st.last_change);
        fs.t_applications += st.applications;
        fs.corrections += st.corrections;
        return true;
    }

    bool compressed(Context& h, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                    const Transport& transport, const response::Feedback& feedback, const SolveOptions& options,
                    const std::vector<Colour>& b, Real stop, FieldSolution& fs, std::vector<Colour>& u,
                    CompressedStats& stats) {
        stats = {};
        if (!hold_operators(h, ops, scene, relation, transport))
            return false;
        if (h.basis_of != &feedback) {
            const auto t_pack = Clock::now();
            const response::Basis& p = feedback.basis;
            cuda::HostBasis hb;
            hb.representative = p.representative;
            const int m = static_cast<int>(p.representative.size());
            hb.member_start.assign(static_cast<std::size_t>(m) + 1, 0);
            for (const int j : p.group) {
                if (j >= 0)
                    ++hb.member_start[static_cast<std::size_t>(j) + 1];
            }
            for (int j = 0; j < m; ++j)
                hb.member_start[j + 1] += hb.member_start[j];
            hb.members.resize(static_cast<std::size_t>(hb.member_start[m]));
            {
                std::vector<int> fill(hb.member_start.begin(), hb.member_start.end() - 1);
                for (std::size_t i = 0; i < p.group.size(); ++i) {
                    const int j = p.group[i];
                    if (j >= 0)
                        hb.members[static_cast<std::size_t>(fill[j]++)] = static_cast<int>(i);
                }
            }
            hb.ph.rows = m;
            hb.ph.start.assign(static_cast<std::size_t>(m) + 1, 0);
            for (const auto& term : feedback.terms)
                ++hb.ph.start[static_cast<std::size_t>(term.row) + 1];
            for (int j = 0; j < m; ++j)
                hb.ph.start[j + 1] += hb.ph.start[j];
            hb.ph.cols.reserve(feedback.terms.size());
            hb.ph.vals.reserve(feedback.terms.size());
            for (const auto& term : feedback.terms) {  // sorted by (row, col)
                hb.ph.cols.push_back(term.col);
                hb.ph.vals.push_back(term.weight);
            }
            stats.pack_ms = ms_since(t_pack);
            h.basis_of = nullptr;
            h.solver->upload_basis(hb, &stats.upload_ms);
            if (!dump_dir().empty()) {
                dump::Writer w(dump_dir() + "/basis.bin");
                w.put("representative", hb.representative);
                w.put("member_start", hb.member_start);
                w.put("members", hb.members);
                w.csr("PH", hb.ph);
            }
            h.basis_of = &feedback;
            h.basis_m = m;
            h.projection_inputs = static_cast<long>(hb.members.size());
            h.ph_terms = feedback.terms.size();
            std::printf("GPU_SOLVE basis reduced=%d inputs=%zu PH=%zu upload_ms=%.1f\n", m, hb.members.size(),
                        feedback.terms.size(), stats.upload_ms);
        }
        fs.ph_terms = static_cast<OpCount>(h.ph_terms);
        fs.representatives = static_cast<OpCount>(h.basis_m);
        fs.projection_inputs = h.projection_inputs;
        const std::size_t n = b.size();
        const bool start = options.initial != nullptr && options.initial->size() == n;
        u.resize(n);
        cuda::LoopStats st;
        h.solver->compressed(reinterpret_cast<const float*>(b.data()),
                             start ? reinterpret_cast<const float*>(options.initial->data()) : nullptr, stop,
                             options.max_rounds, reinterpret_cast<float*>(u.data()), &st);
        stats.ordered_rechecks = st.ordered_rechecks;
        std::printf("GPU_SOLVE compressed rounds=%d certificates=%d residual=%.3e io_ms=%.2f loop_ms=%.2f\n", st.rounds,
                    st.certificates, st.last_change, st.ms_upload, st.ms_loop);
        if (!dump_dir().empty()) {
            dump::Writer w(dump_dir() + "/call_" + std::to_string(dump_calls()++) + ".bin");
            w.scalar("mode", 1);
            w.scalar("coarse", 0);
            w.scalar("stop", stop);
            w.scalar("max_rounds", options.max_rounds);
            w.scalar("rounds", st.rounds);
            w.put("b", b);
            if (start)
                w.put("initial", *options.initial);
            w.put("u", u);
        }
        if (st.status == 1)
            throw std::runtime_error("compressed solve: full residual did not converge");
        throw_status(st, "compressed solve");
        fs.rounds = st.rounds;
        fs.last_change = static_cast<Real>(st.last_change);
        fs.t_applications += st.applications;
        fs.projections += st.rounds + 1;
        return true;
    }
#endif

}  // namespace bolt::gpu
