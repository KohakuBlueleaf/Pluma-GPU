#include "hand_post.hpp"

#include <malloc.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>

#include "backend/solve/async_setup.hpp"
#include "bolt/backend/solve/cuda_solver.hpp"
#include "bolt/backend/solve/dark.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "hand_device.hpp"
#include "hand_rules.hpp"

namespace bolt::hand {

    namespace {

        using Clock = std::chrono::steady_clock;
        float ms_between(Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<float, std::milli>(b - a).count();
        }

        bool env_on(const char* name) {
            const char* v = std::getenv(name);
            return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
        }

        const float* floats(const std::vector<Colour>& v) {
            return reinterpret_cast<const float*>(v.data());
        }
        float* floats(std::vector<Colour>& v) {
            return reinterpret_cast<float*>(v.data());
        }

        bool same_colours(const std::vector<Colour>& a, const std::vector<Colour>& b) {
            return a.size() == b.size() &&
                   (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Colour)) == 0);
        }

        Real mean_of(const Colour& c) {
            return (c.x + c.y + c.z) / Real(3);
        }

        // The sum of a vector (one channel each), in parallel.
        Colour sum_of(const std::vector<Colour>& v) {
            Real x = 0, y = 0, z = 0;
#pragma omp parallel for schedule(static) reduction(+ : x, y, z) if (v.size() > 65536)
            for (long k = 0; k < static_cast<long>(v.size()); ++k) {
                x += v[static_cast<std::size_t>(k)].x;
                y += v[static_cast<std::size_t>(k)].y;
                z += v[static_cast<std::size_t>(k)].z;
            }
            return {x, y, z};
        }

        // What make_transport makes of the transport besides H: by out-entry the sink, the lines and the rest. The
        // column sums are made in the triplets' order (the hand-over, then the table), as make_transport makes them.
        struct Columns {
            std::vector<Real> sink, lost, lines;
        };

        Columns transport_columns(const AssembledScene& scene) {
            const int n = scene.numbering.entry_count;
            Columns t;
            t.sink.assign(static_cast<std::size_t>(n), Real(0));
            t.lost.assign(static_cast<std::size_t>(n), Real(0));
            t.lines.assign(static_cast<std::size_t>(n), Real(0));
            std::vector<Real> column(static_cast<std::size_t>(n), Real(0));
            const auto accumulate = [&](const std::vector<int>& keys, const std::vector<Real>& weights) {
                for (std::size_t k = 0; k < weights.size(); ++k) {
                    column[static_cast<std::size_t>(keys[k])] += weights[k];
                }
            };
            accumulate(scene.handover.cols, scene.handover.vals);
            accumulate(scene.table.G.cols, scene.table.G.vals);
            for (int e = 0; e < n; ++e) {
                if (scene.faces.entry_side(e) != SIDE_OUT) {
                    continue;
                }
                const std::size_t i = static_cast<std::size_t>(e);
                t.sink[i] = scene.table.sink.empty() ? Real(0) : scene.table.sink[i];
                t.lines[i] = scene.table.lines.empty() ? Real(0) : scene.table.lines[i];
                t.lost[i] = Real(1) - column[i] - t.sink[i] - t.lines[i];
            }
            return t;
        }

        // The host's H, made on a thread beside the post for the host flight (when the device cannot make it) and for
        // the differences stage, which reads it and would otherwise make it after the post.
        struct TransportSlot {
            const AssembledScene* scene = nullptr;
            std::shared_future<std::shared_ptr<const Transport>> made;
        };
        std::mutex slot_mutex;
        TransportSlot slot;

        // The transport of this scene: the one held, or one started now (the first call starts it).
        std::shared_future<std::shared_ptr<const Transport>> transport_future(const AssembledScene& scene) {
            std::lock_guard<std::mutex> lock(slot_mutex);
            if (slot.scene != &scene || !slot.made.valid()) {
                slot = {&scene, detail::async_setup([&scene] {
                                    return std::shared_ptr<const Transport>(
                                        std::make_shared<const Transport>(make_transport(scene, StorageMode{}, true)));
                                }).share()};
            }
            return slot.made;
        }

        // Touches `bytes` of the heap on all threads and gives it back to the heap (the process keeps it: the trim
        // threshold is raised by the caller), so that the post's big vectors are taken from pages already mapped and
        // the page faults of twenty vectors of 25 MB are not made one after the other by the thread that creates them.
        void prefault_heap(std::size_t bytes) {
            constexpr std::size_t chunk = std::size_t(24) << 20;
            std::vector<char*> held(bytes / chunk + 1, nullptr);
            for (char*& p : held) {
                p = static_cast<char*>(std::malloc(chunk));
            }
#pragma omp parallel for schedule(static, 1)
            for (long k = 0; k < static_cast<long>(held.size()); ++k) {
                if (held[static_cast<std::size_t>(k)]) {
                    std::memset(held[static_cast<std::size_t>(k)], 0, chunk);
                }
            }
            for (char* p : held) {
                std::free(p);
            }
        }

        struct Phases {
            float rhs = 0, dark = 0, support_wait = 0, xu = 0, in_field = 0, landed = 0, incident = 0, flight = 0,
                  ledger = 0, callbacks = 0, columns_wait = 0, total = 0, support = 0;
            float gather_kernel = 0, gather_mb = 0, flight_prepare = 0, flight_kernel = 0, prefault = 0, graph_wait = 0,
                  flight_prep = 0, flight_after = 0, ledger_host = 0;
            const char* flight_on = "none";
        };

        // The ledger of the field (solve.cpp: its `book`), the cells' sums made on the threads of the host, each in its
        // own order and the threads' partial sums added in thread order.
        struct Acc {
            Colour absorbed{}, cut{}, lost_in_cell{}, unresolved{}, taken{}, builder_gap{}, sink{}, lost_in_transport{},
                to_lines{}, lost_by_lines{};
            Real ff = 0, fr = 0, landed = 0, crossings = 0;
            void add(const Acc& o) {
                absorbed = absorbed + o.absorbed;
                cut = cut + o.cut;
                lost_in_cell = lost_in_cell + o.lost_in_cell;
                unresolved = unresolved + o.unresolved;
                taken = taken + o.taken;
                builder_gap = builder_gap + o.builder_gap;
                sink = sink + o.sink;
                lost_in_transport = lost_in_transport + o.lost_in_transport;
                to_lines = to_lines + o.to_lines;
                lost_by_lines = lost_by_lines + o.lost_by_lines;
                ff += o.ff;
                fr += o.fr;
                landed += o.landed;
                crossings += o.crossings;
            }
        };

        void make_ledger(FieldSolution& fs, const Operators& ops, const AssembledScene& scene,
                         const EntryRelation& relation, const Columns& tr, const std::vector<Colour>& S,
                         const std::vector<Colour>& laid_in, const SolveOptions& options,
                         const std::vector<Colour>& xtot, const std::vector<Colour>& y, const std::vector<Colour>& u,
                         const Real* crossings_given) {
            const EntryNumbering& num = scene.numbering;
            FieldLedger& l = fs.ledger;
            const long cells = static_cast<long>(ops.parts.size());
            const long entries = num.entry_count, unknowns = num.unknown_count;
            std::vector<Acc> acc(static_cast<std::size_t>(omp_get_max_threads()));
#pragma omp parallel
            {
                Acc& a = acc[static_cast<std::size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 64) nowait
                for (long cc = 0; cc < cells; ++cc) {
                    const std::size_t c = static_cast<std::size_t>(cc);
                    if (!ops.parts[c]) {
                        continue;
                    }
                    Colour input{}, output{};
                    for (const int e : num.in_global[c]) {
                        input = input + xtot[static_cast<std::size_t>(e)];
                    }
                    for (const int e : num.out_global[c]) {
                        output = output + y[static_cast<std::size_t>(e)];
                    }
                    for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                        for (int i = 0; i < ops.parts[c]->sets[k].count; ++i) {
                            const std::size_t g = static_cast<std::size_t>(num.private_first[c][k] + i);
                            input = input + xtot[g];
                            output = output + y[g];
                        }
                    }
                    Colour by_lines{};
                    if (relation.chosen(c)) {
                        for (const int e : num.in_global[c]) {
                            by_lines = by_lines +
                                       relation.kept[static_cast<std::size_t>(e)] * xtot[static_cast<std::size_t>(e)];
                        }
                        for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                            for (int i = 0; i < ops.parts[c]->sets[k].count; ++i) {
                                const std::size_t g = static_cast<std::size_t>(num.private_first[c][k] + i);
                                by_lines = by_lines + relation.kept[g] * xtot[g];
                            }
                        }
                    }
                    const Colour gone = input - output - by_lines;
                    if (ops.losses[c]) {
                        const FieldLosses& L = *ops.losses[c];
                        const bool own_sum = relation.chosen(c);
                        Colour booked{};
                        for (std::size_t i = 0; i < num.in_global[c].size(); ++i) {
                            const Colour w = xtot[static_cast<std::size_t>(num.in_global[c][i])];
                            if (!own_sum) {
                                a.absorbed = a.absorbed + L.absorbed[i] * w;
                                a.cut = a.cut + L.cut[i] * w;
                                a.lost_in_cell = a.lost_in_cell + L.lost[i] * w;
                                if (i < L.unresolved.size()) {
                                    a.unresolved = a.unresolved + L.unresolved[i] * w;
                                }
                            }
                            booked = booked + (L.absorbed[i] + L.cut[i] + L.lost[i] +
                                               (i < L.unresolved.size() ? L.unresolved[i] : Colour{})) *
                                                  w;
                        }
                        if (own_sum) {
                            a.taken = a.taken + gone;
                        }
                        a.builder_gap = a.builder_gap + (gone - booked);
                    } else {
                        a.taken = a.taken + gone;
                    }
                }
#pragma omp for schedule(static) nowait
                for (long e = 0; e < entries; ++e) {
                    if (scene.faces.entry_side(static_cast<int>(e)) != SIDE_OUT) {
                        continue;
                    }
                    const std::size_t i = static_cast<std::size_t>(e);
                    a.sink = a.sink + tr.sink[i] * u[i];
                    a.lost_in_transport = a.lost_in_transport + tr.lost[i] * u[i];
                    a.to_lines = a.to_lines + tr.lines[i] * u[i];
                    a.ff += mean_of(y[i]);
                }
#pragma omp for schedule(static)
                for (long g = 0; g < unknowns; ++g) {
                    const std::size_t i = static_cast<std::size_t>(g);
                    const Colour k = relation.kept[i], lost = relation.lost[i];
                    a.lost_by_lines = a.lost_by_lines + lost * xtot[i];
                    a.fr += mean_of(k * xtot[i]);
                    a.landed += mean_of((k - lost) * xtot[i]);
                    if (!crossings_given && !relation.cross_start.empty()) {
                        for (int j = relation.cross_start[i]; j < relation.cross_start[i + 1]; ++j) {
                            a.crossings += mean_of(relation.cross_weight[static_cast<std::size_t>(j)] * xtot[i]);
                        }
                    }
                }
            }
            Acc total;
            for (const Acc& a : acc) {
                total.add(a);
            }
            l.correction = options.correction;
            l.S = sum_of(S);
            l.laid_in = sum_of(laid_in);
            l.absorbed = total.absorbed;
            l.cut = total.cut;
            l.lost_in_cell = total.lost_in_cell;
            l.unresolved = total.unresolved;
            l.taken = total.taken;
            l.builder_gap = total.builder_gap;
            l.sink = total.sink;
            l.lost_in_transport = total.lost_in_transport;
            l.to_lines = total.to_lines;
            l.lost_by_lines = total.lost_by_lines;
            fs.block_ff = total.ff;
            fs.block_fr = total.fr;
            Real laid = 0;
#pragma omp parallel for schedule(static) reduction(+ : laid) if (laid_in.size() > 65536)
            for (long k = 0; k < static_cast<long>(laid_in.size()); ++k) {
                laid += mean_of(laid_in[static_cast<std::size_t>(k)]);
            }
            fs.block_rf = mean_of(l.S) + laid + total.landed;
            fs.block_rr = crossings_given ? *crossings_given : total.crossings;
            l.residual = l.S + l.laid_in - l.correction - l.absorbed - l.cut - l.lost_in_cell - l.unresolved - l.taken -
                         l.sink - l.lost_in_transport - l.to_lines - l.lost_by_lines;
        }

        // The first flight on the host, as solve.cpp's observe makes it without the device: for a resident solver that
        // holds mixed groups, whose rows the flight's kernels do not read.
        bool host_flight(FieldSolution& result, const Operators& ops, const AssembledScene& scene,
                         const EntryRelation& relation, const SolveOptions& options, const Transport& transport) {
            const EntryNumbering& num = scene.numbering;
            const std::size_t N = static_cast<std::size_t>(num.unknown_count);
            const auto& e = *options.emit;
            std::vector<Colour> frontier = e, next, flight(N), out0(N), arrived(N);
            result.flight_local = options.flight_local ? *options.flight_local : std::vector<char>(ops.parts.size(), 0);
            if (options.first_boundary) {
                for (const auto& group : num.in_global) {
                    for (int j : group) {
                        flight[j] = frontier[j] = (*options.first_boundary)[j];
                    }
                }
            }
            std::vector<Colour> relation_input = e;
            bool done = false;
            for (int iteration = 0; iteration < options.max_rounds; iteration++) {
                std::vector<Colour> send = apply_blocks(ops, scene, frontier, FORMAT_ALL, &relation);
                std::fill(send.begin() + num.entry_count, send.end(), Colour{});
                if (iteration == 0 && options.lamp_exit) {
                    for (const auto& group : num.out_global) {
                        for (int j : group) {
                            send[j] = send[j] + (*options.lamp_exit)[j];
                        }
                    }
                }
                if (iteration == 0 && options.first_out_delta) {
                    for (const auto& group : num.out_global) {
                        for (int j : group) {
                            send[j] = send[j] + (*options.first_out_delta)[j];
                        }
                    }
                }
                for (const auto& t : relation.straight_out) {
                    send[t.out] = send[t.out] + t.weight * frontier[t.in];
                }
                for (const auto& group : num.out_global) {
                    for (int j : group) {
                        out0[j] = out0[j] + send[j];
                    }
                }
                apply_transport(transport, send, next);
                for (const auto& group : num.in_global) {
                    for (int j : group) {
                        relation_input[j] = relation_input[j] + next[j];
                    }
                }
                if (iteration == 0 && options.first_in_delta) {
                    for (const auto& group : num.in_global) {
                        for (int j : group) {
                            next[j] = next[j] + (*options.first_in_delta)[j];
                        }
                    }
                }
                std::fill(frontier.begin(), frontier.end(), Colour{});
                done = true;
                for (const auto& group : num.in_global) {
                    for (int j : group) {
                        const Colour a = next[j];
                        flight[j] = flight[j] + a;
                        frontier[j] = a;
                        if (holds_light(a.x, a.y, a.z)) {
                            done = false;
                        }
                    }
                }
                if (done) {
                    break;
                }
            }
            if (done) {
                auto incidence = e;
                for (const auto& group : num.in_global) {
                    for (int j : group) {
                        incidence[j] = flight[j];
                    }
                }
                for (const auto& t : relation.straight_inc) {
                    arrived[t.out] = arrived[t.out] + t.weight * incidence[t.in];
                }
                result.first_relation_input = std::move(relation_input);
                result.first_in = std::move(flight);
                result.first_out = std::move(out0);
                result.first_z = e;
                result.first_rel = std::move(arrived);
                result.after_first = *options.after_first;
            }
            return done;
        }

    }  // namespace

    bool requested() {
        return env_on("BOLT_HAND_POST");
    }
    bool check_requested() {
        return env_on("BOLT_HAND_CHECK");
    }

    void prefetch_transport(const AssembledScene& scene) {
        if (requested()) {
            transport_future(scene);
        }
    }

    void ensure_host_relation(const EntryRelation& constant) {
        EntryRelation& r = const_cast<EntryRelation&>(constant);
        const auto fill = [&](const auto& handle, bool target, auto& indices, auto& weights) {
            if (!handle || !handle->nnz || !indices.empty()) {
                return;
            }
            const auto view = target ? handle->by_target : handle->by_source;
            if (!handle->download || !view.index || !view.rgb) {
                throw std::logic_error("hand: the relation's host copy cannot be made: no device CSR");
            }
            indices.resize(static_cast<std::size_t>(handle->nnz));
            weights.resize(static_cast<std::size_t>(handle->nnz));
            handle->download(view, handle->nnz, indices.data(), reinterpret_cast<float*>(weights.data()));
        };
        fill(r.device_g, false, r.row_out, r.row_weight);
        fill(r.device_g, true, r.col_in, r.col_weight);
        fill(r.device_crossings, false, r.cross_entry, r.cross_weight);
        fill(r.device_incidents, true, r.inc_in, r.inc_weight);
    }

    std::shared_ptr<const Transport> take_transport(const AssembledScene& scene) {
        std::shared_future<std::shared_ptr<const Transport>> made;
        {
            std::lock_guard<std::mutex> lock(slot_mutex);
            if (slot.scene != &scene || !slot.made.valid()) {
                return nullptr;
            }
            made = slot.made;
            slot = {};
        }
        return made.get();
    }

    std::optional<FieldSolution> post(const std::vector<UnifiedCell>& cells, const Operators& ops,
                                      const AssembledScene& scene, const std::vector<Colour>& S,
                                      const std::vector<Colour>& laid_in_given, const SolveOptions& options,
                                      const EntryRelation* relation, const Services& services) {
        const auto t_begin = Clock::now();
        Phases ph;
        const EntryNumbering& num = scene.numbering;
        const std::size_t N = static_cast<std::size_t>(num.unknown_count);
        if (!options.supplied_field || !options.resident || !relation || !services.run_callbacks ||
            !services.independent || options.supplied_field->size() != N || S.size() != N ||
            (!laid_in_given.empty() && laid_in_given.size() != N) || relation->unknowns != num.unknown_count ||
            relation->kept.size() != N || relation->lost.size() != N) {
            return std::nullopt;
        }
        cuda::Solver* solver = nullptr;
        try {
            solver = &gpu::bound_solver(*options.resident);
        } catch (const std::logic_error&) {
            return std::nullopt;
        }
        if (static_cast<std::size_t>(solver->unknowns()) != N || !solver->current_device()) {
            return std::nullopt;
        }
        std::vector<Colour> zeros;
        if (laid_in_given.empty()) {
            zeros.assign(N, Colour{});
        }
        const std::vector<Colour>& laid_in = laid_in_given.empty() ? zeros : laid_in_given;
        const std::vector<Colour>& u = *options.supplied_field;
        FieldSolution fs;
        fs.products.assign(cells.size(), {});

        // What the post makes beside the device's work: the dark graph first (the callbacks wait for its dark set),
        // then H for the differences (and the host flight) on the same thread, the transport's column sums for the
        // ledger.
        const bool no_dark = env_on("BOLT_SOLVE_NO_DARK");
        const bool dark_given = no_dark || (options.dark != nullptr && options.dark->size() == N);
        // BOLT_HAND_DARK=card: the dark set from the resident solver's own non-zeros (a reachability kernel) in place
        // of the graph of the host's operators; only where the solver holds every block as terms (no mixed groups, no
        // APPLY block), and the check (BOLT_HAND_CHECK) says whether it gave the host's set.
        bool card_dark = false;
        {
            // (by default where the card's operators are exact, the operator wire off: the check found the host's set
            // in every scene then)
            const char* mode = std::getenv("BOLT_HAND_DARK");
            const char* wire = std::getenv("BOLT_OPERATOR_WIRE");
            const bool exact = wire != nullptr && std::strcmp(wire, "0") == 0;
            card_dark = !dark_given && (mode ? std::strcmp(mode, "card") == 0 : exact) && !solver->has_mixed_groups();
            for (std::size_t c = 0; card_dark && c < ops.parts.size(); ++c) {
                for (const Block& block : ops.parts[c] ? ops.parts[c]->blocks : std::vector<Block>{}) {
                    card_dark = card_dark && block.format() != BlockFormat::APPLY;
                }
            }
        }
        std::future<std::shared_ptr<const DarkGraph>> graph_made;
        if (!dark_given && !card_dark) {
            ensure_host_relation(*relation);
            graph_made = detail::async_setup([&] {
                auto graph = dark_graph(ops, scene, relation);
                transport_future(scene);
                return graph;
            });
        } else {
            transport_future(scene);
        }
        if (card_dark) {
            transport_future(scene);
        }
        // The process keeps what its big vectors give back (a vector of 2 million colours is 25 MB: below this
        // threshold it is taken from the heap and reused, not mapped and faulted in each time).
        mallopt(M_MMAP_THRESHOLD, 32 << 20);
        mallopt(M_TRIM_THRESHOLD, 1 << 30);
        if (N > 400000) {
            const auto tf = Clock::now();
            prefault_heap(N * sizeof(Colour) * 14);
            ph.prefault = ms_between(tf, Clock::now());
        }
        auto columns_made = detail::async_setup([&scene] { return transport_columns(scene); });

        // The right-hand side b = S + F laid_in (G included), made by the resident solver's own F: the dark set and the
        // cells' callbacks read it (a second upload of the operators to a context of the cache is what the host path
        // made).
        auto t = Clock::now();
        std::vector<Colour> b(N), scratch(N);
        solver->apply(floats(laid_in), floats(scratch), true, nullptr);
#pragma omp parallel for schedule(static) if (N > 65536)
        for (long k = 0; k < static_cast<long>(N); ++k) {
            b[static_cast<std::size_t>(k)] = S[static_cast<std::size_t>(k)] + scratch[static_cast<std::size_t>(k)];
        }
        // The right-hand side the callbacks are handed: this solve's own, or the one of the sources without the
        // correction (SolveOptions::uncorrected_S), made as solve.cpp makes it.
        std::vector<Colour> b_uncorrected;
        bool use_b = true;
        if (options.uncorrected_S != nullptr && options.uncorrected_S->size() == N) {
            const bool laid_given = options.uncorrected_laid_in != nullptr && options.uncorrected_laid_in->size() == N;
            const bool held = laid_given && same_colours(*options.uncorrected_S, S) &&
                              same_colours(*options.uncorrected_laid_in, laid_in);
            if (held) {
                ++fs.callback_rhs_calls;
            } else {
                use_b = false;
                b_uncorrected = *options.uncorrected_S;
                if (laid_given) {
                    solver->apply(floats(*options.uncorrected_laid_in), floats(scratch), true, nullptr);
                    ++fs.callback_rhs_calls;
                    for (std::size_t k = 0; k < N; ++k) {
                        b_uncorrected[k] = b_uncorrected[k] + scratch[k];
                    }
                }
            }
        }
        const std::vector<Colour>& b_callbacks = use_b ? b : b_uncorrected;
        ph.rhs = ms_between(t, Clock::now());

        // The structurally dark unknowns (dark.hpp) and, with them, the cells' BEFORE_SOLVE items (they fix the
        // patches' supports by the dark set) on a thread beside the device's work. Made as soon as the dark graph is
        // ready (the steps of the device's work look), at the latest before the ledger.
        bool dark_done = false;
        FieldSolution before;
        std::future<void> support_made;
        const auto dark_and_support = [&](bool force) {
            if (dark_done) {
                return;
            }
            if (!force && !card_dark && !dark_given &&
                graph_made.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                return;
            }
            dark_done = true;
            // The structurally dark unknowns (dark.hpp): the same functions as the host path, from the same right-hand
            // side.
            const auto td = Clock::now();
            if (no_dark) {
                fs.dark.assign(N, 0);
            } else if (dark_given) {
                fs.dark = *options.dark;
                for (std::size_t k = 0; k < N; ++k) {
                    (k < static_cast<std::size_t>(num.entry_count) ? fs.dark_entries : fs.dark_private) +=
                        fs.dark[k] != 0 ? 1 : 0;
                }
            } else if (card_dark) {
                fs.dark.assign(N, 0);
                long long counts[3] = {};
                solver->dark_mask(floats(b), floats(laid_in), num.entry_count, fs.dark.data(), counts);
                fs.dark_edges = static_cast<OpCount>(counts[0]);
                fs.dark_entries = counts[1];
                fs.dark_private = counts[2];
            } else {
                const auto tg = Clock::now();
                const std::shared_ptr<const DarkGraph> graph = graph_made.get();
                ph.graph_wait = ms_between(tg, Clock::now());
                DarkSet dark = dark_unknowns(*graph, ops, scene, b, laid_in, relation);
                fs.dark = std::move(dark.dark);
                fs.dark_edges = static_cast<OpCount>(dark.edges);
                fs.dark_entries = dark.dark_entries;
                fs.dark_private = dark.dark_private;
            }
            ph.dark = ms_between(td, Clock::now());
            // The cells' BEFORE_SOLVE items (they fix the patches' supports by the dark set) on a thread beside the
            // device's work.
            // (the callbacks' own thread takes nothing of this call's frame: everything it reads belongs to the post)
            const auto support = [&services, &cells, &ops, &num, &b, &fs, &ph](FieldSolution& output) {
                const auto s = Clock::now();
                services.run_callbacks(CallbackWhen::BEFORE_SOLVE, cells, ops, num, {}, {}, b, {}, fs.dark, output);
                ph.support = ms_between(s, Clock::now());
            };
            if (services.independent(cells, CallbackWhen::BEFORE_SOLVE)) {
                before.products.assign(cells.size(), {});
                support_made = detail::async_setup([support, &before] { support(before); });
            } else {
                support(fs);
            }
        };


        dark_and_support(false);

        bool wants_landed = false, wants_incident = false;
        for (const UnifiedCell& cell : cells) {
            for (const auto& [name, item] : cell.callbacks.items) {
                for (const CallbackTakes tk : item.takes) {
                    wants_landed = wants_landed || tk == CallbackTakes::RELATION_LANDED;
                    wants_incident = wants_incident || tk == CallbackTakes::RELATION_INCIDENT;
                }
            }
        }

        // u, H u and in_field. H u is the resident solver's own H applied to the solved field, in the host's order
        // (the field it holds after its last round is not H's image of the field it ends with).
        t = Clock::now();
        fs.xu.resize(N);
        solver->ordered(floats(u), floats(fs.xu), true, false);
        ph.xu = ms_between(t, Clock::now());
        t = Clock::now();
        fs.u.resize(N);
        fs.in_field.resize(N);
        std::vector<Colour> xtot(N);
        const long entry_count = num.entry_count;
#pragma omp parallel for schedule(static) if (N > 65536)
        for (long k = 0; k < static_cast<long>(N); ++k) {
            const std::size_t i = static_cast<std::size_t>(k);
            fs.u[i] = u[i];
            fs.in_field[i] = fs.xu[i] + laid_in[i];
            xtot[i] = k < entry_count ? fs.in_field[i] : u[i];
        }
        // A relation line on IN is an internal transfer, not a second lamp source: it is in in_field and not in u.
        {
            Real rx = 0, ry = 0, rz = 0;
            const long cells_n = static_cast<long>(num.in_global.size());
#pragma omp parallel for schedule(static) reduction(+ : rx, ry, rz) if (N > 65536)
            for (long c = 0; c < cells_n; ++c) {
                for (const int e : num.in_global[static_cast<std::size_t>(c)]) {
                    const std::size_t g = static_cast<std::size_t>(e);
                    fs.in_field[g] = fs.in_field[g] + u[g];
                    xtot[g] = fs.in_field[g];
                    rx += u[g].x;
                    ry += u[g].y;
                    rz += u[g].z;
                    fs.u[g] = Colour{};
                }
            }
            fs.ledger.relation_in = {rx, ry, rz};
        }
        ph.in_field = ms_between(t, Clock::now());
        dark_and_support(false);

        // What G lands on the private unknowns from the solved light (and its incident twin): kernels over the device
        // arrays of G, the host's product where they are not on the card.
        DeviceGather gather;
        const int entries = num.entry_count;
        if ((wants_landed || wants_incident) && relation->unknowns > relation->entries) {
            std::vector<Colour>& x = scratch;
#pragma omp parallel for schedule(static) if (N > 65536)
            for (long k = 0; k < static_cast<long>(N); ++k) {
                x[static_cast<std::size_t>(k)] = u[static_cast<std::size_t>(k)] + fs.xu[static_cast<std::size_t>(k)];
            }
            if (wants_landed) {
                t = Clock::now();
                fs.relation_landed.assign(N, Colour{});
                const DeviceRelation* g = relation->device_g.get();
                if (!(g && gather.product(g->by_target, g->device, num.unknown_count, entries, floats(x),
                                          floats(fs.relation_landed) + 3 * static_cast<std::size_t>(entries)))) {
                    ensure_host_relation(*relation);
                    apply_relation_private(*relation, x, fs.relation_landed);
                }
                fs.relation_landed_count =
                    relation->col_start[relation->unknowns] - relation->col_start[relation->entries];
                ph.landed = ms_between(t, Clock::now());
                ph.gather_kernel += gather.kernel_ms;
                ph.gather_mb += gather.bytes / 1e6f;
            }
            if (wants_incident && !relation->inc_start.empty()) {
                t = Clock::now();
                for (const auto& group : num.in_global) {
                    for (int j : group) {
                        x[static_cast<std::size_t>(j)] = fs.in_field[static_cast<std::size_t>(j)];
                    }
                }
                fs.relation_incident.assign(N, Colour{});
                const DeviceRelation* g = relation->device_incidents.get();
                if (!(g && gather.product(g->by_target, g->device, num.unknown_count, entries, floats(x),
                                          floats(fs.relation_incident) + 3 * static_cast<std::size_t>(entries)))) {
                    ensure_host_relation(*relation);
                    fs.relation_landed_count +=
                        static_cast<OpCount>(apply_relation_incident(*relation, x, fs.relation_incident));
                } else {
                    fs.relation_landed_count +=
                        relation->inc_start[relation->unknowns] - relation->inc_start[relation->entries];
                }
                ph.incident = ms_between(t, Clock::now());
                ph.gather_kernel += gather.kernel_ms;
                ph.gather_mb += gather.bytes / 1e6f;
            }
        }
        if (options.incident) {
            fs.incident = *options.incident;
        }
        dark_and_support(false);

        // The first flight: on the card by the resident solver's cooperative kernel (the block sums, the straight rows
        // and H in rounds until nothing is handed on), on the host where the solver holds mixed groups.
        t = Clock::now();
        if (options.emit && options.after_first && relation->tagged &&
            (!options.first_in_delta || options.first_in_delta->size() == N) &&
            (!options.first_out_delta || options.first_out_delta->size() == N) && options.emit->size() == N) {
            bool done = false, on_card = false;
            if (!solver->has_mixed_groups() && !env_on("BOLT_HAND_FLIGHT_HOST")) {
                try {
                    static_assert(sizeof(RelationValue) == 20 && offsetof(RelationValue, in) == 0 &&
                                  offsetof(RelationValue, out) == 4 && offsetof(RelationValue, weight) == 8);
                    const auto t0 = Clock::now();
                    std::vector<char> incoming(N, 0);
                    const long cells_n = static_cast<long>(num.in_global.size());
#pragma omp parallel for schedule(static) if (N > 65536)
                    for (long c = 0; c < cells_n; ++c) {
                        for (const int i : num.in_global[static_cast<std::size_t>(c)]) {
                            incoming[static_cast<std::size_t>(i)] = 1;
                        }
                    }
                    const auto tp = Clock::now();
                    solver->prepare_flight(incoming, relation->straight_out.data(), relation->straight_out.size(),
                                           relation->straight_inc.data(), relation->straight_inc.size());
                    ph.flight_prepare = ms_between(tp, Clock::now());
                    // The seed: the emission (and the boundary light on the in-entries), and what leaves with it at
                    // the first pass (the lamp end's exits on the out-entries).
                    std::vector<Colour> frontier_copy;
                    const std::vector<Colour>* frontier = options.emit;
                    fs.first_in.assign(N, Colour{});
                    if (options.first_boundary) {
                        frontier_copy = *options.emit;
                        frontier = &frontier_copy;
                        const long cn = static_cast<long>(num.in_global.size());
#pragma omp parallel for schedule(static) if (N > 65536)
                        for (long c = 0; c < cn; ++c) {
                            for (const int j : num.in_global[static_cast<std::size_t>(c)]) {
                                fs.first_in[static_cast<std::size_t>(j)] = frontier_copy[static_cast<std::size_t>(j)] =
                                    (*options.first_boundary)[static_cast<std::size_t>(j)];
                            }
                        }
                    }
                    std::vector<Colour>& send = scratch;
#pragma omp parallel for schedule(static) if (N > 65536)
                    for (long k = 0; k < static_cast<long>(N); ++k) {
                        send[static_cast<std::size_t>(k)] = Colour{};
                    }
                    if (options.lamp_exit) {
                        const long cn = static_cast<long>(num.out_global.size());
#pragma omp parallel for schedule(static) if (N > 65536)
                        for (long c = 0; c < cn; ++c) {
                            for (const int j : num.out_global[static_cast<std::size_t>(c)]) {
                                send[static_cast<std::size_t>(j)] = send[static_cast<std::size_t>(j)] +
                                                                    (*options.lamp_exit)[static_cast<std::size_t>(j)];
                            }
                        }
                    }
                    fs.first_relation_input.resize(N);
                    fs.first_out.resize(N);
                    fs.first_rel.resize(N);
                    ph.flight_prep = ms_between(t0, tp) + ms_between(tp, Clock::now()) - ph.flight_prepare;
                    int rounds = 0;
                    const auto tk = Clock::now();
                    done = solver->flight(floats(*frontier), floats(send), floats(*options.emit),
                                          options.first_in_delta ? floats(*options.first_in_delta) : nullptr,
                                          options.first_out_delta ? floats(*options.first_out_delta) : nullptr,
                                          options.first_boundary != nullptr, options.max_rounds, rounds,
                                          floats(fs.first_in), floats(fs.first_relation_input), floats(fs.first_out),
                                          floats(fs.first_rel), true);
                    on_card = true;
                    ph.flight_kernel = ms_between(tk, Clock::now());
                    const auto ta = Clock::now();
                    fs.flight_local = options.flight_local ? *options.flight_local : std::vector<char>(cells.size(), 0);
                    if (done) {
                        fs.first_z = *options.emit;
                        fs.after_first = *options.after_first;
                    } else {
                        fs.first_in = {};
                        fs.first_relation_input = {};
                        fs.first_out = {};
                        fs.first_rel = {};
                    }
                    ph.flight_after = ms_between(ta, Clock::now());
                } catch (const std::exception& error) {
                    std::printf("HAND_POST flight on the card failed (%s): the host's flight\n", error.what());
                    on_card = false;
                }
            }
            if (!on_card) {
                ensure_host_relation(*relation);
                done = host_flight(fs, ops, scene, *relation, options, *transport_future(scene).get());
            }
            ph.flight_on = on_card ? "card" : "host";
            (void)done;
        }
        ph.flight = ms_between(t, Clock::now());
        dark_and_support(false);

        // F xtot by the resident solver (blocks alone), for the ledger.
        t = Clock::now();
        std::vector<Colour>& y = scratch;
        solver->apply(floats(xtot), floats(y), false, nullptr);
        // The rays' crossings of the relation (the ledger's block_rr): a kernel over the device's by-source crossings;
        // the host's copy of them where there are none on the card.
        Real crossings_total = 0;
        bool crossings_known = relation->cross_start.empty();
        if (!crossings_known) {
            const DeviceRelation* gc = relation->device_crossings.get();
            float total = 0;
            if (gc && gather.crossings(gc->by_source, gc->device, num.unknown_count, floats(xtot), total)) {
                crossings_total = total;
                crossings_known = true;
            } else {
                ensure_host_relation(*relation);
            }
        }
        ph.ledger = ms_between(t, Clock::now());

        dark_and_support(true);

        // The ledger: the cells' sums on the threads of the host, beside the cells' items (it reads the host's copy of
        // G).
        std::future<void> ledger_made = detail::async_setup([&] {
            const auto tl = Clock::now();
            const auto cw = Clock::now();
            const Columns columns = columns_made.get();
            ph.columns_wait = ms_between(cw, Clock::now());
            make_ledger(fs, ops, scene, *relation, columns, S, laid_in, options, xtot, y, u,
                        crossings_known ? &crossings_total : nullptr);
            ph.ledger_host = ms_between(tl, Clock::now());
        });

        // The cells' BEFORE_SOLVE products join the solution; then the AFTER_SOLVE items.
        t = Clock::now();
        if (support_made.valid()) {
            support_made.get();
            for (std::size_t c = 0; c < cells.size(); ++c) {
                fs.products[c].merge(before.products[c]);
            }
        }
        ph.support_wait = ms_between(t, Clock::now());
        ledger_made.get();
        t = Clock::now();
        services.run_callbacks(CallbackWhen::AFTER_SOLVE, cells, ops, num, fs.u, fs.in_field, b_callbacks,
                               fs.relation_landed, fs.dark, fs);
        ph.callbacks = ms_between(t, Clock::now());
        ph.total = ms_between(t_begin, Clock::now());
        std::printf("HAND_POST total_ms=%.1f prefault_ms=%.1f rhs_ms=%.1f dark_ms=%.1f(graph wait %.1f) xu_ms=%.1f "
                    "in_field_ms=%.1f landed_ms=%.1f incident_ms=%.1f flight_ms=%.1f(%s: prepare %.1f, seed %.1f, "
                    "kernel and copies %.1f, after %.1f) ledger_ms=%.1f+%.1f(columns_wait %.1f) "
                    "support_ms=%.1f support_wait_ms=%.1f callbacks_ms=%.1f gather_kernel_ms=%.2f gather_mb=%.0f\n",
                    ph.total, ph.prefault, ph.rhs, ph.dark, ph.graph_wait, ph.xu, ph.in_field, ph.landed, ph.incident,
                    ph.flight, ph.flight_on, ph.flight_prepare, ph.flight_prep, ph.flight_kernel, ph.flight_after,
                    ph.ledger, ph.ledger_host, ph.columns_wait, ph.support, ph.support_wait, ph.callbacks,
                    ph.gather_kernel, ph.gather_mb);
        return fs;
    }

}  // namespace bolt::hand
