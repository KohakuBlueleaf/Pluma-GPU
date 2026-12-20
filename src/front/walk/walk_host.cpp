// The host side of the device walks: the device's memory of a run (walk_arrays.hpp, start_lines.hpp) beside the scene's
// inputs already on the device (walk_inputs.hpp), the starting lines planned and drawn there, a launch over all the
// cells' in-entries and one over each queue of their lines after, the exits put in order; then, when asked for, the
// walks copied back and put by cell in each in-entry's own order.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_inputs.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_structures.hpp"
#include "../device_memory.hpp"
#include "resident_inputs.hpp"
#include "start_lines.hpp"
#include "walk_arrays.hpp"
#include "walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::Clock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;
        using dw::PoolBlock;
        using dw::Timer;

        template <class T> const T* on_device(char* base, std::size_t at) {
            return reinterpret_cast<const T*>(base + at);
        }

    }  // namespace

    Real device_start() {
        const auto t0 = std::chrono::steady_clock::now();
        check(cudaFree(nullptr), "the device's context");
        // The first memory of the kept pool, which its users then find there: the driver takes milliseconds to give it.
        // A device without so much gives it to them piece by piece.
        constexpr std::size_t FIRST_ROOM = std::size_t{512} << 20;
        dw::kept_pool();
        void* first = nullptr;
        if (cudaMallocAsync(&first, FIRST_ROOM, nullptr) == cudaSuccess) {
            check(cudaFreeAsync(first, nullptr), "cudaFreeAsync");
        }
        check(cudaStreamSynchronize(nullptr), "the device's first room");
        return std::chrono::duration<Real, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    DeviceFacts device_facts() {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
        return {p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor, p.warpSize};
    }

    std::string device_walk_refusal(const RegionArrays& region) {
        if (region.bodies) {
            return "a glass body reaching a face";
        }
        return "";
    }

    namespace {

        // A run's extent: its in-entries and entry pieces, and the room of its lines' strata, fan triangles and lines
        // (their counts are the device's plans': at first the most the plans can make).
        struct RunExtent {
            std::size_t entries = 0, pieces = 0, strata = 0, fan = 0, lines = 0;
        };

        // The extent by the plans' bounds (start_lines.hpp): `fan` triangles at most, the most strata a piece, and
        // l_d^2 lines a stratum an in-entry.
        RunExtent most_extent(std::size_t entries, std::size_t pieces, std::size_t fan,
                              const FieldBuildCounts& counts) {
            const std::size_t strata = dw::most_strata(counts.l_p), l_d = static_cast<std::size_t>(counts.l_d);
            return {entries, pieces, pieces * strata, fan, entries * strata * l_d * l_d};
        }

        // A run's two blocks, both written on the device: the input block (the starting lines' plans and the lines),
        // the output block (by line, by entry, the exits' count).
        struct RunBlocks {
            Layout in, out;
            std::size_t scratch_bytes;
            std::size_t at_line_start, at_strata_first, at_fan_first, at_totals, at_scratch, at_line_pieces, at_strata,
                at_fan, at_lines;
            std::size_t at_exits_after, at_landed, at_passes, at_blocks, at_ledgers, at_count;
            explicit RunBlocks(const RunExtent& x) {
                scratch_bytes = dw::plan_scratch_bytes(static_cast<int>(x.pieces), static_cast<int>(x.entries));
                at_line_start = in.place<int>(x.entries + 1);
                at_strata_first = in.place<int>(x.pieces + 1);
                at_fan_first = in.place<int>(x.pieces + 1);
                at_totals = in.place<dw::PlanTotals>(1);
                at_scratch = in.place<char>(scratch_bytes);
                at_line_pieces = in.place<dw::LinePiece>(x.pieces);
                at_strata = in.place<dw::LineStratum>(x.strata);
                at_fan = in.place<dw::LineFan>(x.fan);
                at_lines = in.place<dw::StartLine>(x.lines);
                at_exits_after = out.place<int>(x.lines);
                at_landed = out.place<dw::V3>(x.lines);
                at_passes = out.place<int>(x.lines);
                at_blocks = out.place<int>(x.lines);
                at_ledgers = out.place<dw::Ledger>(x.entries);
                at_count = out.place<unsigned long long>(1);
            }
        };

        // The first room of a run's queues (lines, a power of two: an eighth of the in-entries, 4096 at least) and of
        // its exits (two a line).
        std::size_t first_queue(std::size_t entries) {
            std::size_t capacity = 1;
            while (capacity < std::max<std::size_t>(entries / 8, 4096)) {
                capacity *= 2;
            }
            return capacity;
        }
        std::size_t first_exits(std::size_t lines) {
            return 2 * lines + 1024;
        }

        // The launches of the walks put on the stream ahead of the one the host has seen end (the one running and the
        // next ones), so that the device does not wait for the host between them: of the scheduling only, not of the
        // results.
        constexpr int LAUNCHES_AHEAD = 3;

        // device_walk::walk_cells in the rooms of `extent`. Gives the totals of the starting lines' plans: where they
        // are past a room (`over`) nothing was walked and `then` was not called.
        dw::PlanTotals walk_run(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                                const WalkInputs& inputs, const FieldBuildCounts& counts, const RunExtent& extent,
                                DeviceWalkTimes* times, const std::function<void(dw::WalkedRun&)>& then) {
            const auto t_prepare = Clock::now();
            const dw::ResidentInputs& resident = inputs.arrays();
            const std::size_t n_in = extent.entries;
            const int n_entries = static_cast<int>(n_in);
            const RunBlocks blocks(extent);
            const Layout& in = blocks.in;
            const Layout& out = blocks.out;
            const Real prepare_ms = ms_since(t_prepare);

            // The run's stream, and its device memory from the kept pool (reserve_device_walks set it aside before
            // the runs), given back on the stream.
            const auto t_device = Clock::now();
            cudaStream_t stream = nullptr;
            check(cudaStreamCreate(&stream), "cudaStreamCreate");
            struct StreamOwner {
                cudaStream_t s;
                ~StreamOwner() { cudaStreamDestroy(s); }
            } stream_owner{stream};
            dw::kept_pool();
            PoolBlock dev_in(stream), dev_out(stream), dev_exits(stream);
            dev_in.allocate(in.size);
            dev_out.allocate(out.size);
            const Real device_alloc_ms = ms_since(t_device);

            const auto t_run = Clock::now();
            Timer plan, draw, walk;
            dw::Run run{};
            run.cells = resident.cells;
            run.cell_of_entry = resident.entry_cells;
            run.entries = n_entries;
            run.max_events = counts.max_events;
            run.cut_weight = numerics().builder_cut_weight;
            run.entry_settle = numerics().entry_settle;
            run.chain_budget = static_cast<int>(numerics().glass_chain_budget);
            run.bend_cosine = numerics().shading_bend_cosine;
            run.raise_fraction = numerics().shading_raise_fraction;
            run.raise_height = numerics().shading_raise_height;
            run.alpha_min = numerics().rough_alpha_min;
            run.textures = resident.textures;
            run.texels = resident.texels;
            run.srgb = resident.srgb;
            run.a1 = resident.tables[0];
            run.a5 = resident.tables[1];
            run.mean1 = resident.tables[2];
            run.mean5 = resident.tables[3];
            run.cumulative = resident.tables[4];
            run.total = resident.tables[5];
            run.lines = on_device<dw::StartLine>(dev_in.data, blocks.at_lines);
            run.line_start = on_device<int>(dev_in.data, blocks.at_line_start);
            run.exit_count = reinterpret_cast<unsigned long long*>(dev_out.data + blocks.at_count);
            run.exits_after = reinterpret_cast<int*>(dev_out.data + blocks.at_exits_after);
            run.landed_after = reinterpret_cast<dw::V3*>(dev_out.data + blocks.at_landed);
            run.passes_after = reinterpret_cast<int*>(dev_out.data + blocks.at_passes);
            run.blocks_after = reinterpret_cast<int*>(dev_out.data + blocks.at_blocks);
            run.ledgers = reinterpret_cast<dw::Ledger*>(dev_out.data + blocks.at_ledgers);
            // The walks: the first launch walks every in-entry, a thread each; a line its thread's stack has no room
            // for goes to the next launch's queue, and a walk still going after HAND_ON_TURNS turns of its loop is
            // handed on to the next launch as it stands (its ledger's weights added to in the same order: the
            // results do not change, only which thread and launch walks what). Each launch after walks the walks the
            // one before handed on and the lines it queued, a thread each, their warps spread over the launch's: the
            // long walks packed in full warps on all the SMs.
            // The launches are put on the stream LAUNCHES_AHEAD ahead of the one the host has seen end, each as wide
            // as its works can be and reading their count from the state of the one before (two states, two queues
            // and two rooms of handed walks and their lines, by turns); the host reads each launch's state when it ends
            // and stops when a launch queued and handed on nothing. A launch is full when a line finds no room in the
            // queue or the exits: the run is then refused with an error (the recovery that grew the room and walked
            // on is disabled: walk_arrays.hpp). The queue has room for a line an eighth of the in-entries, the handed
            // walks as many (a walk that finds their room full goes on), the exits two a line.
#if 0
            // The full rooms' recovery (walk_arrays.hpp).
            const unsigned int park_capacity =
                static_cast<unsigned int>(structures.resident_threads()) * dw::PARK_ROOM;
            PoolBlock dev_parked(stream), dev_skipped(stream);
            dev_parked.allocate(park_capacity * sizeof(dw::Item));
#endif
            PoolBlock dev_state(stream), queue_a(stream), queue_b(stream), handed_a(stream), handed_b(stream),
                lines_a(stream), lines_b(stream);
            PoolBlock* const queues[2] = {&queue_a, &queue_b};
            PoolBlock* const handed[2] = {&handed_a, &handed_b};
            PoolBlock* const handed_lines[2] = {&lines_a, &lines_b};
            dev_state.allocate(2 * sizeof(dw::WalkState));
            std::size_t queue_capacity = first_queue(n_in);
            const std::size_t handed_capacity = first_queue(n_in), lines_capacity = dw::HANDED_LINES * handed_capacity;
            dw::WalkState* const states = reinterpret_cast<dw::WalkState*>(dev_state.data);
#if 0
            // The full rooms' recovery (walk_arrays.hpp).
            run.parked = reinterpret_cast<dw::Item*>(dev_parked.data);
            run.park_capacity = park_capacity;
#endif
            run.handed_capacity = static_cast<unsigned int>(handed_capacity);
            run.handed_lines_capacity = static_cast<unsigned int>(lines_capacity);
            // The most memory of the device the call holds at once.
            std::size_t peak = 0;
            const auto held = [&](std::size_t besides) {
                peak = std::max(peak, dev_in.size + dev_out.size + dev_exits.size + dev_state.size + queue_a.size +
                                          queue_b.size + handed_a.size + handed_b.size + lines_a.size + lines_b.size +
                                          besides);
            };
            // The exits' room: `made` of `capacity` written.
            unsigned long long made = 0;
            std::size_t capacity = 0;
            Real alloc_ms = 0.0f;
            const auto grow = [&](std::size_t want) {
                if (want <= capacity) {
                    return;
                }
                const auto t_alloc = Clock::now();
                PoolBlock larger(stream);
                larger.allocate(want * sizeof(dw::Exit));
                held(larger.size);
                if (made > 0) {
                    check(cudaMemcpyAsync(larger.data, dev_exits.data,
                                          static_cast<std::size_t>(made) * sizeof(dw::Exit), cudaMemcpyDeviceToDevice,
                                          stream),
                          "copy on the device");
                }
                std::swap(larger.data, dev_exits.data);
                std::swap(larger.size, dev_exits.size);
                capacity = want;
                alloc_ms += ms_since(t_alloc);
            };
            // A block of at least `bytes`, its content not kept.
            const auto at_least = [&](PoolBlock& b, std::size_t bytes) {
                if (b.size < bytes) {
                    b.allocate(bytes);
                }
            };
            // The launches' parameters: the launch of parity p (slot p) reads states[1 - p], queues[1 - p] and
            // handed[1 - p] (their lines in handed_lines[1 - p]) and writes states[p], queues[p] and handed[p]; slot 2
            // a launch of parity `p` whose works the host gives (`given` of which `given_handed` handed walks of
            // `given_lines` lines; the first reads the in-entries).
            const auto set_launches = [&](int p, std::size_t given, std::size_t given_handed, std::size_t given_lines,
                                          bool first) {
                for (int k = 0; k < 2; ++k) {
                    const std::size_t read = k == 1 - p && !first ? given - given_handed : 0;
                    at_least(*queues[k], std::max(queue_capacity, read) * sizeof(dw::Item));
                    at_least(*handed[k], std::max(handed_capacity, k == 1 - p ? given_handed : 0) * sizeof(dw::Handed));
                    at_least(*handed_lines[k],
                             std::max(lines_capacity, k == 1 - p ? given_lines : 0) * sizeof(dw::Pending));
                }
#if 0
                // The full rooms' recovery (walk_arrays.hpp).
                at_least(dev_skipped, std::max(given, queue_capacity + handed_capacity) * sizeof(int));
#endif
                held(0);
                run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
                run.exit_capacity = capacity;
                run.queue_capacity = queue_capacity;
#if 0
                // The full rooms' recovery (walk_arrays.hpp).
                run.skipped = reinterpret_cast<int*>(dev_skipped.data);
#endif
                for (int k = 0; k < WalkStructures::WALK_SLOTS; ++k) {
                    const int q = k < 2 ? k : p;
                    dw::Run r = run;
                    r.state = states + q;
                    r.before = k < 2 ? states + (1 - q) : nullptr;
                    r.works = k < 2 ? 0 : static_cast<int>(given);
                    r.handed = k < 2 ? 0 : static_cast<int>(given_handed);
                    r.queue_in = k == 2 && first ? nullptr : reinterpret_cast<const dw::Item*>(queues[1 - q]->data);
                    r.queue_out = reinterpret_cast<dw::Item*>(queues[q]->data);
                    r.handed_in = reinterpret_cast<const dw::Handed*>(handed[1 - q]->data);
                    r.handed_out = reinterpret_cast<dw::Handed*>(handed[q]->data);
                    r.handed_lines_in = reinterpret_cast<const dw::Pending*>(handed_lines[1 - q]->data);
                    r.handed_lines_out = reinterpret_cast<dw::Pending*>(handed_lines[q]->data);
                    structures.set_walks(r, k, stream);
                }
            };
            // The host's page-locked copies of the launches' states, and an event at each launch's end, by turns.
            // Then the totals of the starting lines' plans.
            dw::PinnedBlock seen_states;
            Layout seen_layout;
            const std::size_t at_states = seen_layout.place<dw::WalkState>(LAUNCHES_AHEAD),
                              at_seen_totals = seen_layout.place<dw::PlanTotals>(1);
            seen_states.allocate(seen_layout.size);
            const dw::PlanTotals* const seen_totals =
                reinterpret_cast<const dw::PlanTotals*>(seen_states.data + at_seen_totals);
            dw::WalkState* const seen_state = reinterpret_cast<dw::WalkState*>(seen_states.data + at_states);
            const dw::Events ends(LAUNCHES_AHEAD);
            grow(first_exits(extent.lines));
            {
                const auto t_alloc = Clock::now();
                set_launches(0, n_in, 0, 0, true);
                alloc_ms += ms_since(t_alloc);
            }
            // The starting lines planned and drawn on the device, put on the stream once the host has made the
            // launches ready: the launches follow them on the device with no wait for the host. The plans' totals come
            // to the host with the first launch's state.
            check(cudaEventRecord(plan.begin, stream), "cudaEventRecord");
            dw::LinePlan line_plan{};
            line_plan.pieces = resident.pieces;
            line_plan.piece_count = resident.piece_count;
            line_plan.entries = n_entries;
            line_plan.cells = resident.cells;
            line_plan.faces = resident.line_faces;
            line_plan.l_p = counts.l_p;
            line_plan.l_d = counts.l_d;
            line_plan.stream = counts.stream;
            line_plan.sliver = numerics().piece_polygon_sliver;
            line_plan.strata_room = static_cast<long long>(extent.strata);
            line_plan.fan_room = static_cast<long long>(extent.fan);
            line_plan.lines_room = static_cast<long long>(extent.lines);
            line_plan.strata_first = reinterpret_cast<int*>(dev_in.data + blocks.at_strata_first);
            line_plan.fan_first = reinterpret_cast<int*>(dev_in.data + blocks.at_fan_first);
            line_plan.line_start = reinterpret_cast<int*>(dev_in.data + blocks.at_line_start);
            line_plan.totals = reinterpret_cast<dw::PlanTotals*>(dev_in.data + blocks.at_totals);
            line_plan.line_pieces = reinterpret_cast<dw::LinePiece*>(dev_in.data + blocks.at_line_pieces);
            line_plan.strata = reinterpret_cast<dw::LineStratum*>(dev_in.data + blocks.at_strata);
            line_plan.fan = reinterpret_cast<dw::LineFan*>(dev_in.data + blocks.at_fan);
            dw::plan_start_lines(line_plan, dev_in.data + blocks.at_scratch, blocks.scratch_bytes, stream);
            check(cudaMemcpyAsync(seen_states.data + at_seen_totals, line_plan.totals, sizeof(dw::PlanTotals),
                                  cudaMemcpyDeviceToHost, stream),
                  "copy from the device");
            check(cudaEventRecord(plan.end, stream), "cudaEventRecord");
            check(cudaEventRecord(draw.begin, stream), "cudaEventRecord");
            dw::LineDraw line_draw{};
            line_draw.pieces = line_plan.line_pieces;
            line_draw.piece_count = resident.piece_count;
            line_draw.threads = resident.threads;
            line_draw.l_d = counts.l_d;
            line_draw.strata = line_plan.strata;
            line_draw.fan = line_plan.fan;
            line_draw.faces = resident.line_faces;
            line_draw.line_start = line_plan.line_start;
            line_draw.lines = reinterpret_cast<dw::StartLine*>(dev_in.data + blocks.at_lines);
            dw::draw_start_lines(line_draw, stream);
            check(cudaGetLastError(), "the starting lines");
            check(cudaEventRecord(draw.end, stream), "cudaEventRecord");

            // The lines' counts and the ledgers are sums the threads add to.
            check(cudaMemsetAsync(dev_out.data, 0, out.size, stream), "cudaMemset");
            check(cudaEventRecord(walk.begin, stream), "cudaEventRecord");
            int launches = 1;
            unsigned long long queued_most = 0;
            // Launches put on the stream (`issued`, the next of parity issued % 2) and read by the host (`seen`); the
            // works of the launch `seen`, and whether the next put is one the host gives.
            long issued = 0, seen = 0;
            std::size_t works = n_in;
            bool given = true, done = false;
#if 0
            // The full rooms' recovery (walk_arrays.hpp).
            // Of `works` the handed walks, their lines, and whether the launch `seen` is the first.
            std::size_t works_handed = 0, works_lines = 0;
            bool first = true;
#endif
            while (!done) {
                while (issued < seen + LAUNCHES_AHEAD) {
                    const int p = static_cast<int>(issued % 2);
                    check(cudaMemsetAsync(states + p, 0, sizeof(dw::WalkState), stream), "cudaMemset");
                    structures.launch_walks(given ? 2 : p,
                                            static_cast<int>(given ? works : queue_capacity + handed_capacity), stream);
                    check(cudaGetLastError(), "the walks' launch");
                    const std::size_t at = static_cast<std::size_t>(issued % LAUNCHES_AHEAD);
                    check(cudaMemcpyAsync(seen_state + at, states + p, sizeof(dw::WalkState), cudaMemcpyDeviceToHost,
                                          stream),
                          "copy from the device");
                    check(cudaEventRecord(ends[at], stream), "cudaEventRecord");
                    given = false;
                    ++issued;
                }
                const std::size_t at = static_cast<std::size_t>(seen % LAUNCHES_AHEAD);
                check(cudaEventSynchronize(ends[at]), "the walks");
                if (seen == 0 && seen_totals->over != 0) {
                    const dw::PlanTotals totals = *seen_totals;
                    check(cudaStreamSynchronize(stream), "the walks");
                    return totals;
                }
                const dw::WalkState state = seen_state[at];
#if 0
                // The full rooms' recovery (walk_arrays.hpp).
                const int pf = static_cast<int>(seen % 2);
                const std::size_t put_lines = std::min<std::size_t>(state.handed_lines, lines_capacity);
#endif
                ++seen;
#if 0
                // The full rooms' recovery (walk_arrays.hpp).
                if (state.parked > park_capacity) {
                    throw std::runtime_error(
                        "the walks parked more lines than the room of the threads running at once");
                }
#endif
                queued_most = std::max(queued_most, state.queued);
                const std::size_t put = std::min<std::size_t>(state.queued, queue_capacity);
                const std::size_t put_handed = std::min<std::size_t>(state.handed, handed_capacity);
                if (state.full == 0) {
                    // The next launch's works: the handed walks and the queued lines.
                    works = put + put_handed;
#if 0
                    // The full rooms' recovery (walk_arrays.hpp).
                    works_handed = put_handed;
                    works_lines = put_lines;
                    first = false;
#endif
                    if (works == 0) {
                        done = true;
                    } else {
                        ++launches;
                    }
                    continue;
                }
                // Full: lines were lost. The launches put after it end before their memory goes.
                check(cudaStreamSynchronize(stream), "the walks");
                throw std::runtime_error(
                    std::string("device_walks: the walks outgrew their room of ") +
                    (state.full & dw::FULL_EXITS
                         ? "exits (" + std::to_string(capacity) + ", two a starting line)"
                         : "queued lines (" + std::to_string(queue_capacity) + ", an eighth of the in-entries)") +
                    "; the recovery that grows it is disabled (walk_arrays.hpp)");
#if 0
       // The full rooms' recovery (walk_arrays.hpp).
       // Full: the launches after it stopped; every exit below the room written; the handed and kept walks,
       // and the queued, parked and kept lines, the next launch's works.
                const auto t_alloc = Clock::now();
                unsigned long long count = 0;
                check(cudaMemcpyAsync(&count, run.exit_count, sizeof count, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                std::vector<dw::Item> items(put + state.parked);
                std::vector<dw::Handed> walks(put_handed), was_handed(works_handed);
                std::vector<dw::Pending> lines(put_lines), was_lines(works_lines);
                std::vector<int> skipped(state.skipped);
                check(cudaMemcpyAsync(items.data(), queues[pf]->data, put * sizeof(dw::Item), cudaMemcpyDeviceToHost,
                                      stream),
                      "copy from the device");
                check(cudaMemcpyAsync(items.data() + put, dev_parked.data, state.parked * sizeof(dw::Item),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(walks.data(), handed[pf]->data, put_handed * sizeof(dw::Handed),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(lines.data(), handed_lines[pf]->data, put_lines * sizeof(dw::Pending),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(skipped.data(), dev_skipped.data, skipped.size() * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                std::vector<dw::Item> was;
                if (!first) {
                    was.resize(works - works_handed);
                    check(cudaMemcpyAsync(was.data(), queues[1 - pf]->data, was.size() * sizeof(dw::Item),
                                          cudaMemcpyDeviceToHost, stream),
                          "copy from the device");
                }
                check(cudaMemcpyAsync(was_handed.data(), handed[1 - pf]->data, works_handed * sizeof(dw::Handed),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(was_lines.data(), handed_lines[1 - pf]->data, works_lines * sizeof(dw::Pending),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                // The first launch's works kept are in-entries: where their lines start.
                std::vector<int> line_start(first && state.skipped > 0 ? n_in + 1 : 0);
                check(cudaMemcpyAsync(line_start.data(), run.line_start, line_start.size() * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaStreamSynchronize(stream), "the queue");
                made = std::min<unsigned long long>(count, capacity);
                for (const int w : skipped) {
                    const std::size_t k = static_cast<std::size_t>(w);
                    if (first) {
                        const int start = line_start[k];
                        items.push_back(dw::Item{dw::Pending{}, w, start, line_start[k + 1] - start, 0});
                    } else if (k < works_handed) {
                        // A walk kept, its lines put after the handed ones.
                        dw::Handed h = was_handed[k];
                        const auto from = was_lines.begin() + h.first;
                        h.first = static_cast<int>(lines.size());
                        lines.insert(lines.end(), from, from + h.top);
                        walks.push_back(h);
                    } else {
                        items.push_back(was[k - works_handed]);
                    }
                }
                if (state.full & dw::FULL_QUEUE) {
                    queue_capacity *= 2;
                }
                if (state.full & dw::FULL_EXITS) {
                    grow(2 * capacity);
                }
                // The next launch, of parity p, reads queues[1 - p] and handed[1 - p].
                const int p = static_cast<int>(issued % 2);
                works = walks.size() + items.size();
                works_handed = walks.size();
                works_lines = lines.size();
                first = false;
                given = true;
                set_launches(p, works, works_handed, works_lines, false);
                check(cudaMemcpyAsync(queues[1 - p]->data, items.data(), items.size() * sizeof(dw::Item),
                                      cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaMemcpyAsync(handed[1 - p]->data, walks.data(), walks.size() * sizeof(dw::Handed),
                                      cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaMemcpyAsync(handed_lines[1 - p]->data, lines.data(), lines.size() * sizeof(dw::Pending),
                                      cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaMemcpyAsync(run.exit_count, &made, sizeof made, cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaStreamSynchronize(stream), "the walks' room");
                ++launches;
                seen = issued;
                alloc_ms += ms_since(t_alloc);
#endif
            }
            // The launches after the last one walked nothing; every exit below the room written, their count on the
            // device (a launch that found the room full was read above): the exits are put in order behind them on
            // the stream, and the work that follows behind that, the host not waiting.
            run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
            const dw::PlanTotals totals = *seen_totals;
            const std::size_t n_lines = static_cast<std::size_t>(totals.lines);
            held(dw::order_exits(run, n_lines, capacity, stream));
            check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
            // The queues let go on the stream (their memory taken again only by work behind the walks).
            queue_a.release();
            queue_b.release();
            handed_a.release();
            handed_b.release();
            lines_a.release();
            lines_b.release();
#if 0
            // The full rooms' recovery (walk_arrays.hpp).
            dev_parked.release();
            dev_skipped.release();
#endif
            const Real run_ms = ms_since(t_run);
            dw::WalkedRun walked;
            walked.jobs = &jobs;
            walked.stream = stream;
            walked.entry_first = resident.entry_first;
            walked.cell_of_entry = resident.cell_of_entry;
            walked.line_pieces = line_plan.line_pieces;
            walked.entries = n_entries;
            walked.lines = n_lines;
            walked.run = run;
            walked.exits = reinterpret_cast<const dw::Exit*>(dev_exits.data);
            walked.exit_room = capacity;
            walked.made_count = run.exit_count;
            walked.out = dev_out.data;
            walked.out_size = out.size;
            walked.held = dev_in.size + dev_out.size + dev_exits.size + dev_state.size;
            walked.peak = &peak;
            if (times) {
                times->prepare += prepare_ms;
                times->device += device_alloc_ms + alloc_ms + run_ms;
                times->allocate += device_alloc_ms + alloc_ms;
                times->launches = std::max(times->launches, launches);
                times->threads = n_entries;
                times->queued_most = std::max(times->queued_most, static_cast<long>(queued_most));
            }
            then(walked);
            // The device's times, once the walks have ended (the work behind them may not have waited).
            check(cudaEventSynchronize(walk.end), "the walks");
            if (times) {
                times->plan += plan.elapsed();
                times->lines += draw.elapsed();
                times->walk += walk.elapsed();
                times->device_bytes = std::max<long long>(times->device_bytes, static_cast<long long>(peak));
            }
            return totals;
        }


    }  // namespace

    namespace device_walk {

        std::vector<FieldWalks> download_walks(WalkedRun& w, DeviceWalkTimes* times) {
            const std::span<const int> entry_first = w.entry_first, cell_of_entry = w.cell_of_entry;
            const long n_cells = static_cast<long>(w.jobs->size());
            // The exits' count and where each in-entry's lines start, the walks waited for.
            std::vector<int> line_start(static_cast<std::size_t>(w.entries) + 1);
            check(cudaMemcpyAsync(line_start.data(), w.run.line_start, line_start.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            unsigned long long made = 0;
            check(cudaMemcpyAsync(&made, w.made_count, sizeof made, cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaStreamSynchronize(w.stream), "the walks");
            const auto at_out = [&](const void* p) {
                return static_cast<std::size_t>(static_cast<const char*>(p) - w.out);
            };
            const auto t_alloc = Clock::now();
            HostBlock host_out, host_exits;
            host_out.allocate(w.out_size);
            host_exits.allocate(static_cast<std::size_t>(made) * sizeof(Exit));
            const Real alloc_ms = ms_since(t_alloc);
            const auto t_run = Clock::now();
            Timer download;
            check(cudaEventRecord(download.begin, w.stream), "cudaEventRecord");
            check(cudaMemcpyAsync(host_out.data, w.out, w.out_size, cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaMemcpyAsync(host_exits.data, w.exits, static_cast<std::size_t>(made) * sizeof(Exit),
                                  cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaEventRecord(download.end, w.stream), "cudaEventRecord");
            check(cudaStreamSynchronize(w.stream), "the copies back");
            const Real run_ms = ms_since(t_run);
            const std::size_t at_exits_after = at_out(w.run.exits_after), at_landed = at_out(w.run.landed_after),
                              at_passes = at_out(w.run.passes_after), at_blocks = at_out(w.run.blocks_after),
                              at_ledgers = at_out(w.run.ledgers);
            // The walks by cell, each entry's exits in their order.
            nvtxRangePushA("unpack");
            const auto t_unpack = Clock::now();
            const int* exits_after = reinterpret_cast<const int*>(host_out.data + at_exits_after);
            const V3* landed = reinterpret_cast<const V3*>(host_out.data + at_landed);
            const int* passes = reinterpret_cast<const int*>(host_out.data + at_passes);
            const int* blocks = reinterpret_cast<const int*>(host_out.data + at_blocks);
            const Ledger* ledgers = reinterpret_cast<const Ledger*>(host_out.data + at_ledgers);
            const Exit* exits = reinterpret_cast<const Exit*>(host_exits.data);
            std::vector<FieldWalks> walks(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                FieldWalks& w = walks[static_cast<std::size_t>(c)];
                const int e0 = entry_first[static_cast<std::size_t>(c)],
                          e1 = entry_first[static_cast<std::size_t>(c) + 1];
                const std::size_t n = static_cast<std::size_t>(e1 - e0);
                const int l0 = line_start[static_cast<std::size_t>(e0)], l1 = line_start[static_cast<std::size_t>(e1)];
                w.line_start.resize(n + 1);
                w.exit_start.resize(n + 1);
                w.exit_start[0] = 0;
                for (std::size_t i = 0; i <= n; ++i) {
                    w.line_start[i] = line_start[static_cast<std::size_t>(e0) + i] - l0;
                    if (i < n) {
                        w.exit_start[i + 1] = w.exit_start[i] + ledgers[static_cast<std::size_t>(e0) + i].exits;
                    }
                }
                w.exits.resize(static_cast<std::size_t>(w.exit_start[n]));
                w.reach.resize(w.exits.size());
                w.exits_after.assign(exits_after + l0, exits_after + l1);
                w.landed_after.resize(static_cast<std::size_t>(l1 - l0));
                for (int li = l0; li < l1; ++li) {
                    const V3 x = landed[li];
                    w.landed_after[static_cast<std::size_t>(li - l0)] = {x.x, x.y, x.z};
                }
                w.passes_after.assign(passes + l0, passes + l1);
                w.blocks_after.assign(blocks + l0, blocks + l1);
                w.absorbed.resize(n);
                w.cut.resize(n);
                w.lost.resize(n);
                w.unresolved.resize(n);
                w.answers.resize(n);
                w.events.resize(n);
                w.draws.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const Ledger& L = ledgers[static_cast<std::size_t>(e0) + i];
                    w.absorbed[i] = {L.absorbed.x, L.absorbed.y, L.absorbed.z};
                    w.cut[i] = {L.cut.x, L.cut.y, L.cut.z};
                    w.lost[i] = {L.lost.x, L.lost.y, L.lost.z};
                    w.unresolved[i] = {L.unresolved.x, L.unresolved.y, L.unresolved.z};
                    w.answers[i] = static_cast<long>(L.answers);
                    w.events[i] = static_cast<long>(L.events);
                    w.draws[i] = static_cast<long>(L.draws);
                }
            }
            // The exits to their places (a counting sort by entry and order: every place of an in-entry's last walk is
            // written once).
            const long n_made = static_cast<long>(made);
#pragma omp parallel for schedule(static)
            for (long k = 0; k < n_made; ++k) {
                const Exit& x = exits[k];
                const std::size_t c = static_cast<std::size_t>(cell_of_entry[static_cast<std::size_t>(x.entry)]);
                FieldWalks& w = walks[c];
                const std::size_t i = static_cast<std::size_t>(x.entry - entry_first[c]);
                const std::size_t at = static_cast<std::size_t>(w.exit_start[i] + x.seq);
                BuiltExit& b = w.exits[at];
                b.out = x.out;
                b.face = x.face;
                b.st = {x.st.x, x.st.y};
                b.direction = {x.direction.x, x.direction.y, x.direction.z};
                b.weight = {x.weight.x, x.weight.y, x.weight.z};
                b.start = x.start;
                b.key = x.key;
                b.field_law = x.field_law != 0;
                w.reach[at] = x.reach;
            }
            const Real unpack_ms = ms_since(t_unpack);
            nvtxRangePop();
            if (times) {
                times->device += alloc_ms + run_ms;
                times->allocate += alloc_ms;
                times->unpack += unpack_ms;
                times->download += download.elapsed();
                for (const FieldWalks& fw : walks) {
                    times->exits += static_cast<long>(fw.exits.size());
                }
            }
            return walks;
        }

        void walk_cells(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                        const WalkInputs& inputs, const FieldBuildCounts& counts, DeviceWalkTimes* times,
                        const std::function<void(WalkedRun&)>& then) {
            if (structures.cells() != jobs.size() || inputs.cells() != jobs.size()) {
                throw std::invalid_argument("device_walks: the structures are not of the run's cells");
            }
            for (std::size_t c = 0; c < jobs.size(); ++c) {
                if (structures.pieces(c) != static_cast<std::size_t>(jobs[c].region->piece_count)) {
                    throw std::invalid_argument("device_walks: the structures are not of the run's cells");
                }
            }
            if (counts.l_p < 1 || counts.l_d < 1) {
                throw std::invalid_argument("device_walks: the counts must be at least 1");
            }
            const ResidentInputs& r = inputs.arrays();
            RunExtent extent =
                most_extent(r.cell_of_entry.size(), static_cast<std::size_t>(r.piece_count), r.fan_most, counts);
            const PlanTotals totals = walk_run(jobs, structures, inputs, counts, extent, times, then);
            if (totals.over == 0) {
                return;
            }
            // The plans past a room (nothing walked): again in the room they take.
            if (totals.strata < 0 || totals.fan < 0 || totals.lines < 0) {
                throw std::invalid_argument("device_walks: the starting lines outgrow an int's numbering");
            }
            extent.strata = static_cast<std::size_t>(totals.strata);
            extent.fan = static_cast<std::size_t>(totals.fan);
            extent.lines = static_cast<std::size_t>(totals.lines);
            walk_run(jobs, structures, inputs, counts, extent, times, then);
        }

    }  // namespace device_walk

    std::vector<FieldWalks> device_walks(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                                         const WalkInputs& inputs, const FieldBuildCounts& counts,
                                         DeviceWalkTimes* times) {
        std::vector<FieldWalks> walks;
        dw::walk_cells(jobs, structures, inputs, counts, times,
                       [&](dw::WalkedRun& w) { walks = dw::download_walks(w, times); });
        return walks;
    }

    WalkRoom reserve_device_walks(const std::vector<DeviceWalkCell>& cells,
                                  [[maybe_unused]] const WalkStructures& structures, const FieldBuildCounts& counts) {
        const auto t0 = Clock::now();
        std::size_t entries = 0, pieces = 0, fan = 0;
        for (const DeviceWalkCell& job : cells) {
            entries += static_cast<std::size_t>(job.entries->in_count());
            pieces += job.entries->pieces.size();
            fan += dw::fan_most(*job.entries);
        }
        const RunExtent x = most_extent(entries, pieces, fan, counts);
        const RunBlocks blocks(x);
        const std::size_t exits = first_exits(x.lines);
        // The run's blocks as it takes them, each rounded up to 64 KiB (room for the pool's alignment of a block): its
        // input and output blocks, its exits' first room, its two states, its two queues,
        // its two rooms of handed walks and of their lines, and the exits' order.
        const std::size_t sizes[] = {blocks.in.size,
                                     blocks.out.size,
                                     exits * sizeof(dw::Exit),
                                     2 * sizeof(dw::WalkState),
#if 0
                                     // The full rooms' recovery (walk_arrays.hpp).
                                     static_cast<std::size_t>(structures.resident_threads()) * dw::PARK_ROOM *
                                         sizeof(dw::Item),
                                     std::max(x.entries, 2 * first_queue(x.entries)) * sizeof(int),
#endif
                                     first_queue(x.entries) * sizeof(dw::Item),
                                     first_queue(x.entries) * sizeof(dw::Item),
                                     first_queue(x.entries) * sizeof(dw::Handed),
                                     first_queue(x.entries) * sizeof(dw::Handed),
                                     dw::HANDED_LINES * first_queue(x.entries) * sizeof(dw::Pending),
                                     dw::HANDED_LINES * first_queue(x.entries) * sizeof(dw::Pending),
                                     dw::order_bytes(x.entries, x.lines, exits)};
        constexpr std::size_t GRANULE = std::size_t{64} << 10;
        WalkRoom room;
        room.exits = exits;
        for (const std::size_t b : sizes) {
            room.bytes += (b + GRANULE - 1) / GRANULE * GRANULE;
        }
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        dw::kept_pool();
        {
            PoolBlock all(stream);
            all.allocate(room.bytes);
        }
        check(cudaStreamSynchronize(stream), "the walks' room");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        room.ms = ms_since(t0);
        return room;
    }

}  // namespace bolt
