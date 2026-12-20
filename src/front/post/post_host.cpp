// The host side of the field parts made on the device. Beside the walks, on a thread of its own: the run's numbering
// of the cells, pieces and entries, copied up on a second stream, where the pieces' sub-cells and start grids are made
// from the walk's polygons (piece_grids.cu) while the walks run. Once walked, the whole post is put on the walks'
// stream with no wait of the host: its work arrays and the product's room from the device's kept pool, the pooled grids
// in a room bounded before their sides are known (made again in their exact room, rarely, when outgrown). The host
// waits once, for the in-entries' starts; the product, made on the device in the host's types, comes down through
// page-locked slots in turn and is appended by cell to each cell's part.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#include "bolt/frontend/triangles/optix/post/device_fields.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_inputs.hpp"
#include "bolt/unified/ray_share.hpp"
#include "../device_memory.hpp"
#include "device_product.hpp"
#include "post_arrays.hpp"
#include "../walk/resident_inputs.hpp"
#include "../walk/walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::Clock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;
        using dw::PoolBlock;

        // The slots of the product's way down and the bytes of each: a slot is copied into while the host appends
        // from the others.
        constexpr int DOWN_SLOTS = 4;
        constexpr std::size_t SLOT_BYTES = std::size_t{2} << 20;

        // The post's arrays the host makes: by cell its numbering and counts; by piece, in-entry and out-entry
        // (run-wide) what the device reads; the start grids' cuts' number.
        struct HostPost {
            std::vector<dw::PostCell> cells;
            std::vector<dw::PostPiece> pieces;
            std::vector<int> in_piece, in_square, out_piece, out_square;
            int start_cuts = 0;
            long long tables = 0;
            int pooled = 0, own = 0;
        };

        // The side of the grid a piece's lines start in: from its in-entries' lines (entry_lines: l_d^2 a stratum).
        int start_side(int strata, int K, const FieldBuildCounts& counts) {
            return grid_side(static_cast<Real>(K) * K * static_cast<Real>(strata) * counts.l_d * counts.l_d, 4);
        }

        HostPost host_post(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts) {
            HostPost h;
            const long n_cells = static_cast<long>(jobs.size());
            const std::size_t nc = static_cast<std::size_t>(n_cells);
            // By cell: its pieces' start grids' sides, its start cuts and outcome tables in all; then the run's
            // numbering of the cells (on one thread: the walks' host work runs beside it).
            std::vector<std::vector<int>> sides(nc);
            std::vector<long long> cell_cuts(nc, 0), cell_tables(nc, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                const int classes = 2 + static_cast<int>(jobs[c].geometry->faces.size());
                if (classes > dw::MAX_CLASSES) {
                    throw std::invalid_argument("device_fields: a cell has more faces than the device's tables hold");
                }
            }
            for (long c = 0; c < n_cells; ++c) {
                const std::size_t cc = static_cast<std::size_t>(c);
                const DeviceWalkCell& job = jobs[cc];
                const CellEntries& entries = *job.entries;
                const int classes = 2 + static_cast<int>(job.geometry->faces.size());
                const std::vector<int> strata = field_strata(*job.geometry, entries, counts.l_p);
                sides[cc].resize(entries.pieces.size());
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    const int side = start_side(strata[p], job.geometry->K, counts);
                    sides[cc][p] = side;
                    cell_cuts[cc] += 2 * (side - 1);
                    cell_tables[cc] += 4LL * side * side * classes;
                }
            }
            std::vector<int> piece_first(nc + 1, 0), out_first(nc + 1, 0), pooled_first(nc + 1, 0),
                own_first(nc + 1, 0), entry_first(nc + 1, 0);
            std::vector<long long> cut_first(nc + 1, 0), table_first(nc + 1, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                const CellEntries& entries = *jobs[c].entries;
                const int slots = static_cast<int>(jobs[c].geometry->faces.size()) + 1;
                const int n_pieces = static_cast<int>(entries.pieces.size());
                piece_first[c + 1] = piece_first[c] + n_pieces;
                out_first[c + 1] = out_first[c] + entries.out_count();
                entry_first[c + 1] = entry_first[c] + entries.in_count();
                pooled_first[c + 1] = pooled_first[c] + n_pieces * slots;
                own_first[c + 1] = own_first[c] + entries.out_count() * slots;
                cut_first[c + 1] = cut_first[c] + cell_cuts[c];
                table_first[c + 1] = table_first[c] + cell_tables[c];
            }
            if (table_first.back() > 2147483647LL || cut_first.back() > 2147483647LL) {
                throw std::invalid_argument("device_fields: the run's outcome tables outgrow an int's numbering");
            }
            h.cells.resize(nc);
            h.pieces.resize(static_cast<std::size_t>(piece_first.back()));
            h.in_piece.resize(static_cast<std::size_t>(entry_first.back()));
            h.in_square.resize(h.in_piece.size());
            h.out_piece.resize(static_cast<std::size_t>(out_first.back()));
            h.out_square.resize(h.out_piece.size());
            for (long c = 0; c < n_cells; ++c) {
                const std::size_t cc = static_cast<std::size_t>(c);
                const CellEntries& entries = *jobs[cc].entries;
                const int faces = static_cast<int>(jobs[cc].geometry->faces.size());
                const int slots = faces + 1, classes = 2 + faces;
                h.cells[cc] = {piece_first[cc], out_first[cc], pooled_first[cc], own_first[cc], slots, classes};
                for (std::size_t i = 0; i < entries.in_ref.size(); ++i) {
                    const EntryRef& r = entries.in_ref[i];
                    const std::size_t e = static_cast<std::size_t>(entry_first[cc]) + i;
                    h.in_piece[e] = piece_first[cc] + r.piece;
                    h.in_square[e] = r.square;
                }
                for (std::size_t i = 0; i < entries.out_ref.size(); ++i) {
                    const EntryRef& r = entries.out_ref[i];
                    const std::size_t o = static_cast<std::size_t>(out_first[cc]) + i;
                    h.out_piece[o] = piece_first[cc] + r.piece;
                    h.out_square[o] = r.square;
                }
                long long cut = cut_first[cc], table = table_first[cc];
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    const EntryPiece& pc = entries.pieces[p];
                    const int side = sides[cc][p];
                    dw::PostPiece d{};
                    d.area = pc.area;
                    d.face = pc.face;
                    d.cell = static_cast<int>(c);
                    d.in_first = entry_first[cc] + entries.in_group[p].first;
                    d.start_side = side;
                    d.start_cut = static_cast<int>(cut);
                    d.table_first = static_cast<int>(table);
                    h.pieces[static_cast<std::size_t>(piece_first[cc]) + p] = d;
                    cut += 2 * (side - 1);
                    table += 4LL * side * side * classes;
                }
            }
            h.tables = table_first.back();
            h.pooled = pooled_first.back();
            h.own = own_first.back();
            h.start_cuts = static_cast<int>(cut_first.back());
            return h;
        }

        // The run's counts the post's blocks are laid out by.
        struct PostCounts {
            std::size_t cells = 0, entries = 0, outs = 0, pieces = 0, start_cuts = 0;
            long long tables = 0;
            int pooled = 0, own = 0;
        };

        PostCounts counts_of(const HostPost& h) {
            PostCounts n;
            n.cells = h.cells.size();
            n.entries = h.in_piece.size();
            n.outs = h.out_piece.size();
            n.pieces = h.pieces.size();
            n.start_cuts = static_cast<std::size_t>(h.start_cuts);
            n.tables = h.tables;
            n.pooled = h.pooled;
            n.own = h.own;
            return n;
        }

        // The run's inputs of the post on the device: the numbering and the pieces up, the start grids' cuts (made on
        // the device).
        struct InBlock {
            Layout in;
            std::size_t at_cells, at_pieces, at_in_piece, at_in_square, at_out_piece, at_out_square, up, at_cuts;
            explicit InBlock(const PostCounts& n) {
                at_cells = in.place<dw::PostCell>(n.cells);
                at_pieces = in.place<dw::PostPiece>(n.pieces);
                at_in_piece = in.place<int>(n.entries);
                at_in_square = in.place<int>(n.entries);
                at_out_piece = in.place<int>(n.outs);
                at_out_square = in.place<int>(n.outs);
                up = in.size;
                at_cuts = in.place<Real>(n.start_cuts);
            }
        };

        // The post's work arrays (zeroed before the post), for `made` exits of the walks.
        struct WorkBlock {
            Layout work;
            std::size_t at_exit_start, at_order, at_tables, at_fine, at_entry, at_hand_start, at_psum, at_psq, at_side,
                at_cut_first, at_bin_first, at_own_has, at_own_slot, at_outgrown, scratch_bytes, at_scratch;
            WorkBlock(const PostCounts& n, std::size_t made) {
                const std::size_t n_e = n.entries;
                const std::size_t n_pooled = static_cast<std::size_t>(n.pooled),
                                  n_own = static_cast<std::size_t>(n.own);
                at_exit_start = work.place<int>(n_e + 1);
                at_order = work.place<int>(made);
                at_tables = work.place<Real>(static_cast<std::size_t>(n.tables));
                at_fine = work.place<unsigned int>(4 * n.pieces);
                at_entry = work.place<dw::EntryProduct>(n_e);
                at_hand_start = work.place<int>(n_e + 1);
                at_psum = work.place<Real>(n_pooled);
                at_psq = work.place<Real>(n_pooled);
                at_side = work.place<int>(n_pooled);
                at_cut_first = work.place<long long>(n_pooled + 1);
                at_bin_first = work.place<long long>(n_pooled + 1);
                at_own_has = work.place<int>(n_own + 1);
                at_own_slot = work.place<int>(n_own + 1);
                at_outgrown = work.place<int>(1);
                scratch_bytes = std::max(dw::post_scan_bytes(std::max(static_cast<int>(n_e), n.own)),
                                         dw::pooled_scan_bytes(n.pooled));
                at_scratch = work.place<char>(scratch_bytes);
            }
        };

        // The pooled grids' cuts and measures (`room` each), their counts (`room`), the own sums and the cells'
        // totals (zeroed: from `up` to `at_p_exits`), the hand-on lists and the product (written whole), for at
        // most `made` exits: an own beam with lines has a field-law exit, as has each place of a hand-on list.
        struct GridBlock {
            Layout grid;
            std::size_t at_grid_cuts, at_measure, up, at_bins, at_bin_sum, at_bin_square, at_own, at_totals, at_p_exits,
                at_hand_out, at_hand_value, at_p_beam, at_p_beam_side, at_p_absorbed, at_p_cut, at_p_lost,
                at_p_unresolved, at_p_column_se, at_p_rays, at_p_answers, at_p_spread, at_p_spread_noise, at_p_fine,
                at_p_fine_noise, at_p_holes, at_p_side;
            GridBlock(const PostCounts& n, std::size_t room, std::size_t made) {
                const std::size_t n_e = n.entries;
                const std::size_t n_pooled = static_cast<std::size_t>(n.pooled),
                                  n_own = static_cast<std::size_t>(n.own);
                at_grid_cuts = grid.place<Real>(room);
                at_measure = grid.place<Real>(room);
                up = grid.size;
                at_bins = grid.place<Real>(room);
                at_bin_sum = grid.place<Real>(n_pooled);
                at_bin_square = grid.place<Real>(n_pooled);
                at_own = grid.place<Real>(dw::OWN_SUMS * std::min(n_own, made));
                at_totals = grid.place<unsigned long long>(dw::CELL_TOTALS * n.cells);
                at_p_exits = grid.place<dw::ProductExit>(made);
                at_hand_out = grid.place<int>(made);
                at_hand_value = grid.place<Real>(made);
                at_p_beam = grid.place<dw::ProductBeam>(n_own);
                at_p_beam_side = grid.place<int>(n_own);
                at_p_absorbed = grid.place<dw::V3>(n_e);
                at_p_cut = grid.place<dw::V3>(n_e);
                at_p_lost = grid.place<dw::V3>(n_e);
                at_p_unresolved = grid.place<dw::V3>(n_e);
                at_p_column_se = grid.place<dw::V3>(n_e);
                at_p_rays = grid.place<int>(n_e);
                at_p_answers = grid.place<long long>(n_e);
                at_p_spread = grid.place<Real>(n_e);
                at_p_spread_noise = grid.place<Real>(n_e);
                at_p_fine = grid.place<Real>(n_e);
                at_p_fine_noise = grid.place<Real>(n_e);
                at_p_holes = grid.place<Real>(n_e);
                at_p_side = grid.place<int>(n_e);
            }
        };

        // The room of the pooled grids' cuts and of their cells for at most `made` exits: a beam's grid has side^2
        // <= max(4, n_eff / CHI_SQUARE_MIN_EXPECTED) cells (grid_side) and 2 (side - 1) <= side^2 cuts, its n_eff is
        // at most its field-law exits, and the beams with exits are at most min(pooled, made) (n_eff's rounding is
        // the device's to catch: grid_totals).
        std::size_t grid_room(const PostCounts& n, std::size_t made) {
            const std::size_t beams = std::min(static_cast<std::size_t>(n.pooled), made);
            return 4 * beams + static_cast<std::size_t>(std::ceil(static_cast<Real>(made) / CHI_SQUARE_MIN_EXPECTED));
        }

        // The device's product lies as the host's types do (copied byte for byte).
        static_assert(sizeof(dw::ProductExit) == sizeof(BuiltExit) &&
                      offsetof(dw::ProductExit, out) == offsetof(BuiltExit, out) &&
                      offsetof(dw::ProductExit, face) == offsetof(BuiltExit, face) &&
                      offsetof(dw::ProductExit, st) == offsetof(BuiltExit, st) &&
                      offsetof(dw::ProductExit, direction) == offsetof(BuiltExit, direction) &&
                      offsetof(dw::ProductExit, weight) == offsetof(BuiltExit, weight) &&
                      offsetof(dw::ProductExit, start) == offsetof(BuiltExit, start) &&
                      offsetof(dw::ProductExit, key) == offsetof(BuiltExit, key) &&
                      offsetof(dw::ProductExit, field_law) == offsetof(BuiltExit, field_law));
        static_assert(sizeof(dw::ProductBeam) == sizeof(BeamStat) &&
                      offsetof(dw::ProductBeam, spread) == offsetof(BeamStat, spread));
        static_assert(sizeof(dw::V3) == sizeof(Colour) && sizeof(long) == sizeof(long long));

        template <class T> T* in_block(char* base, std::size_t at) {
            return reinterpret_cast<T*>(base + at);
        }

        template <class T> void put(char* block, std::size_t at, const std::vector<T>& v) {
            if (!v.empty()) {
                std::memcpy(block + at, v.data(), v.size() * sizeof(T));
            }
        }

        // An array of the product on the device: its element's bytes, where each cell's part starts (cells + 1
        // places, in elements), and the cell's vector it goes to (room made for `n`; `n` elements appended).
        struct DownArray {
            const char* from = nullptr;
            std::size_t size = 0;
            std::vector<std::size_t> first;
            std::function<void(BuiltFieldPart&, std::size_t)> reserve;
            std::function<void(BuiltFieldPart&, const char*, std::size_t)> append;
        };

        template <class T, class Field>
        DownArray down_array(const T* from, const std::vector<std::size_t>& first, Field field) {
            DownArray a;
            a.from = reinterpret_cast<const char*>(from);
            a.size = sizeof(T);
            a.first = first;
            a.reserve = [field](BuiltFieldPart& b, std::size_t n) { field(b).reserve(n); };
            a.append = [field](BuiltFieldPart& b, const char* data, std::size_t n) {
                auto& v = field(b);
                using U = typename std::remove_reference_t<decltype(v)>::value_type;
                static_assert(sizeof(U) == sizeof(T), "the host's and the device's product differ");
                const U* d = reinterpret_cast<const U*>(data);
                v.insert(v.end(), d, d + n);
            };
            return a;
        }

        // A piece of an array in a slot: its first element and count, where it lies in the slot.
        struct DownPiece {
            std::size_t array, first, count, at;
        };

        // The arrays' pieces slot after slot, each slot at most SLOT_BYTES (an array a piece a slot at most, each
        // piece on a 64-byte boundary).
        std::vector<std::vector<DownPiece>> down_slots(const std::vector<DownArray>& arrays) {
            std::vector<std::vector<DownPiece>> slots(1);
            std::size_t at = 0;
            for (std::size_t a = 0; a < arrays.size(); ++a) {
                const std::size_t size = arrays[a].size, count = arrays[a].first.back();
                std::size_t done = 0;
                while (done < count) {
                    at = (at + 63) / 64 * 64;
                    if (at + size > SLOT_BYTES) {
                        slots.emplace_back();
                        at = 0;
                    }
                    const std::size_t n = std::min(count - done, (SLOT_BYTES - at) / size);
                    slots.back().push_back({a, done, n, at});
                    at += n * size;
                    done += n;
                }
            }
            if (slots.back().empty()) {
                slots.pop_back();
            }
            return slots;
        }
        // The arrays brought down through the page-locked slots `down` in turn, each slot's pieces appended to their
        // cells' builds while the device copies into the others.
        void bring_down(const std::vector<DownArray>& arrays, const std::vector<BuiltFieldPart*>& built, char* down,
                        cudaStream_t stream) {
            const std::size_t nc = built.size();
            const long n_cells = static_cast<long>(nc);
            dw::Events slot_down(DOWN_SLOTS);
            const std::vector<std::vector<DownPiece>> slots = down_slots(arrays);
            const auto copy_slot = [&](std::size_t k) {
                char* const to = down + (k % DOWN_SLOTS) * SLOT_BYTES;
                for (const DownPiece& piece : slots[k]) {
                    const DownArray& a = arrays[piece.array];
                    check(cudaMemcpyAsync(to + piece.at, a.from + piece.first * a.size, piece.count * a.size,
                                          cudaMemcpyDeviceToHost, stream),
                          "copy from the device");
                }
                check(cudaEventRecord(slot_down[k % DOWN_SLOTS], stream), "cudaEventRecord");
            };
            for (std::size_t k = 0; k < std::min<std::size_t>(DOWN_SLOTS, slots.size()); ++k) {
                copy_slot(k);
            }
            // Each cell's vectors given their room, one after another (the host's memory taken, not touched: its
            // pages are first touched by the appends, in parallel).
            for (std::size_t c = 0; c < nc; ++c) {
                for (const DownArray& a : arrays) {
                    a.reserve(*built[c], a.first[c + 1] - a.first[c]);
                }
            }
            struct Task {
                std::size_t array, cell, first, count;
                const char* data;
            };
            std::vector<Task> tasks;
            for (std::size_t k = 0; k < slots.size(); ++k) {
                check(cudaEventSynchronize(slot_down[k % DOWN_SLOTS]), "the product's slot");
                const char* const from = down + (k % DOWN_SLOTS) * SLOT_BYTES;
                tasks.clear();
                for (const DownPiece& piece : slots[k]) {
                    const DownArray& a = arrays[piece.array];
                    const std::size_t end = piece.first + piece.count;
                    std::size_t c = static_cast<std::size_t>(
                        std::upper_bound(a.first.begin(), a.first.end(), piece.first) - a.first.begin() - 1);
                    for (; c < nc && a.first[c] < end; ++c) {
                        const std::size_t lo = std::max(a.first[c], piece.first), hi = std::min(a.first[c + 1], end);
                        if (hi > lo) {
                            tasks.push_back(
                                {piece.array, c, lo, hi - lo, from + piece.at + (lo - piece.first) * a.size});
                        }
                    }
                }
                const long n_tasks = static_cast<long>(tasks.size());
#pragma omp parallel for schedule(dynamic, 1) if (n_cells > 1)
                for (long i = 0; i < n_tasks; ++i) {
                    const Task& task = tasks[static_cast<std::size_t>(i)];
                    arrays[task.array].append(*built[task.cell], task.data, task.count);
                }
                if (k + DOWN_SLOTS < slots.size()) {
                    copy_slot(k + DOWN_SLOTS);
                }
            }
        }

        // What the thread beside the walks makes: the post's arrays, their block on the device (copied up on the
        // second stream, the pieces' grids made there, `ready` recorded after), the host's room of the in-entries'
        // starts and the cells' totals, its page-locked slots of the product's way down.
        struct Prep {
            HostPost h;
            PoolBlock block;
            std::size_t device_bytes = 0;
            std::vector<int> exit_start, hand_start;
            std::vector<unsigned long long> totals;
            int outgrown = 0;
            dw::PinnedBlock down;
            const dw::PostCell* cells = nullptr;
            const dw::PostPiece* pieces = nullptr;
            const int *in_piece = nullptr, *in_square = nullptr, *out_piece = nullptr, *out_square = nullptr;
            const Real* start_cuts = nullptr;
            Real slots_ms = 0.0f, host_ms = 0.0f, upload_ms = 0.0f;
            std::exception_ptr error;
            explicit Prep(cudaStream_t side) : block(side) {}
        };

        void prepare(Prep& prep, const std::vector<DeviceWalkCell>& jobs, const WalkInputs& inputs,
                     const FieldBuildCounts& counts, cudaStream_t side, cudaEvent_t ready) {
            // First, while the walks' host work comes before their launches: the page-locked slots.
            nvtxRangePushA("post: slots");
            auto t0 = Clock::now();
            prep.down.allocate(DOWN_SLOTS * SLOT_BYTES);
            prep.slots_ms = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: host arrays");
            t0 = Clock::now();
            prep.h = host_post(jobs, counts);
            const HostPost& h = prep.h;
            prep.host_ms = ms_since(t0);
            nvtxRangePop();
            nvtxRangePushA("post: upload");
            t0 = Clock::now();
            const dw::ResidentInputs& walk = inputs.arrays();
            if (walk.cell_count != jobs.size()) {
                throw std::invalid_argument("device_fields: the walks' inputs are not of these cells");
            }
            const PostCounts n = counts_of(h);
            const InBlock ib(n);
            HostBlock host_in;
            host_in.allocate(ib.up);
            put(host_in.data, ib.at_cells, h.cells);
            put(host_in.data, ib.at_pieces, h.pieces);
            put(host_in.data, ib.at_in_piece, h.in_piece);
            put(host_in.data, ib.at_in_square, h.in_square);
            put(host_in.data, ib.at_out_piece, h.out_piece);
            put(host_in.data, ib.at_out_square, h.out_square);
            prep.block.allocate(ib.in.size);
            prep.device_bytes = prep.block.size;
            char* const b = prep.block.data;
            check(cudaMemcpyAsync(b, host_in.data, ib.up, cudaMemcpyHostToDevice, side), "copy to the device");
            dw::Post p{};
            p.cells = walk.cells;
            p.post_cells = in_block<dw::PostCell>(b, ib.at_cells);
            p.cell_count = static_cast<int>(n.cells);
            p.pieces = in_block<dw::PostPiece>(b, ib.at_pieces);
            p.piece_count = static_cast<int>(n.pieces);
            dw::post_pieces(p, in_block<dw::PostPiece>(b, ib.at_pieces), in_block<Real>(b, ib.at_cuts), side);
            check(cudaGetLastError(), "the pieces' grids");
            check(cudaEventRecord(ready, side), "cudaEventRecord");
            prep.cells = p.post_cells;
            prep.pieces = p.pieces;
            prep.in_piece = in_block<int>(b, ib.at_in_piece);
            prep.in_square = in_block<int>(b, ib.at_in_square);
            prep.out_piece = in_block<int>(b, ib.at_out_piece);
            prep.out_square = in_block<int>(b, ib.at_out_square);
            prep.start_cuts = in_block<Real>(b, ib.at_cuts);
            prep.exit_start.resize(n.entries + 1);
            prep.hand_start.resize(n.entries + 1);
            prep.totals.resize(dw::CELL_TOTALS * n.cells);
            // The copy up done before host_in is freed.
            check(cudaStreamSynchronize(side), "the post's arrays");
            prep.upload_ms = ms_since(t0);
            nvtxRangePop();
        }

    }  // namespace

    WalkRoom reserve_device_fields(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                   const FieldBuildCounts& counts) {
        const auto t0 = Clock::now();
        WalkRoom room = reserve_device_walks(cells, structures, counts);
        // The post's blocks for the walks' first room of exits, taken while the walks' room is held so that the pool
        // keeps both: its inputs, its work arrays, its grids' and product's room.
        PostCounts n;
        n.cells = cells.size();
        for (const DeviceWalkCell& job : cells) {
            const CellEntries& entries = *job.entries;
            const int slots = static_cast<int>(job.geometry->faces.size()) + 1, classes = slots + 1;
            n.entries += static_cast<std::size_t>(entries.in_count());
            n.outs += static_cast<std::size_t>(entries.out_count());
            n.pieces += entries.pieces.size();
            n.pooled += static_cast<int>(entries.pieces.size()) * slots;
            n.own += entries.out_count() * slots;
            // The start grids' sides at most: of the most strata a piece.
            const long long side = start_side(static_cast<int>(dw::most_strata(counts.l_p)), job.geometry->K, counts);
            n.start_cuts += entries.pieces.size() * static_cast<std::size_t>(2 * (side - 1));
            n.tables += static_cast<long long>(entries.pieces.size()) * 4 * side * side * classes;
        }
        const std::size_t made = room.exits;
        const std::size_t sizes[] = {InBlock(n).in.size, WorkBlock(n, made).work.size,
                                     GridBlock(n, grid_room(n, made), made).grid.size};
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        {
            PoolBlock walks(stream), in(stream), work(stream), grid(stream);
            walks.allocate(room.bytes);
            in.allocate(sizes[0]);
            work.allocate(sizes[1]);
            grid.allocate(sizes[2]);
            room.bytes += in.size + work.size + grid.size;
        }
        check(cudaStreamSynchronize(stream), "the post's room");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        room.ms = ms_since(t0);
        return room;
    }

    void bring_exits(DeviceProduct& kept, const std::vector<BuiltFieldPart*>& built) {
        if (built.size() + 1 != kept.exit_first.size()) {
            throw std::invalid_argument("bring_exits: the builds are not the run's");
        }
        const std::vector<DownArray> arrays{down_array(reinterpret_cast<const dw::ProductExit*>(kept.exits),
                                                       kept.exit_first,
                                                       [](BuiltFieldPart& b) -> auto& { return b.exits; })};
        bring_down(arrays, built, kept.down.data, kept.stream);
    }

    std::vector<BuiltFieldPart> device_fields(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures,
                                              const WalkInputs& inputs, const FieldBuildCounts& counts,
                                              DeviceWalkTimes* times, DeviceFieldTimes* field_times,
                                              std::vector<FieldWalks>* walks, std::shared_ptr<DeviceProduct>* keep) {
        DeviceFieldTimes ft;
        // The second stream (not waiting for the device's default one) and the thread beside the walks.
        cudaStream_t side = nullptr;
        check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "cudaStreamCreate");
        struct SideOwner {
            cudaStream_t s;
            ~SideOwner() { cudaStreamDestroy(s); }
        } side_owner{side};
        const dw::Events ready(1);
        Prep prep(side);
        std::thread beside([&]() {
            try {
                prepare(prep, jobs, inputs, counts, side, ready[0]);
            } catch (...) {
                prep.error = std::current_exception();
            }
        });
        struct Joiner {
            std::thread& t;
            ~Joiner() {
                if (t.joinable()) {
                    t.join();
                }
            }
        } joiner{beside};
        std::vector<BuiltFieldPart> built(jobs.size());
        const auto post = [&](dw::WalkedRun& w) {
            const cudaStream_t stream = w.stream;
            ft.walk_device_bytes = static_cast<long long>(*w.peak);
            auto t0 = Clock::now();
            beside.join();
            ft.prep_wait = ms_since(t0);
            if (prep.error) {
                std::rethrow_exception(prep.error);
            }
            const HostPost& h = prep.h;
            ft.slots = prep.slots_ms;
            ft.host_arrays = prep.host_ms;
            ft.upload = prep.upload_ms;
            const PostCounts n = counts_of(h);
            const int n_entries = w.entries;
            const std::size_t n_e = static_cast<std::size_t>(n_entries);
            if (n_e != n.entries) {
                throw std::invalid_argument("device_fields: the post's arrays are not the walks'");
            }
            // The whole post on the walks' stream after the second stream's work: its blocks from the kept pool (the
            // grids' room bounded), the kernels, the in-entries' starts, the cells' totals and the grids' flag down.
            nvtxRangePushA("post: put on the stream");
            check(cudaStreamWaitEvent(stream, ready[0], 0), "cudaStreamWaitEvent");
            // The exits' number stays on the device: the post is laid out and launched for the walks' room of them.
            const std::size_t made = static_cast<std::size_t>(w.run.exit_capacity);
            const WorkBlock wb(n, made);
            auto work_block = std::make_unique<PoolBlock>(stream),
                 grid_room_block = std::make_unique<PoolBlock>(stream);
            PoolBlock &dev_work = *work_block, &dev_grid = *grid_room_block;
            dev_work.allocate(wb.work.size);
            check(cudaMemsetAsync(dev_work.data, 0, wb.work.size, stream), "cudaMemset");
            char* const ww = dev_work.data;
            dw::Post p{};
            p.cells = w.run.cells;
            p.cell_of_entry = w.run.cell_of_entry;
            p.entries = n_entries;
            p.line_room = static_cast<long long>(w.lines);
            p.lines = w.run.lines;
            p.line_start = w.run.line_start;
            p.exits_after = w.run.exits_after;
            p.landed_after = w.run.landed_after;
            p.passes_after = w.run.passes_after;
            p.blocks_after = w.run.blocks_after;
            p.ledgers = w.run.ledgers;
            p.made = w.exits;
            p.made_count = w.run.exit_count;
            p.made_room = static_cast<long long>(made);
            p.post_cells = prep.cells;
            p.cell_count = static_cast<int>(n.cells);
            p.pieces = prep.pieces;
            p.piece_count = static_cast<int>(n.pieces);
            p.in_piece = prep.in_piece;
            p.in_square = prep.in_square;
            p.out_piece = prep.out_piece;
            p.out_square = prep.out_square;
            p.start_cuts = prep.start_cuts;
            p.start_cut_count = static_cast<int>(n.start_cuts);
            p.hand_on = counts.hand_on == HandOn::NONE ? 0 : counts.hand_on == HandOn::BOUND ? 1 : 2;
            p.exit_start = in_block<int>(ww, wb.at_exit_start);
            p.order = in_block<int>(ww, wb.at_order);
            p.tables = in_block<Real>(ww, wb.at_tables);
            p.fine = in_block<unsigned int>(ww, wb.at_fine);
            p.entry = in_block<dw::EntryProduct>(ww, wb.at_entry);
            p.hand_start = in_block<int>(ww, wb.at_hand_start);
            p.pooled_count = n.pooled;
            p.pooled_sum = in_block<Real>(ww, wb.at_psum);
            p.pooled_square = in_block<Real>(ww, wb.at_psq);
            p.side = in_block<int>(ww, wb.at_side);
            p.cut_first = in_block<long long>(ww, wb.at_cut_first);
            p.bin_first = in_block<long long>(ww, wb.at_bin_first);
            p.own_count = n.own;
            p.own_has = in_block<int>(ww, wb.at_own_has);
            p.own_slot = in_block<int>(ww, wb.at_own_slot);
            p.outgrown = in_block<int>(ww, wb.at_outgrown);
            void* scratch = ww + wb.at_scratch;
            const std::size_t scratch_bytes = wb.scratch_bytes;
            // The grids' room (`room` cuts and cells) and the product's, their places given to the post.
            const auto grid_block = [&](std::size_t room) {
                const GridBlock gb(n, room, made);
                dev_grid.allocate(gb.grid.size);
                check(cudaMemsetAsync(dev_grid.data + gb.up, 0, gb.at_p_exits - gb.up, stream), "cudaMemset");
                char* const pw = dev_grid.data;
                p.grid_room = static_cast<long long>(room);
                p.cuts = in_block<Real>(pw, gb.at_grid_cuts);
                p.measure = in_block<Real>(pw, gb.at_measure);
                p.bins = in_block<Real>(pw, gb.at_bins);
                p.bin_sum = in_block<Real>(pw, gb.at_bin_sum);
                p.bin_square = in_block<Real>(pw, gb.at_bin_square);
                p.own = in_block<Real>(pw, gb.at_own);
                p.hand_out = in_block<int>(pw, gb.at_hand_out);
                p.hand_value = in_block<Real>(pw, gb.at_hand_value);
                dw::Product& pd = p.product;
                pd.exits = in_block<dw::ProductExit>(pw, gb.at_p_exits);
                pd.beam = in_block<dw::ProductBeam>(pw, gb.at_p_beam);
                pd.beam_side = in_block<int>(pw, gb.at_p_beam_side);
                pd.absorbed = in_block<dw::V3>(pw, gb.at_p_absorbed);
                pd.cut = in_block<dw::V3>(pw, gb.at_p_cut);
                pd.lost = in_block<dw::V3>(pw, gb.at_p_lost);
                pd.unresolved = in_block<dw::V3>(pw, gb.at_p_unresolved);
                pd.column_se = in_block<dw::V3>(pw, gb.at_p_column_se);
                pd.rays = in_block<int>(pw, gb.at_p_rays);
                pd.answers = in_block<long long>(pw, gb.at_p_answers);
                pd.spread = in_block<Real>(pw, gb.at_p_spread);
                pd.spread_noise = in_block<Real>(pw, gb.at_p_spread_noise);
                pd.fine = in_block<Real>(pw, gb.at_p_fine);
                pd.fine_noise = in_block<Real>(pw, gb.at_p_fine_noise);
                pd.holes = in_block<Real>(pw, gb.at_p_holes);
                pd.side = in_block<int>(pw, gb.at_p_side);
                pd.totals = in_block<unsigned long long>(pw, gb.at_totals);
            };
            grid_block(grid_room(n, made));
            const dw::Events marks(5, true), starts_down(1);
            const auto mark = [&](std::size_t k) { check(cudaEventRecord(marks[k], stream), "cudaEventRecord"); };
            const auto down_starts = [&]() {
                check(cudaMemcpyAsync(prep.exit_start.data(), p.exit_start, (n_e + 1) * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(prep.hand_start.data(), p.hand_start, (n_e + 1) * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(prep.totals.data(), p.product.totals,
                                      dw::CELL_TOTALS * n.cells * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                      stream),
                      "copy from the device");
                check(cudaMemcpyAsync(&prep.outgrown, p.outgrown, sizeof(int), cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaEventRecord(starts_down[0], stream), "cudaEventRecord");
            };
            mark(0);
            dw::post_sort(p, scratch, scratch_bytes, stream);
            mark(1);
            dw::post_before_grids(p, scratch, scratch_bytes, stream);
            dw::post_grid_places(p, scratch, scratch_bytes, stream);
            mark(2);
            dw::post_grids(p, stream);
            mark(3);
            dw::post_after_grids(p, stream);
            mark(4);
            check(cudaGetLastError(), "the post's kernels");
            nvtxRangePop();
            // The host's one wait for the device's post: the starts' copies to the host's (pageable) memory return
            // once done.
            nvtxRangePushA("post: wait");
            t0 = Clock::now();
            down_starts();
            check(cudaEventSynchronize(starts_down[0]), "the post's kernels");
            if (prep.outgrown) {
                // The grids made again in their exact room (their totals down), pass 2 and the product after them.
                ++ft.outgrown;
                long long totals[2] = {0, 0};
                check(cudaMemcpy(&totals[0], p.cut_first + n.pooled, sizeof(long long), cudaMemcpyDeviceToHost),
                      "copy from the device");
                check(cudaMemcpy(&totals[1], p.bin_first + n.pooled, sizeof(long long), cudaMemcpyDeviceToHost),
                      "copy from the device");
                grid_block(static_cast<std::size_t>(std::max(totals[0], totals[1])));
                check(cudaMemsetAsync(p.outgrown, 0, sizeof(int), stream), "cudaMemset");
                dw::post_grids(p, stream);
                dw::post_after_grids(p, stream);
                check(cudaGetLastError(), "the post's kernels");
                down_starts();
                check(cudaEventSynchronize(starts_down[0]), "the post's kernels");
            }
            ft.product_download = ms_since(t0);
            nvtxRangePop();
            const auto between = [&](std::size_t a, std::size_t b) {
                Real ms = 0.0f;
                check(cudaEventElapsedTime(&ms, marks[a], marks[b]), "cudaEventElapsedTime");
                return ms;
            };
            ft.sort = between(0, 1);
            ft.before_grids = between(1, 2);
            ft.grids = between(2, 3);
            ft.after_grids = between(3, 4);
            const std::size_t post_bytes = prep.device_bytes + dev_work.size + dev_grid.size;
            *w.peak = std::max(*w.peak, w.held + post_bytes);
            ft.device_bytes = static_cast<long long>(post_bytes);
            const dw::Product& pd = p.product;
            const std::size_t n_own = static_cast<std::size_t>(n.own);
            // The product down through the page-locked slots in turn, each slot's pieces appended by cell while the
            // device copies into the others.
            nvtxRangePushA("post: by cell");
            t0 = Clock::now();
            const long n_cells = static_cast<long>(jobs.size());
            const std::size_t nc = jobs.size();
            // By cell where its part of each array starts: by in-entry, by exit, by hand-on entry, by own beam.
            std::vector<std::size_t> by_entry(nc + 1), by_exit(nc + 1), by_hand(nc + 1), by_key(nc + 1);
            for (std::size_t c = 0; c <= nc; ++c) {
                by_entry[c] = static_cast<std::size_t>(w.entry_first[c]);
                by_key[c] = c < nc ? static_cast<std::size_t>(h.cells[c].own_first) : n_own;
            }
            for (std::size_t c = 0; c <= nc; ++c) {
                by_exit[c] = static_cast<std::size_t>(prep.exit_start[by_entry[c]]);
                by_hand[c] = static_cast<std::size_t>(prep.hand_start[by_entry[c]]);
            }
            std::vector<DownArray> arrays;
            if (!keep) {
                arrays.push_back(down_array(pd.exits, by_exit, [](BuiltFieldPart& b) -> auto& { return b.exits; }));
            }
            arrays.push_back(down_array(p.hand_out, by_hand, [](BuiltFieldPart& b) -> auto& { return b.hand_out; }));
            arrays.push_back(
                down_array(p.hand_value, by_hand, [](BuiltFieldPart& b) -> auto& { return b.hand_value; }));
            arrays.push_back(down_array(pd.beam, by_key, [](BuiltFieldPart& b) -> auto& { return b.beam; }));
            arrays.push_back(down_array(pd.beam_side, by_key, [](BuiltFieldPart& b) -> auto& { return b.beam_side; }));
            arrays.push_back(
                down_array(pd.absorbed, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.absorbed; }));
            arrays.push_back(down_array(pd.cut, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.cut; }));
            arrays.push_back(down_array(pd.lost, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.lost; }));
            arrays.push_back(
                down_array(pd.unresolved, by_entry, [](BuiltFieldPart& b) -> auto& { return b.losses.unresolved; }));
            arrays.push_back(
                down_array(pd.column_se, by_entry, [](BuiltFieldPart& b) -> auto& { return b.column_se; }));
            arrays.push_back(down_array(pd.rays, by_entry, [](BuiltFieldPart& b) -> auto& { return b.rays; }));
            arrays.push_back(down_array(pd.answers, by_entry, [](BuiltFieldPart& b) -> auto& { return b.answers; }));
            arrays.push_back(down_array(pd.spread, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_spread; }));
            arrays.push_back(
                down_array(pd.spread_noise, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_spread_noise; }));
            arrays.push_back(down_array(pd.fine, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_fine; }));
            arrays.push_back(
                down_array(pd.fine_noise, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_fine_noise; }));
            arrays.push_back(down_array(pd.holes, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_holes; }));
            arrays.push_back(down_array(pd.side, by_entry, [](BuiltFieldPart& b) -> auto& { return b.in_side; }));
            std::vector<BuiltFieldPart*> into(nc);
            for (std::size_t c = 0; c < nc; ++c) {
                BuiltFieldPart& b = built[c];
                into[c] = &b;
                const std::size_t n_in = by_entry[c + 1] - by_entry[c];
                b.exit_start.reserve(n_in + 1);
                b.hand_start.reserve(n_in + 1);
                for (std::size_t e = by_entry[c]; e <= by_entry[c + 1]; ++e) {
                    b.exit_start.push_back(prep.exit_start[e] - prep.exit_start[by_entry[c]]);
                    b.hand_start.push_back(prep.hand_start[e] - prep.hand_start[by_entry[c]]);
                }
                b.slots = h.cells[c].slots;
                const unsigned long long* t = prep.totals.data() + dw::CELL_TOTALS * c;
                b.total_rays = static_cast<long>(t[0]);
                b.total_answers = static_cast<long>(t[1]);
                b.total_events = static_cast<long>(t[2]);
                b.total_line_draws = static_cast<long>(t[3]);
            }
            bring_down(arrays, into, prep.down.data, stream);
            ft.assemble = ms_since(t0);
            nvtxRangePop();
            // The post's inputs given back on the walks' stream, after the post.
            prep.block.stream = stream;
            prep.block.release();
            if (keep) {
                auto kept = std::make_shared<DeviceProduct>();
                check(cudaStreamSynchronize(stream), "the post's product");
                check(cudaStreamCreateWithFlags(&kept->stream, cudaStreamNonBlocking), "cudaStreamCreate");
                work_block->stream = grid_room_block->stream = kept->stream;
                kept->work = std::move(work_block);
                kept->grid = std::move(grid_room_block);
                kept->down.allocate(DOWN_SLOTS * SLOT_BYTES);
                kept->exits = pd.exits;
                kept->beam = pd.beam;
                kept->exit_start = prep.exit_start;
                kept->entry_first = by_entry;
                kept->exit_first = by_exit;
                kept->own_first = by_key;
                *keep = std::move(kept);
            }
            if (walks) {
                *walks = dw::download_walks(w, times);
            }
            if (times && !walks) {
                times->exits += prep.exit_start[n_e];
            }
        };
        dw::walk_cells(jobs, structures, inputs, counts, times, post);
        if (field_times) {
            *field_times = ft;
        }
        return built;
    }

}  // namespace bolt
