// The host side of the operators made on the device: the run's numbering copied up, the kernels, the blocks brought
// down into each cell's FieldPart.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>

#include "bolt/frontend/triangles/optix/operators/device_operators.hpp"
#include "../device_memory.hpp"
#include "../post/device_product.hpp"
#include "bundle_arrays.hpp"
#include "land_rays.hpp"
#include "operator_arrays.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using device_operators::device_bundle_lists;
        namespace dop = device_operators;
        using dw::check;
        using dw::PoolBlock;

        static_assert(sizeof(dop::V3) == sizeof(Colour));

        // An array of the device's kept pool, on the maker's stream.
        template <class T> struct Array {
            PoolBlock block;
            std::size_t count;
            Array(std::size_t n, cudaStream_t s) : block(s), count(n) { block.allocate(n * sizeof(T)); }
            T* data() const { return reinterpret_cast<T*>(block.data); }
            void zero() {
                check(cudaMemsetAsync(block.data, 0, std::max<std::size_t>(count, 1) * sizeof(T), block.stream),
                      "cudaMemset");
            }
            void up(const T* from, std::size_t n) {
                if (n > 0) {
                    check(cudaMemcpyAsync(block.data, from, n * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                          "copy to the device");
                }
            }
            void up(const std::vector<T>& v) { up(v.data(), v.size()); }
        };

        template <class T> void down(T* to, const T* from, std::size_t n, cudaStream_t s) {
            if (n > 0) {
                check(cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyDeviceToHost, s), "copy from the device");
            }
        }

        void wait(cudaStream_t s) {
            check(cudaStreamSynchronize(s), "the operators' kernels");
        }

        class DeviceOperatorMaker final : public OperatorMaker {
        public:
            DeviceOperatorMaker(std::shared_ptr<DeviceProduct> kept, std::vector<const BuiltFieldPart*> walked,
                                std::function<void()> complete, const DeviceTable* table)
                : kept_(std::move(kept)), table_(table), complete_(std::move(complete)) {
                for (std::size_t c = 0; c < walked.size(); ++c) {
                    walked_[walked[c]] = c;
                }
            }

            bool holds(const std::vector<std::shared_ptr<const BuiltFieldPart>>& built) const override {
                return std::all_of(built.begin(), built.end(),
                                   [&](const auto& b) { return !b || walked_.count(b.get()) != 0; });
            }

            void built_complete() override { complete_(); }

            BundleLister bundle_reach() override {
                return [this](const BundleProblem& q) { return device_bundle_lists(q, kept_->stream); };
            }

            // The table's structure is traced against (none: no out-entry leaves through an exposed part).
            bool traces() const override { return table_ && table_->surfaces(); }

            std::vector<int> land_rays(const std::vector<LandingRay>& rays) override {
                nvtxRangePushA("operators: landing rays");
                const device_table::KeptSurfaces& kept = *table_->surfaces();
                const cudaStream_t s = kept_->stream;
                const std::size_t n = rays.size();
                std::vector<int> lands(n, -1);
                if (n > 0) {
                    std::vector<device_table::V3> origins(n), directions(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        const LandingRay& r = rays[i];
                        origins[i] = {r.origin.x, r.origin.y, r.origin.z};
                        directions[i] = {r.direction.x, r.direction.y, r.direction.z};
                    }
                    const dop::LandPipeline pipeline;
                    Array<device_table::V3> up_origins(n, s), up_directions(n, s);
                    up_origins.up(origins);
                    up_directions.up(directions);
                    Array<int> down_lands(n, s);
                    const std::vector<dop::LandRayParams> params{{kept.scene, kept.handle, kept.surface,
                                                                  up_origins.data(), up_directions.data(),
                                                                  down_lands.data()}};
                    Array<dop::LandRayParams> up_params(1, s);
                    up_params.up(params);
                    pipeline.launch(up_params.data(), static_cast<int>(n), s);
                    down(lands.data(), down_lands.data(), n, s);
                    wait(s);
                }
                nvtxRangePop();
                return lands;
            }

            bool column_sums(std::size_t values, const std::vector<Real>& fine, std::vector<Real>& reach,
                             std::vector<Real>& column, std::vector<Real>& kept) override {
                const DeviceTableValues v = table_ ? table_->values() : DeviceTableValues{};
                if (values == 0 || v.count != values) {
                    return false;
                }
                nvtxRangePushA("operators: column sums");
                const cudaStream_t s = kept_->stream;
                const std::size_t n = fine.size();
                fine_ = std::make_unique<Array<Real>>(n, s);
                first_ = std::make_unique<Array<int>>(n + 1, s);
                Array<Real> up_reach(n, s), up_column(n, s), up_kept(n, s);
                fine_->up(fine);
                up_reach.up(reach);
                up_column.up(column);
                up_kept.up(kept);
                dop::column_sums(columns_of(v, n, up_reach.data(), up_column.data(), up_kept.data()), s);
                check(cudaGetLastError(), "the column sums' kernels");
                down(reach.data(), up_reach.data(), n, s);
                down(column.data(), up_column.data(), n, s);
                down(kept.data(), up_kept.data(), n, s);
                wait(s);
                nvtxRangePop();
                return true;
            }

            void line_moments(const std::vector<Real>& fine, const std::vector<Real>& reach,
                              const std::vector<char>& all_lines, const std::vector<Real>& denominator,
                              std::vector<std::array<Real, 4>>& moments) override {
                nvtxRangePushA("operators: line moments");
                const cudaStream_t s = kept_->stream;
                const std::size_t n = fine.size();
                std::vector<unsigned char> wanted(n);
                for (std::size_t j = 0; j < n; ++j) {
                    wanted[j] = reach[j] > Real(0) && !all_lines[j] ? 1 : 0;
                }
                Array<unsigned char> up_wanted(n, s);
                Array<Real> up_denominator(n, s), sums(4 * n, s);
                up_wanted.up(wanted);
                up_denominator.up(denominator);
                sums.zero();
                dop::Columns a = columns_of(table_->values(), n, nullptr, nullptr, nullptr);
                a.wanted = up_wanted.data();
                a.denominator = up_denominator.data();
                a.line_moments = sums.data();
                dop::line_moments(a, s);
                check(cudaGetLastError(), "the line moments' kernel");
                down(reinterpret_cast<Real*>(moments.data()), sums.data(), 4 * n, s);
                wait(s);
                nvtxRangePop();
            }

            void shares(Operators& ops, const AssembledScene& scene, ShareSetting setting) override {
                nvtxRangePushA("operators: shares");
                const cudaStream_t s = kept_->stream;
                const EntryNumbering& num = scene.numbering;
                const std::size_t n = static_cast<std::size_t>(num.entry_count);
                const Triplets& h = scene.handover;
                // The table's own spread where nothing is handed over.
                std::vector<Real> spread(n, 0.0f);
                for (std::size_t g = 0; g < n && g < scene.table.spread.size(); ++g) {
                    spread[g] = scene.table.spread[g];
                }
                Array<int> rows(h.rows.size(), s), cols(h.cols.size(), s);
                Array<Real> vals(h.vals.size(), s), direct(n, s), weight(n, s), sum(n, s), recv(n, s);
                rows.up(h.rows);
                cols.up(h.cols);
                vals.up(h.vals);
                direct.up(ops.spread_direct);
                weight.zero();
                sum.zero();
                recv.up(spread);
                dop::receivers({rows.data(), cols.data(), vals.data(), static_cast<int>(h.vals.size()), direct.data(),
                                weight.data(), sum.data(), recv.data(), static_cast<int>(n)},
                               s);

                ops.shares.none = ray_share(setting, true, nullptr, 0.0f);
                const std::size_t n_cells = num.out_global.size();
                ops.shares.slots.assign(n_cells, 1);
                ops.shares.r.assign(n_cells, {});
                std::vector<dop::ShareCell> cells;
                std::vector<int> outs;
                std::vector<std::size_t> with;
                int places_total = 0;
                r_first_.assign(n_cells, -1);
                for (std::size_t u = 0; u < n_cells; ++u) {
                    const BuiltFieldPart* b = ops.built[u].get();
                    if (!b) {
                        continue;
                    }
                    const std::size_t c = walked_.at(b);
                    const int places = static_cast<int>(b->beam.size());
                    r_first_[u] = places_total;
                    cells.push_back({static_cast<int>(kept_->own_first[c]), r_first_[u], static_cast<int>(outs.size()),
                                     b->slots, places});
                    places_total += places;
                    with.push_back(u);
                    outs.insert(outs.end(), num.out_global[u].begin(), num.out_global[u].end());
                    ops.shares.slots[u] = b->slots;
                }
                const long n_with = static_cast<long>(with.size());
#pragma omp parallel for schedule(dynamic, 1)
                for (long i = 0; i < n_with; ++i) {
                    const std::size_t u = with[static_cast<std::size_t>(i)];
                    ops.shares.r[u].resize(ops.built[u]->beam.size());
                }
                Array<dop::ShareCell> up_cells(cells.size(), s);
                Array<int> up_outs(outs.size(), s);
                up_cells.up(cells);
                up_outs.up(outs);
                const std::size_t places_n = static_cast<std::size_t>(places_total);
                r_ = std::make_unique<Array<Real>>(places_n, s);
                dop::shares({up_cells.data(), static_cast<int>(cells.size()), up_outs.data(), kept_->beam, recv.data(),
                             r_->data(), places_total, setting == ShareSetting::NEEDED,
                             setting == ShareSetting::ALL_RAYS ? Real(1) : Real(0)},
                            s);
                check(cudaGetLastError(), "the shares' kernels");
                std::vector<Real> received(n, 0.0f);
                down(received.data(), recv.data(), n, s);
                for (std::size_t u = 0; u < n_cells; ++u) {
                    down(ops.shares.r[u].data(), r_->data() + std::max(r_first_[u], 0), ops.shares.r[u].size(), s);
                }
                wait(s);
                for (const std::vector<int>& of_cell : num.out_global) {
                    for (const int g : of_cell) {
                        ops.spread[static_cast<std::size_t>(g)] = received[static_cast<std::size_t>(g)];
                    }
                }
                nvtxRangePop();
            }

            std::vector<std::shared_ptr<const FieldPart>> parts(const Operators& ops, const AssembledScene& scene,
                                                                const std::vector<std::size_t>& of_cells) override {
                nvtxRangePushA("operators: parts");
                const cudaStream_t s = kept_->stream;
                const std::size_t n_parts = of_cells.size();
                // By part its first column; the columns; the fine content of the parts that have any.
                std::vector<std::size_t> part_first(n_parts + 1, 0), fine_first(n_parts + 1, 0);
                std::vector<long long> flat_first(n_parts + 1, 0);
                for (std::size_t m = 0; m < n_parts; ++m) {
                    const std::size_t u = of_cells[m];
                    const std::size_t c = walked_.at(ops.built[u].get());
                    part_first[m + 1] = part_first[m] + static_cast<std::size_t>(scene.cell_entries[u].in_count());
                    flat_first[m + 1] =
                        flat_first[m] + static_cast<long long>(kept_->exit_first[c + 1] - kept_->exit_first[c]);
                    fine_first[m + 1] =
                        fine_first[m] + (ops.exit_fine.size() > u ? ops.exit_fine[u].size() : std::size_t(0));
                }
                const long long flat = flat_first.back();
                std::vector<dop::PartColumn> columns(part_first.back());
                std::vector<Real> fine(fine_first.back());
                const long parts_count = static_cast<long>(n_parts);
#pragma omp parallel for schedule(dynamic, 1)
                for (long i = 0; i < parts_count; ++i) {
                    const std::size_t m = static_cast<std::size_t>(i), u = of_cells[m];
                    const std::size_t c = walked_.at(ops.built[u].get());
                    const CellEntries& entries = scene.cell_entries[u];
                    const std::size_t e0 = kept_->entry_first[c];
                    const bool has_fine = fine_first[m + 1] > fine_first[m];
                    const int fine_shift = static_cast<int>(fine_first[m]) - static_cast<int>(kept_->exit_first[c]);
                    long long at = flat_first[m];
                    for (int e = 0; e < entries.in_count(); ++e) {
                        const std::size_t ce = static_cast<std::size_t>(e);
                        const int first = kept_->exit_start[e0 + ce], count = kept_->exit_start[e0 + ce + 1] - first;
                        const int face = entries.pieces[static_cast<std::size_t>(entries.in_ref[ce].piece)].face;
                        columns[part_first[m] + ce] = {first,
                                                       static_cast<int>(at),
                                                       count,
                                                       r_first_[u] + face,
                                                       ops.built[u]->slots,
                                                       has_fine ? fine_shift + first : -1};
                        at += count;
                    }
                    if (has_fine) {
                        std::copy(ops.exit_fine[u].begin(), ops.exit_fine[u].end(),
                                  fine.begin() + static_cast<long>(fine_first[m]));
                    }
                }
                if (flat >= 2147483647LL) {
                    throw std::invalid_argument("device operators: the parts' exits outgrow an int's numbering");
                }
                const std::size_t n_cols = columns.size(), n_flat = static_cast<std::size_t>(flat);
                Array<dop::PartColumn> up_columns(n_cols, s);
                up_columns.up(columns);
                Array<Real> up_fine(fine.size(), s), share(n_flat, s);
                up_fine.up(fine);
                Array<int> column_of(n_flat, s), kept_lead(n_flat + 1, s), mixed_lead(n_flat + 1, s),
                    kept_scan(n_flat + 1, s), mixed_scan(n_flat + 1, s), kept_first(n_cols + 1, s),
                    mixed_first(n_cols + 1, s);
                Array<unsigned char> adds(n_flat, s);
                const std::size_t bytes = dop::scan_bytes(static_cast<int>(n_flat) + 1);
                Array<char> scratch(bytes, s);
                dop::Parts a{};
                a.columns = up_columns.data();
                a.column_count = static_cast<int>(n_cols);
                a.flat = static_cast<int>(n_flat);
                a.exits = kept_->exits;
                a.r = r_->data();
                a.fine = up_fine.data();
                a.column_of = column_of.data();
                a.share = share.data();
                a.adds = adds.data();
                a.kept_lead = kept_lead.data();
                a.mixed_lead = mixed_lead.data();
                a.kept_scan = kept_scan.data();
                a.mixed_scan = mixed_scan.data();
                a.kept_first = kept_first.data();
                a.mixed_first = mixed_first.data();
                dop::part_counts(a, scratch.data(), bytes, s);
                check(cudaGetLastError(), "the parts' counts");
                std::vector<int> firsts[2] = {std::vector<int>(n_cols + 1), std::vector<int>(n_cols + 1)};
                down(firsts[0].data(), kept_first.data(), n_cols + 1, s);
                down(firsts[1].data(), mixed_first.data(), n_cols + 1, s);
                wait(s);
                const std::size_t totals[2] = {static_cast<std::size_t>(firsts[0].back()),
                                               static_cast<std::size_t>(firsts[1].back())};
                Array<int> kept_rows(totals[0], s), mixed_rows(totals[1], s);
                Array<dop::V3> kept_vals(totals[0], s), mixed_vals(totals[1], s);
                a.kept_rows = kept_rows.data();
                a.mixed_rows = mixed_rows.data();
                a.kept_vals = kept_vals.data();
                a.mixed_vals = mixed_vals.data();
                dop::part_values(a, s);
                check(cudaGetLastError(), "the parts' values");
                wait(s);
                const int* const rows[2] = {a.kept_rows, a.mixed_rows};
                const dop::V3* const vals[2] = {a.kept_vals, a.mixed_vals};
                const Arrival arrival[2] = {Arrival::KEPT, Arrival::MIXED};

                // Each part's two blocks: their room, columns and groups, rows and values copied down. On one thread:
                // the room is memory the process has not touched, and threads faulting it in wait on one another.
                std::vector<std::shared_ptr<FieldPart>> made(n_parts);
                const long parts_n = static_cast<long>(n_parts);
                for (long i = 0; i < parts_n; ++i) {
                    const std::size_t m = static_cast<std::size_t>(i);
                    const CellEntries& entries = scene.cell_entries[of_cells[m]];
                    const std::size_t j0 = part_first[m], j1 = part_first[m + 1];
                    made[m] = std::make_shared<FieldPart>();
                    for (int which = 0; which < 2; ++which) {
                        const std::vector<int>& first = firsts[which];
                        const int base = first[j0];
                        const std::size_t count = static_cast<std::size_t>(first[j1] - base);
                        SparseBlock out;
                        out.rows.resize(count);
                        out.vals.resize(count);
                        out.cols.resize(count);
                        for (std::size_t j = j0; j < j1; ++j) {
                            std::fill(out.cols.begin() + (first[j] - base), out.cols.begin() + (first[j + 1] - base),
                                      static_cast<int>(j - j0));
                        }
                        // The in-entries lie piece after piece (entries_of), so the columns are in group order.
                        out.group_begin.assign(entries.pieces.size() + 1, 0);
                        for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                            const EntryGroup& g = entries.in_group[p];
                            out.group_begin[p + 1] = first[j0 + static_cast<std::size_t>(g.first + g.count)] - base;
                        }
                        Block block;
                        block.from = {SetKind::IN, 0};
                        block.to = {SetKind::OUT, 0};
                        block.arrival = arrival[which];
                        block.payload = std::move(out);
                        made[m]->blocks.push_back(std::move(block));
                    }
                }
                for (std::size_t m = 0; m < n_parts; ++m) {
                    for (int which = 0; which < 2; ++which) {
                        SparseBlock& out =
                            std::get<SparseBlock>(made[m]->blocks[static_cast<std::size_t>(which)].payload);
                        const int base = firsts[which][part_first[m]];
                        down(out.rows.data(), rows[which] + base, out.rows.size(), s);
                        down(reinterpret_cast<dop::V3*>(out.vals.data()), vals[which] + base, out.vals.size(), s);
                    }
                }
                wait(s);
                nvtxRangePop();
                return {made.begin(), made.end()};
            }

        private:
            dop::Columns columns_of(const DeviceTableValues& v, std::size_t entries, Real* reach, Real* column,
                                    Real* kept) const {
                dop::Columns a{};
                a.rows = v.rows;
                a.cols = v.cols;
                a.vals = v.vals;
                a.moments = v.moments;
                a.values = static_cast<int>(v.count);
                a.entries = static_cast<int>(entries);
                a.fine = fine_->data();
                a.first = first_->data();
                a.reach = reach;
                a.column = column;
                a.kept = kept;
                return a;
            }

            std::shared_ptr<DeviceProduct> kept_;
            const DeviceTable* table_;
            std::unique_ptr<Array<Real>> fine_;
            std::unique_ptr<Array<int>> first_;
            std::function<void()> complete_;
            std::map<const BuiltFieldPart*, std::size_t> walked_;
            std::vector<int> r_first_;
            std::unique_ptr<Array<Real>> r_;
        };

    }  // namespace

    std::unique_ptr<OperatorMaker> device_operator_maker(std::shared_ptr<DeviceProduct> kept,
                                                         std::vector<const BuiltFieldPart*> walked,
                                                         std::function<void()> complete, const DeviceTable* table) {
        return std::make_unique<DeviceOperatorMaker>(std::move(kept), std::move(walked), std::move(complete), table);
    }

}  // namespace bolt
