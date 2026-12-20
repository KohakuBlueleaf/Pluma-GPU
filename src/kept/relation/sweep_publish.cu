#include "bolt/unified/scope_budget.hpp"
#include "bolt/backend/lamp/host_timeline.hpp"
#include "bolt/unified/kept_arena.cuh"
#include "sweep_publish.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <algorithm>
#include <bit>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bolt::resident::sweep {
    namespace {
        inline void check_cuda(cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("sweep_publish: ") + what + ": " + cudaGetErrorString(err));
            }
        }

        struct CopyEvents {
            cudaEvent_t begin{}, end{};

            void create() {
                check_cuda(cudaEventCreate(&begin), "create download start event");
                check_cuda(cudaEventCreate(&end), "create download completion event");
            }
            ~CopyEvents() {
                if (begin)
                    cudaEventDestroy(begin);
                if (end)
                    cudaEventDestroy(end);
            }
        };

        struct Downloads {
            void* destination[8];
            void* staged[8];
            const void* source[8];
            size_t sizes[8];
            size_t count = 0;
            size_t bytes = 0;

            template <class T> void add(T* to, const T* from, size_t n, void* pinned = nullptr) {
                if (!n)
                    return;
                destination[count] = to;
                staged[count] = pinned;
                source[count] = from;
                sizes[count] = n * sizeof(T);
                bytes += sizes[count++];
            }

            template <class T> void add(std::vector<T>& to, const T* from, void* pinned = nullptr) {
                add(to.data(), from, to.size(), pinned);
            }
        };

        void size_download(PublishOutput& out, size_t n, bool incidents, bool landed, size_t straight) {
            out.row_start.resize(n + 1);
            out.col_start.resize(n + 1);
            out.cross_start.resize(n + 1);
            out.inc_start.resize(incidents ? n + 1 : 0);
            out.kept.resize(n);
            out.lost.resize(n);
            out.landed.resize(landed ? n : 0);
            out.straight_inc.resize(straight);
        }

        struct DevStorage {
            std::vector<void*> ptrs;
            std::shared_ptr<KeptArena> binding = kept_arena;
            bool async_pool = bool(binding);
            cudaStream_t pool_stream = nullptr;
            ~DevStorage() {
                for (void* p : ptrs) {
                    if (!p) continue;
                    if (async_pool) cudaFreeAsync(p, pool_stream);
                    else cudaFree(p);
                }
            }
            DevStorage() = default;
            explicit DevStorage(cudaStream_t st) : async_pool(true), pool_stream(st) {}
            DevStorage(const DevStorage&) = delete;
            DevStorage& operator=(const DevStorage&) = delete;
            DevStorage(DevStorage&& o) noexcept
                : ptrs(std::move(o.ptrs)), binding(std::move(o.binding)), async_pool(o.async_pool),
                  pool_stream(o.pool_stream) {
                o.ptrs.clear();
            }

            template <class T>
            T* alloc(size_t count) {
                if (!count) return nullptr;
                void* p = nullptr;
                if (binding)
                    bolt::note_pool_alloc("publication", count * sizeof(T));
                if (binding)
                    check_cuda(cudaMallocFromPoolAsync(&p, count * sizeof(T), binding->pool, pool_stream),
                               "publication pool");
                else if (async_pool)
                    check_cuda(cudaMallocAsync(&p, count * sizeof(T), pool_stream), "cudaMallocAsync");
                else check_cuda(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
                ptrs.push_back(p);
                return static_cast<T*>(p);
            }

            template <class T>
            T* upload(const std::vector<T>& v, cudaStream_t stream) {
                if (v.empty()) return nullptr;
                T* p = alloc<T>(v.size());
                check_cuda(kept_copy_async(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync H2D");
                return p;
            }
        };

        struct PublishStream {
            cudaStream_t value = nullptr;
            ~PublishStream() {
                if (value)
                    cudaStreamDestroy(value);
            }
        };

        struct PublishedDeviceRelation : DeviceRelation {
            PublishStream stream;
            DevStorage storage;
            ~PublishedDeviceRelation() {
                if (target_ready)
                    cudaEventDestroy(target_ready);
            }
        };

        enum SrcKind : unsigned char { SrcNone = 0, SrcPilot = 1, SrcFinal = 2, SrcPatch = 3 };

        struct UnknownSource {
            unsigned char kind;
            int slot;
            int row_first, row_count;
            int cross_first, cross_count;
            int inc_first, inc_count;
            int straight_first, straight_count;
            int add_first, add_count, add_extra;
            unsigned add_mask;
            bool mask_columns;
        };

        struct MaxOffset {
            __host__ __device__ __forceinline__ int operator()(int a, int b) const { return a > b ? a : b; }
        };

        __device__ __forceinline__ int lower_bound_tag(const Entry* entries, int lo, int hi, unsigned bound) {
            while (lo < hi) {
                const int mid = lo + ((hi - lo) >> 1);
                if (entries[mid].tag < bound) lo = mid + 1;
                else hi = mid;
            }
            return lo;
        }

        __device__ Colour mask_additive(Colour value, unsigned mask) {
            return {mask & 1 ? value.x : 0, mask & 2 ? value.y : 0, mask & 4 ? value.z : 0};
        }

        __device__ bool nonzero(Colour value) {
            return value.x != 0 || value.y != 0 || value.z != 0;
        }

        // A completed origin fills unsampled channels from its prepared home column.
        template <unsigned char KindTag>
        __global__ void resolve_pass_sources(const Result* results, const int* active, const Entry* rows,
                                             const Origin* all_origins, int n, int unknowns, int entry_count,
                                             const int* column_start, const Entry* columns, UnknownSource* sources,
                                             Colour* d_kept) {
            const int z = blockIdx.x * blockDim.x + threadIdx.x;
            if (z >= n) return;
            const Result r = results[z];
            if (r.reason != Done || r.stopped != 0) return;

            const Origin o = all_origins[active[z]];
            const int g = o.global;
            if (g < 0 || g >= unknowns) return;

            UnknownSource s{};
            s.kind = KindTag;
            s.slot = z;
            if (r.count > 0 && rows) {
                const int first = r.first;
                const int end = first + r.count;
                const int nr_end = lower_bound_tag(rows, first, end, unsigned(Crossing) << 30);
                const int nc_end = lower_bound_tag(rows, nr_end, end, unsigned(Incident) << 30);
                const unsigned inc_priv_bound = (unsigned(Incident) << 30) + unsigned(entry_count);
                const int ni_beg = lower_bound_tag(rows, nc_end, end, inc_priv_bound);
                const int st_beg = lower_bound_tag(rows, ni_beg, end, unsigned(Straight) << 30);
                s.row_first = first;
                s.row_count = nr_end - first;
                s.cross_first = nr_end;
                s.cross_count = nc_end - nr_end;
                s.inc_first = ni_beg;
                s.inc_count = st_beg - ni_beg;
                s.straight_first = st_beg;
                s.straight_count = end - st_beg;
            }
            if (column_start && o.face != -2) {
                const unsigned mask = unsigned(!(r.sample.x > 0)) | (unsigned(!(r.sample.y > 0)) << 1) |
                                      (unsigned(!(r.sample.z > 0)) << 2);
                const Colour missing_mass = mask_additive(o.mass, mask);
                if (missing_mass.x > 0 || missing_mass.y > 0 || missing_mass.z > 0) {
                    s.add_first = column_start[g];
                    s.add_count = column_start[g + 1] - s.add_first;
                    s.add_mask = mask;
                    s.mask_columns = true;
                    for (int k = 0; k < s.add_count; ++k) {
                        const Entry e = columns[s.add_first + k];
                        if (!nonzero(mask_additive(e.weight, mask)))
                            continue;
                        const int pos = lower_bound_tag(rows, s.row_first, s.row_first + s.row_count, e.tag);
                        if (pos == s.row_first + s.row_count || rows[pos].tag != e.tag)
                            ++s.add_extra;
                    }
                }
            }
            sources[g] = s;
            d_kept[g] = o.mass + o.rays;
        }

        void resolve_passes(const PublishInput& in, int n, UnknownSource* d_sources, Colour* d_kept,
                            cudaStream_t stream) {
            if (in.pilot.n > 0 && in.pilot.d_results && in.pilot.d_active && in.d_all_origins) {
                resolve_pass_sources<SrcPilot><<<(in.pilot.n + 255) / 256, 256, 0, stream>>>(
                    in.pilot.d_results, in.pilot.d_active, in.pilot.d_rows, in.d_all_origins, in.pilot.n, n, in.entry_count,
                    in.column_start, in.column_entries, d_sources, d_kept);
                check_cuda(cudaGetLastError(), "resolve_pass_sources<Pilot>");
            }
            if (in.final_pass.n > 0 && in.final_pass.d_results && in.final_pass.d_active && in.d_all_origins) {
                resolve_pass_sources<SrcFinal><<<(in.final_pass.n + 255) / 256, 256, 0, stream>>>(
                    in.final_pass.d_results, in.final_pass.d_active, in.final_pass.d_rows, in.d_all_origins,
                    in.final_pass.n, n, in.entry_count, in.column_start, in.column_entries, d_sources, d_kept);
                check_cuda(cudaGetLastError(), "resolve_pass_sources<Final>");
            }

        }

        __global__ void exclude_patches(int count, const int* sources, UnknownSource* resolved) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count)
                resolved[sources[i]] = {};
        }

        __global__ void count_rows(int n, const UnknownSource* sources, int* starts) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                starts[i + 1] = sources[i].row_count + sources[i].add_extra;
        }

        // Overlay host-retried / stopped / private-source patches onto UnknownSource[g] and d_kept[g].
        __global__ void resolve_host_patches(const int* patch_unknowns, const int* row_start, const int* cross_start,
                                             const int* inc_start, const int* straight_start, const Colour* patch_kept,
                                             int patch_count, int unknowns, UnknownSource* sources, Colour* d_kept) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= patch_count) return;
            const int g = patch_unknowns[p];
            if (g < 0 || g >= unknowns) return;
            UnknownSource s{};
            s.kind = SrcPatch;
            s.slot = p;
            if (row_start) {
                s.row_first = row_start[p];
                s.row_count = row_start[p + 1] - row_start[p];
            }
            if (cross_start) {
                s.cross_first = cross_start[p];
                s.cross_count = cross_start[p + 1] - cross_start[p];
            }
            if (inc_start) {
                s.inc_first = inc_start[p];
                s.inc_count = inc_start[p + 1] - inc_start[p];
            }
            if (straight_start) {
                s.straight_first = straight_start[p];
                s.straight_count = straight_start[p + 1] - straight_start[p];
            }
            sources[g] = s;
            if (patch_kept) d_kept[g] = patch_kept[p];
        }

        __global__ void patch_sort_inputs(int n, const Entry* entries, unsigned* tags, Colour* values) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                tags[i] = entries[i].tag;
                values[i] = entries[i].weight;
            }
        }

        __global__ void resolve_raw_patches(int n, const int* unknowns, const int* starts, const Colour* kept,
                                            const unsigned* tags, const Colour* values, Entry* packed,
                                            UnknownSource* sources, Colour* d_kept) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= n)
                return;
            const int g = unknowns[p];
            const int begin = starts[p], end = starts[p + 1];
            int counts[4]{};
            int dest = begin;
            for (int i = begin; i < end;) {
                const unsigned tag = tags[i];
                Colour weight = values[i++];
                while (i < end && tags[i] == tag)
                    weight = weight + values[i++];
                packed[dest++] = {tag, weight};
                ++counts[tag >> 30];
            }
            UnknownSource s{};
            s.kind = SrcPatch;
            s.slot = p;
            s.row_first = begin;
            s.row_count = counts[Row];
            s.cross_first = s.row_first + s.row_count;
            s.cross_count = counts[Crossing];
            s.inc_first = s.cross_first + s.cross_count;
            s.inc_count = counts[Incident];
            s.straight_first = s.inc_first + s.inc_count;
            s.straight_count = counts[Straight];
            sources[g] = s;
            d_kept[g] = kept[p];
        }

        // Attach small additive Row deltas for missing-channel device-complete origins and count new unique keys.
        __global__ void resolve_additive_rows(const int* add_unknowns, const int* add_start, const Entry* add_entries,
                                              int add_n, int unknowns, const Entry* pilot_rows, const Entry* final_rows,
                                              UnknownSource* sources) {
            const int a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= add_n) return;
            const int g = add_unknowns[a];
            if (g < 0 || g >= unknowns) return;
            UnknownSource s = sources[g];
            if (s.kind != SrcPilot && s.kind != SrcFinal) return;
            const int beg = add_start[a];
            const int cnt = add_start[a + 1] - beg;
            if (cnt <= 0) return;
            const Entry* base = (s.kind == SrcFinal) ? final_rows : pilot_rows;
            int extra = 0;
            for (int k = 0; k < cnt; ++k) {
                const unsigned tag = add_entries[beg + k].tag;
                const int pos = lower_bound_tag(base, s.row_first, s.row_first + s.row_count, tag);
                if (pos >= s.row_first + s.row_count || base[pos].tag != tag) ++extra;
            }
            s.add_first = beg;
            s.add_count = cnt;
            s.add_extra = extra;
            s.add_mask = 7;
            sources[g] = s;
        }


        __device__ void ledger_add(Colour* dest, Colour x) {
            for (int d = 16; d; d /= 2) {
                x.x += __shfl_down_sync(0xffffffffu, x.x, d);
                x.y += __shfl_down_sync(0xffffffffu, x.y, d);
                x.z += __shfl_down_sync(0xffffffffu, x.z, d);
            }
            if (threadIdx.x % 32 == 0) {
                if (x.x)
                    atomicAdd(&dest->x, x.x);
                if (x.y)
                    atomicAdd(&dest->y, x.y);
                if (x.z)
                    atomicAdd(&dest->z, x.z);
            }
        }

        // The field ledger counts losses on the walk separately from the
        // residual kept minus landed used by the picture relation.
        __global__ void reduce_ledger(int n, int entries, const Real* measure, const UnknownSource* sources,
                                      const Result* pilot, const Result* final_results, const PatchLedger* patches,
                                      const Colour* kept, const Colour* landed, KeptTotals* totals) {
            const int g = blockIdx.x * blockDim.x + threadIdx.x;
            KeptTotals t{};
            if (g < n && g >= entries)
                t.h_kept = kept[g];
            else if (g < n) {
                const auto k = kept[g];
                t.g_kept = k;
                const Real m = measure[g];
                if (m != 0) {
                    PatchLedger data{};
                    const auto& s = sources[g];
                    if (s.kind == SrcPatch)
                        data = patches[s.slot];
                    else {
                        data.dropped = Colour{1, 1, 1} - k;
                        if (s.kind == SrcFinal || s.kind == SrcPilot) {
                            const auto& r = (s.kind == SrcFinal ? final_results : pilot)[s.slot];
                            data.absorbed = r.absorbed;
                            data.cut = r.cut;
                            data.unresolved = r.unresolved;
                            data.sink = r.sink;
                        }
                    }
                    t.emitted = m * (k + data.dropped);
                    t.kept = m * k;
                    t.landed = m * landed[g];
                    t.dropped = m * data.dropped;
                    t.absorbed = m * data.absorbed;
                    t.cut = m * data.cut;
                    t.unresolved = m * data.unresolved;
                    t.sink = m * data.sink;
                    t.lost = m * data.lost;
                    t.laid = m * data.laid;
                }
            }
            ledger_add(&totals->emitted, t.emitted);
            ledger_add(&totals->dropped, t.dropped);
            ledger_add(&totals->kept, t.kept);
            ledger_add(&totals->landed, t.landed);
            ledger_add(&totals->absorbed, t.absorbed);
            ledger_add(&totals->sink, t.sink);
            ledger_add(&totals->cut, t.cut);
            ledger_add(&totals->unresolved, t.unresolved);
            ledger_add(&totals->lost, t.lost);
            ledger_add(&totals->laid, t.laid);
            ledger_add(&totals->g_kept, t.g_kept);
            ledger_add(&totals->h_kept, t.h_kept);
        }

        __global__ void extract_counts(const UnknownSource* sources, int unknowns, int* g_counts, int* c_counts,
                                       int* i_counts, int* s_counts) {
            const int g = blockIdx.x * blockDim.x + threadIdx.x;
            if (g >= unknowns) return;
            const UnknownSource s = sources[g];
            g_counts[g] = s.row_count + s.add_extra;
            c_counts[g] = s.cross_count;
            i_counts[g] = s.inc_count;
            if (s_counts) s_counts[g] = s.straight_count;
        }

        struct PublishCounts {
            int g, crossing, incident, straight;
        };

        __global__ void collect_counts(int n, const int* g, const int* crossing, const int* incident,
                                       const int* straight, PublishCounts* counts) {
            *counts = {g[n], crossing[n], incident[n], straight ? straight[n] : 0};
        }

        // Warp-cooperative scatter for Row (0), Crossing (1), or private Incident (2).
        template <int GroupMode>
        __global__ void scatter_group(int unknowns, const UnknownSource* sources, const Entry* pilot_rows,
                                      const Entry* final_rows, const Entry* patch_rows, const Entry* add_rows,
                                      const int* start, int* target, Colour* weight, int* src_row, int* ordinal) {
            const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            if (g >= unknowns) return;
            const int beg = start[g];
            const int end = start[g + 1];
            if (beg == end) return;
            const UnknownSource s = sources[g];
            const Entry* base = (s.kind == SrcFinal)   ? final_rows
                                : (s.kind == SrcPilot) ? pilot_rows
                                                       : patch_rows;
            const int lane = threadIdx.x & 31;
            if constexpr (GroupMode == 0) {
                if (s.add_count > 0) {
                    // 2-way sorted merge of base[row_first..+row_count) and add_rows[add_first..+add_count).
                    if (lane == 0) {
                        int i = 0, j = 0, pos = beg;
                        while (i < s.row_count && j < s.add_count) {
                            const Entry eb = base[s.row_first + i];
                            Entry ea = add_rows[s.add_first + j];
                            ea.weight = mask_additive(ea.weight, s.add_mask);
                            if (s.mask_columns && !nonzero(ea.weight)) {
                                ++j;
                                continue;
                            }
                            if (eb.tag < ea.tag) {
                                target[pos] = eb.key();
                                weight[pos] = eb.weight;
                                ++i;
                            } else if (ea.tag < eb.tag) {
                                target[pos] = ea.key();
                                weight[pos] = ea.weight;
                                ++j;
                            } else {
                                target[pos] = eb.key();
                                weight[pos] = eb.weight + ea.weight;
                                ++i;
                                ++j;
                            }
                            if (src_row) src_row[pos] = g;
                            if (ordinal) ordinal[pos] = pos;
                            ++pos;
                        }
                        while (i < s.row_count) {
                            const Entry eb = base[s.row_first + i++];
                            target[pos] = eb.key();
                            weight[pos] = eb.weight;
                            if (src_row) src_row[pos] = g;
                            if (ordinal) ordinal[pos] = pos;
                            ++pos;
                        }
                        while (j < s.add_count) {
                            Entry ea = add_rows[s.add_first + j++];
                            ea.weight = mask_additive(ea.weight, s.add_mask);
                            if (s.mask_columns && !nonzero(ea.weight))
                                continue;
                            target[pos] = ea.key();
                            weight[pos] = ea.weight;
                            if (src_row) src_row[pos] = g;
                            if (ordinal) ordinal[pos] = pos;
                            ++pos;
                        }
                    }
                    return;
                }
            }
            const int off = (GroupMode == 0) ? s.row_first : (GroupMode == 1) ? s.cross_first : s.inc_first;
            for (int pos = beg + lane; pos < end; pos += 32) {
                const Entry e = base[off + (pos - beg)];
                target[pos] = e.key();
                weight[pos] = e.weight;
                if (src_row) src_row[pos] = g;
                if (ordinal) ordinal[pos] = pos;
            }
        }

        // Warp-cooperative scatter for flat Straight RelationValue array.
        __global__ void scatter_straight(int unknowns, const UnknownSource* sources, const Entry* pilot_rows,
                                         const Entry* final_rows, const Entry* patch_rows, const int* start,
                                         RelationValue* out) {
            const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            if (g >= unknowns) return;
            const int beg = start[g];
            const int end = start[g + 1];
            if (beg == end) return;
            const UnknownSource s = sources[g];
            const Entry* base = (s.kind == SrcFinal)   ? final_rows
                                : (s.kind == SrcPilot) ? pilot_rows
                                                       : patch_rows;
            const int off = s.straight_first;
            const int lane = threadIdx.x & 31;
            for (int pos = beg + lane; pos < end; pos += 32) {
                const Entry e = base[off + (pos - beg)];
                out[pos] = {g, e.key(), e.weight};
            }
        }

        __global__ void pad_targets(int capacity, const int* count, int sentinel, int* target, int* ordinal) {
            for (int i = *count + blockIdx.x * blockDim.x + threadIdx.x; i < capacity; i += blockDim.x * gridDim.x) {
                target[i] = sentinel;
                ordinal[i] = 0;
            }
        }

        __global__ void scatter_by_target(int count, const int* exact_count, const int* sorted_target,
                                          const int* sorted_ord, const int* src_row, const Colour* src_rgb,
                                          int* col_start, int* index, Colour* dst_rgb) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (exact_count)
                count = *exact_count;
            if (i >= count) return;
            const int ord = sorted_ord[i];
            index[i] = src_row[ord];
            dst_rgb[i] = src_rgb[ord];
            if (i + 1 == count || sorted_target[i + 1] != sorted_target[i]) {
                col_start[sorted_target[i] + 1] = i + 1;
            }
        }

        // A replacement column was excluded from the base, even when the replacement is empty.
        // Offsets in the delta are therefore the difference of the two source prefixes.
        __global__ void scatter_replacements(int n, const UnknownSource* sources, const Entry* patches,
                                             DeviceRelation::Csr base, const int* starts, int* target, Colour* weight,
                                             int* delta_start, int* delta_target, Colour* delta_weight,
                                             int* delta_source, int* delta_ordinal) {
            const int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
            const int lane = threadIdx.x % 32;
            if (g >= n)
                return;
            const int begin = starts[g];
            const int old = base.start[g];
            const int delta = begin - old;
            if (lane == 0) {
                delta_start[g] = delta;
                if (g == n - 1)
                    delta_start[n] = starts[n] - base.start[n];
            }
            const auto source = sources[g];
            const auto* base_weight = reinterpret_cast<const Colour*>(base.rgb);
            for (int i = lane; i < starts[g + 1] - begin; i += 32) {
                if (source.kind == SrcPatch) {
                    const Entry e = patches[source.row_first + i];
                    target[begin + i] = delta_target[delta + i] = e.key();
                    weight[begin + i] = delta_weight[delta + i] = e.weight;
                    delta_source[delta + i] = g;
                    delta_ordinal[delta + i] = delta + i;
                } else {
                    target[begin + i] = base.index[old + i];
                    weight[begin + i] = base_weight[old + i];
                }
            }
        }

        __device__ int source_rank(const int* index, int first, int end, int source) {
            const int begin = first;
            while (first < end) {
                const int mid = first + (end - first) / 2;
                if (index[mid] < source)
                    first = mid + 1;
                else
                    end = mid;
            }
            return first - begin;
        }

        struct StitchCounts {
            int delta_terms, affected_rows, affected_base_terms;
        };

        __global__ void stitch_targets(int n, DeviceRelation::Csr base, DeviceRelation::Csr delta,
                                       int* starts, int* index, Colour* weight, StitchCounts* counts) {
            const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
            const int lane = threadIdx.x % 32;
            if (row >= n)
                return;
            const int b = base.start[row], be = base.start[row + 1];
            const int d = delta.start[row], de = delta.start[row + 1];
            if (lane == 0) {
                starts[row] = b + d;
                if (row == n - 1) {
                    starts[n] = be + de;
                    counts->delta_terms = de;
                }
                if (d != de) {
                    atomicAdd(&counts->affected_rows, 1);
                    atomicAdd(&counts->affected_base_terms, be - b);
                }
            }
            const auto* bw = reinterpret_cast<const Colour*>(base.rgb);
            const auto* dw = reinterpret_cast<const Colour*>(delta.rgb);
            for (int i = b + lane; i < be; i += 32) {
                const int source = base.index[i];
                const int dest = i + d + source_rank(delta.index, d, de, source);
                index[dest] = source;
                weight[dest] = bw[i];
            }
            for (int i = d + lane; i < de; i += 32) {
                const int source = delta.index[i];
                const int dest = i + b + source_rank(base.index, b, be, source);
                index[dest] = source;
                weight[dest] = dw[i];
            }
        }

        // Exact match to publish.cuh account_g: two independent ordered sums per source unknown.
        __global__ void account_g_kernel(int n, const int* start, const int* target, const Colour* weight,
                                         const char* incoming, const Colour* kept, Colour* lost, Colour* landed) {
            const int g = blockIdx.x * blockDim.x + threadIdx.x;
            if (g >= n) return;
            Colour a{}, b{};
            for (int i = start[g]; i < start[g + 1]; ++i) {
                if (incoming[target[i]]) b = b + weight[i];
                else a = a + weight[i];
            }
            lost[g] = kept[g] - (a + b);
            if (landed) landed[g] = a;
        }

        void device_download(DeviceRelation::Csr v, int size, int* index, float* rgb) {
            if (size > 0) {
                check_cuda(cudaMemcpy(index, v.index, size * sizeof(int), cudaMemcpyDeviceToHost), "download index");
                check_cuda(cudaMemcpy(rgb, v.rgb, size * sizeof(Colour), cudaMemcpyDeviceToHost), "download rgb");
            }
        }

        void build_by_target_csr(int unknowns, int count, const int* target, const int* src_row, const Colour* src_rgb,
                                 const int* ordinal, int* dst_col_start, int* dst_index, Colour* dst_rgb,
                                 DevStorage& tmp, cudaStream_t stream, const int* exact_count = nullptr) {
            check_cuda(cudaMemsetAsync(dst_col_start, 0, (size_t(unknowns) + 1) * sizeof(int), stream),
                       "memset col_start");
            if (count <= 0) return;

            int* sorted_target = tmp.alloc<int>(count);
            int* sorted_ord = tmp.alloc<int>(count);
            const int last_key = exact_count ? unknowns : unknowns - 1;
            const int bits = std::max(1, int(std::bit_width(unsigned(last_key))));

            size_t sort_bytes = 0;
            check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, target, sorted_target, ordinal, sorted_ord,
                                                       count, 0, bits, stream),
                       "SortPairs(by_target) query");
            size_t scan_bytes = 0;
            check_cuda(cub::DeviceScan::InclusiveScan(nullptr, scan_bytes, dst_col_start, dst_col_start, MaxOffset{},
                                                      unknowns + 1, stream),
                       "InclusiveScan(MaxOffset) query");
            char* scratch = tmp.alloc<char>(std::max(sort_bytes, scan_bytes));

            check_cuda(cub::DeviceRadixSort::SortPairs(scratch, sort_bytes, target, sorted_target, ordinal, sorted_ord,
                                                       count, 0, bits, stream),
                       "SortPairs(by_target)");
            scatter_by_target<<<(count + 255) / 256, 256, 0, stream>>>(
                count, exact_count, sorted_target, sorted_ord, src_row, src_rgb, dst_col_start, dst_index, dst_rgb);
            check_cuda(cudaGetLastError(), "scatter_by_target");
            check_cuda(cub::DeviceScan::InclusiveScan(scratch, scan_bytes, dst_col_start, dst_col_start, MaxOffset{},
                                                      unknowns + 1, stream),
                       "InclusiveScan(MaxOffset)");
        }
    }  // namespace

    struct RegisteredOutputs {
        std::vector<void*> addresses;

        template <class T> void pin(std::vector<T>& values) {
            if (values.empty())
                return;
            check_cuda(cudaHostRegister(values.data(), values.size() * sizeof(T), cudaHostRegisterDefault),
                       "register publication vector");
            addresses.push_back(values.data());
        }

        void release_last() {
            cudaHostUnregister(addresses.back());
            addresses.pop_back();
        }

        ~RegisteredOutputs() {
            while (!addresses.empty())
                release_last();
        }
    };

    struct PreparedDownload {
        PublishOutput host;
        char* pinned{};
        RelationValue* straight_pinned{};
        cudaStream_t stream{};
        cudaEvent_t ready{};
        CopyEvents events;

        bool direct{};

        void prepare_direct(size_t n, size_t straight) {
            size_download(host, n, true, false, straight);
            auto pins = std::make_shared<RegisteredOutputs>();
            for (auto* offsets : {&host.row_start, &host.col_start, &host.cross_start, &host.inc_start})
                pins->pin(*offsets);
            pins->pin(host.kept);
            pins->pin(host.lost);
            pins->pin(host.straight_inc);
            host.registration = std::move(pins);
        }

        ~PreparedDownload() {
            if (direct)
                cudaHostUnregister(&host.totals);
            if (stream)
                cudaStreamDestroy(stream);
            if (ready)
                cudaEventDestroy(ready);
            if (pinned)
                cudaFreeHost(pinned);
            if (straight_pinned)
                cudaFreeHost(straight_pinned);
        }

        void receive(Downloads& copies, cudaStream_t producer) {
#if CUDART_VERSION >= 13000
            if (!direct) {
                size_t offset = 0;
                for (size_t i = 0; i < copies.count; ++i) {
                    if (!copies.staged[i]) {
                        copies.staged[i] = pinned + offset;
                        offset += copies.sizes[i];
                    }
                }
            }
            // Batch copies cannot use the producer's legacy null stream.
            check_cuda(cudaEventRecord(ready, producer), "record publication readiness");
            check_cuda(cudaStreamWaitEvent(stream, ready), "wait for publication readiness");
            check_cuda(cudaEventRecord(events.begin, stream), "record download start");
            cudaMemcpyAttributes attributes{};
            attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            size_t first = 0;
            try {
                check_cuda(cudaMemcpyBatchAsync(direct ? copies.destination : copies.staged, copies.source,
                                                copies.sizes, copies.count, &attributes, &first, 1, stream),
                           "batched publication download");
                check_cuda(cudaEventRecord(events.end, stream), "record download completion");
                check_cuda(cudaEventSynchronize(events.end), "wait for publication download");
            } catch (...) {
                // A partial submission must finish before its borrowed sources or destinations retire.
                cudaStreamSynchronize(stream);
                throw;
            }
#endif
        }

        void materialize(const Downloads& copies) const {
            for (size_t i = 0; i < copies.count; ++i)
                std::memcpy(copies.destination[i], copies.staged[i], copies.sizes[i]);
        }
    };

    std::shared_ptr<PreparedDownload> prepare_download(int unknowns, bool want_flight, bool reduced) {
#if CUDART_VERSION >= 13000
        const auto* enabled = std::getenv("BOLT_KEPT_T3_PINNED");
        const auto* setting = std::getenv("BOLT_KEPT_T3_DIRECT");
        const bool direct = reduced && setting && *setting == '1';
        if (unknowns <= 0 || (!direct && (!enabled || *enabled != '1')))
            return {};
        auto prepared = std::make_shared<PreparedDownload>();
        check_cuda(cudaStreamCreateWithFlags(&prepared->stream, cudaStreamNonBlocking),
                   "create publication download stream");
        check_cuda(cudaEventCreateWithFlags(&prepared->ready, cudaEventDisableTiming),
                   "create publication ready event");
        prepared->events.create();
        const size_t n = unknowns;
        if (direct) {
            prepared->prepare_direct(n, want_flight ? n : 0);
            check_cuda(cudaHostRegister(&prepared->host.totals, sizeof(KeptTotals), cudaHostRegisterDefault),
                       "register publication totals");
            prepared->direct = true;
            return prepared;
        }
        // Pre-touch consumer pages. The Flight vector's capacity does not limit the DMA span.
        size_download(prepared->host, n, true, !reduced, want_flight ? n : 0);
        if (!reduced)
            prepared->host.ledger_kept.resize(n);
        const size_t bytes =
            4 * (n + 1) * sizeof(int) + 2 * n * sizeof(Colour) + (reduced ? sizeof(KeptTotals) : n * sizeof(Colour));
        check_cuda(cudaHostAlloc(&prepared->pinned, bytes, cudaHostAllocDefault),
                   "reserve pinned publication download");
        return prepared;
#else
        return {};
#endif
    }

    std::shared_ptr<const DeviceRelation> publish_base_target(const PublishInput& in, const TargetReady& ready) {
        auto relation = std::make_shared<PublishedDeviceRelation>();
        check_cuda(cudaGetDevice(&relation->device), "base target device");
        check_cuda(cudaStreamCreateWithFlags(&relation->stream.value, cudaStreamNonBlocking), "base publication stream");
        const auto stream = relation->stream.value;
        relation->storage.pool_stream = stream;
        DevStorage tmp(stream);
        const int n = relation->unknowns = in.unknowns;
        const size_t capacity = size_t(in.pilot.folded_rows) + in.final_pass.folded_rows + in.column_count;
        if (capacity > INT_MAX)
            throw std::length_error("base target CSR capacity exceeds int range");
        const int extent = relation->target_capacity = int(capacity);
        relation->target_provisional = true;

        auto* sources = tmp.alloc<UnknownSource>(n);
        auto* kept = tmp.alloc<Colour>(n);
        check_cuda(cudaMemsetAsync(sources, 0, size_t(n) * sizeof(UnknownSource), stream), "clear base sources");
        resolve_passes(in, n, sources, kept, stream);
        const int excluded = int(in.excluded_sources->size());
        if (excluded) {
            auto* excluded_device = tmp.upload(*in.excluded_sources, stream);
            exclude_patches<<<(excluded + 255) / 256, 256, 0, stream>>>(excluded, excluded_device, sources);
            check_cuda(cudaGetLastError(), "exclude replacement columns");
        }

        auto* starts = relation->storage.alloc<int>(size_t(n) + 1);
        auto* target = relation->storage.alloc<int>(extent);
        auto* weight = relation->storage.alloc<Colour>(extent);
        auto* target_starts = relation->storage.alloc<int>(size_t(n) + 1);
        auto* target_index = relation->storage.alloc<int>(extent);
        auto* target_weight = relation->storage.alloc<Colour>(extent);
        relation->by_source = {starts, target, reinterpret_cast<float*>(weight)};
        relation->by_target = {target_starts, target_index, reinterpret_cast<float*>(target_weight)};
        check_cuda(cudaMemsetAsync(starts, 0, sizeof(int), stream), "zero base start");
        count_rows<<<(n + 255) / 256, 256, 0, stream>>>(n, sources, starts);
        check_cuda(cudaGetLastError(), "count base rows");
        size_t bytes = 0;
        check_cuda(cub::DeviceScan::InclusiveSum(nullptr, bytes, starts, starts, n + 1, stream), "base scan size");
        auto* scratch = tmp.alloc<char>(bytes);
        check_cuda(cub::DeviceScan::InclusiveSum(scratch, bytes, starts, starts, n + 1, stream), "base scan");
        const int* exact = starts + n;
        auto* source_row = tmp.alloc<int>(extent);
        auto* ordinal = tmp.alloc<int>(extent);
        if (extent) {
            scatter_group<0><<<(n + 3) / 4, 128, 0, stream>>>(
                n, sources, in.pilot.d_rows, in.final_pass.d_rows, nullptr, in.column_entries, starts, target,
                weight, source_row, ordinal);
            pad_targets<<<std::min(4096, (extent - 1) / 256 + 1), 256, 0, stream>>>(extent, exact, n, target, ordinal);
            check_cuda(cudaGetLastError(), "scatter base rows");
        }
        build_by_target_csr(n, extent, target, source_row, weight, ordinal, target_starts, target_index,
                            target_weight, tmp, stream, exact);
        relation->exit_scale = relation->storage.upload(*in.exit_scale, stream);
        relation->exit_scale_count = int(in.exit_scale->size());
        if (auto* image = kept_arena ? kept_arena->scene() : nullptr; image && image->base_target_rows) {
            check_cuda(cudaEventRecord(image->base_target_rows, stream), "time base target rows");
            image->base_target_rows_recorded = true;
        }
        check_cuda(cudaEventCreateWithFlags(&relation->target_ready, cudaEventDisableTiming), "create base target event");
        check_cuda(cudaEventRecord(relation->target_ready, stream), "record base target event");
        ready(relation, *in.by_lines);
        return relation;
    }

    PublishOutput publish_device(const PublishInput& in, const TargetReady& ready) {
        static_assert(sizeof(Colour) == 3 * sizeof(float));
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };

        PublishOutput out;
        int dev = -1;
        check_cuda(cudaGetDevice(&dev), "cudaGetDevice");

        auto g_rel = std::make_shared<PublishedDeviceRelation>();
        auto c_rel = std::make_shared<PublishedDeviceRelation>();
        auto i_rel = std::make_shared<PublishedDeviceRelation>();
        for (auto* r : {g_rel.get(), c_rel.get(), i_rel.get()}) {
            r->device = dev;
            r->unknowns = in.unknowns;
            r->download = &device_download;
        }

        if (in.unknowns <= 0) {
            out.device_g = g_rel;
            out.device_crossings = c_rel;
            out.device_incidents = i_rel;
            return out;
        }

        const auto t0 = Clock::now();
        host_trace::Span span("publish_resolve_counts");
        const int n = in.unknowns;
        cudaStream_t stream = in.stream;
        DevStorage tmp(stream);

        UnknownSource* d_sources = tmp.alloc<UnknownSource>(n);
        Colour* d_kept = tmp.alloc<Colour>(n);
        check_cuda(cudaMemsetAsync(d_sources, 0, size_t(n) * sizeof(UnknownSource), stream), "zero sources");
        check_cuda(cudaMemsetAsync(d_kept, 0, size_t(n) * sizeof(Colour), stream), "zero kept");

        // Resolve the same source for G and each accounting sidecar.
        resolve_passes(in, n, d_sources, d_kept, stream);

        Entry* d_patch_row = nullptr;
        Entry* d_patch_cross = nullptr;
        Entry* d_patch_inc = nullptr;
        Entry* d_patch_straight = nullptr;
        if (in.host_patches && !in.host_patches->unknowns.empty()) {
            const auto& hp = *in.host_patches;
            const int pcount = int(hp.unknowns.size());
            int* d_p_unk = tmp.upload(hp.unknowns, stream);
            Colour* d_p_kept = tmp.upload(hp.kept, stream);
            if (!hp.raw_start.empty()) {
                const int count = int(hp.raw_entries.size());
                const int* starts = tmp.upload(hp.raw_start, stream);
                d_patch_row = tmp.upload(hp.raw_entries, stream);
                unsigned* sorted_tags = nullptr;
                Colour* sorted_values = nullptr;
                if (count) {
                    auto* tags = tmp.alloc<unsigned>(count);
                    auto* values = tmp.alloc<Colour>(count);
                    sorted_tags = tmp.alloc<unsigned>(count);
                    sorted_values = tmp.alloc<Colour>(count);
                    patch_sort_inputs<<<(count + 255) / 256, 256, 0, stream>>>(count, d_patch_row, tags, values);
                    check_cuda(cudaGetLastError(), "patch sort inputs");
                    size_t bytes = 0;
                    auto sort = [&](void* work) {
                        check_cuda(cub::DeviceSegmentedRadixSort::SortPairs(work, bytes, tags, sorted_tags, values,
                                                                            sorted_values, count, pcount, starts,
                                                                            starts + 1, 0, 32, stream),
                                   "sort host patches");
                    };
                    sort(nullptr);
                    sort(tmp.alloc<char>(bytes));
                }
                d_patch_cross = d_patch_inc = d_patch_straight = d_patch_row;
                resolve_raw_patches<<<(pcount + 255) / 256, 256, 0, stream>>>(
                    pcount, d_p_unk, starts, d_p_kept, sorted_tags, sorted_values, d_patch_row, d_sources, d_kept);
                check_cuda(cudaGetLastError(), "resolve raw host patches");
            } else {
                int* d_p_rstart = tmp.upload(hp.row_start, stream);
                int* d_p_cstart = tmp.upload(hp.cross_start, stream);
                int* d_p_istart = tmp.upload(hp.inc_start, stream);
                int* d_p_sstart = tmp.upload(hp.straight_start, stream);

                d_patch_row = tmp.upload(hp.row_entries, stream);
                d_patch_cross = tmp.upload(hp.cross_entries, stream);
                d_patch_inc = tmp.upload(hp.inc_entries, stream);
                d_patch_straight = tmp.upload(hp.straight_entries, stream);
                resolve_host_patches<<<(pcount + 255) / 256, 256, 0, stream>>>(
                    d_p_unk, d_p_rstart, d_p_cstart, d_p_istart, d_p_sstart, d_p_kept, pcount, n, d_sources, d_kept);
                check_cuda(cudaGetLastError(), "resolve_host_patches");
            }
        }

        const Entry* d_add_rows = in.column_entries;
        if (!in.column_start && in.additive_rows && !in.additive_rows->unknowns.empty()) {
            const auto& ar = *in.additive_rows;
            const int acount = int(ar.unknowns.size());
            int* d_a_unk = tmp.upload(ar.unknowns, stream);
            int* d_a_rstart = tmp.upload(ar.row_start, stream);
            d_add_rows = tmp.upload(ar.row_entries, stream);
            resolve_additive_rows<<<(acount + 255) / 256, 256, 0, stream>>>(
                d_a_unk, d_a_rstart, d_add_rows, acount, n, in.pilot.d_rows, in.final_pass.d_rows, d_sources);
            check_cuda(cudaGetLastError(), "resolve_additive_rows");
        }

        // 2. Scan CSR offsets for G, crossings, private incidents, and (optionally) straight_inc.
        int* g_row_start = g_rel->storage.alloc<int>(size_t(n) + 1);
        int* c_row_start = c_rel->storage.alloc<int>(size_t(n) + 1);
        int* i_src_start = tmp.alloc<int>(size_t(n) + 1);
        int* s_row_start = in.want_flight ? tmp.alloc<int>(size_t(n) + 1) : nullptr;

        check_cuda(cudaMemsetAsync(g_row_start, 0, sizeof(int), stream), "zero g_row_start[0]");
        check_cuda(cudaMemsetAsync(c_row_start, 0, sizeof(int), stream), "zero c_row_start[0]");
        check_cuda(cudaMemsetAsync(i_src_start, 0, sizeof(int), stream), "zero i_src_start[0]");
        if (s_row_start) check_cuda(cudaMemsetAsync(s_row_start, 0, sizeof(int), stream), "zero s_row_start[0]");

        extract_counts<<<(n + 255) / 256, 256, 0, stream>>>(
            d_sources, n, g_row_start + 1, c_row_start + 1, i_src_start + 1, s_row_start ? s_row_start + 1 : nullptr);
        check_cuda(cudaGetLastError(), "extract_counts");

        size_t scan_bytes = 0;
        check_cuda(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, g_row_start, g_row_start, n + 1, stream),
                   "InclusiveSum query");
        char* scan_scratch = tmp.alloc<char>(scan_bytes);
        check_cuda(cub::DeviceScan::InclusiveSum(scan_scratch, scan_bytes, g_row_start, g_row_start, n + 1, stream),
                   "InclusiveSum G");
        check_cuda(cub::DeviceScan::InclusiveSum(scan_scratch, scan_bytes, c_row_start, c_row_start, n + 1, stream),
                   "InclusiveSum crossings");
        check_cuda(cub::DeviceScan::InclusiveSum(scan_scratch, scan_bytes, i_src_start, i_src_start, n + 1, stream),
                   "InclusiveSum incidents");
        if (s_row_start) {
            check_cuda(cub::DeviceScan::InclusiveSum(scan_scratch, scan_bytes, s_row_start, s_row_start, n + 1, stream),
                       "InclusiveSum straight");
        }

        PublishCounts counts{};
        if (in.column_start) {
            auto* d_counts = tmp.alloc<PublishCounts>(1);
            collect_counts<<<1, 1, 0, stream>>>(n, g_row_start, c_row_start, i_src_start, s_row_start, d_counts);
            check_cuda(cudaGetLastError(), "collect publication counts");
            check_cuda(kept_copy_async(&counts, d_counts, sizeof(counts), cudaMemcpyDeviceToHost, stream),
                       "copy publication counts");
        } else {
            const auto copy_count = [&](int& count, const int* start) {
                check_cuda(kept_copy_async(&count, start + n, sizeof(int), cudaMemcpyDeviceToHost, stream),
                           "copy publication count");
            };
            copy_count(counts.g, g_row_start);
            copy_count(counts.crossing, c_row_start);
            copy_count(counts.incident, i_src_start);
            if (s_row_start)
                copy_count(counts.straight, s_row_start);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync nnz totals");
        const auto [g_nnz, c_nnz, i_nnz, s_nnz] = counts;
        const auto t1 = Clock::now();
        span.next("publish_enqueue_csr");

        constexpr int warps_per_block = 4;
        const int scatter_grid = (n + warps_per_block - 1) / warps_per_block;

        // 3a. G: by_source + by_target CSR (device-only).
        g_rel->nnz = g_nnz;
        int* g_target = g_rel->storage.alloc<int>(g_nnz);
        Colour* g_weight = g_rel->storage.alloc<Colour>(g_nnz);
        int* g_col_start = g_rel->storage.alloc<int>(size_t(n) + 1);
        int* g_col_index = g_rel->storage.alloc<int>(g_nnz);
        Colour* g_col_rgb = g_rel->storage.alloc<Colour>(g_nnz);
        g_rel->by_source = {g_row_start, g_target, reinterpret_cast<float*>(g_weight)};
        g_rel->by_target = {g_col_start, g_col_index, reinterpret_cast<float*>(g_col_rgb)};
        StitchCounts* d_stitch = nullptr;
        if (in.base_target) {
            const auto& base = *in.base_target;
            check_cuda(cudaStreamWaitEvent(stream, base.target_ready, 0), "wait for base publication");
            const auto* patches = in.host_patches;
            const int capacity = patches ? int(patches->raw_entries.size() + patches->row_entries.size()) : 0;
            auto* delta_start = tmp.alloc<int>(size_t(n) + 1);
            auto* delta_target = tmp.alloc<int>(capacity);
            auto* delta_weight = tmp.alloc<Colour>(capacity);
            auto* delta_source = tmp.alloc<int>(capacity);
            auto* delta_ordinal = tmp.alloc<int>(capacity);
            scatter_replacements<<<scatter_grid, warps_per_block * 32, 0, stream>>>(
                n, d_sources, d_patch_row, base.by_source, g_row_start, g_target, g_weight, delta_start,
                delta_target, delta_weight, delta_source, delta_ordinal);
            if (capacity)
                pad_targets<<<std::min(4096, (capacity - 1) / 256 + 1), 256, 0, stream>>>(
                    capacity, delta_start + n, n, delta_target, delta_ordinal);
            check_cuda(cudaGetLastError(), "scatter replacement columns");
            auto* starts = tmp.alloc<int>(size_t(n) + 1);
            auto* index = tmp.alloc<int>(capacity);
            auto* rgb = tmp.alloc<Colour>(capacity);
            build_by_target_csr(n, capacity, delta_target, delta_source, delta_weight, delta_ordinal, starts, index,
                                rgb, tmp, stream, delta_start + n);
            d_stitch = tmp.alloc<StitchCounts>(1);
            check_cuda(cudaMemsetAsync(d_stitch, 0, sizeof(StitchCounts), stream), "clear stitch counts");
            const DeviceRelation::Csr delta{starts, index, reinterpret_cast<float*>(rgb)};
            stitch_targets<<<scatter_grid, warps_per_block * 32, 0, stream>>>(n, base.by_target, delta, g_col_start,
                                                                            g_col_index, g_col_rgb, d_stitch);
            check_cuda(cudaGetLastError(), "stitch target rows");
        } else if (g_nnz > 0) {
            int* g_src = tmp.alloc<int>(g_nnz);
            int* g_ord = tmp.alloc<int>(g_nnz);
            scatter_group<0><<<scatter_grid, warps_per_block * 32, 0, stream>>>(
                n, d_sources, in.pilot.d_rows, in.final_pass.d_rows, d_patch_row, d_add_rows, g_row_start, g_target,
                g_weight, g_src, g_ord);
            check_cuda(cudaGetLastError(), "scatter_group<Row>");
            build_by_target_csr(n, g_nnz, g_target, g_src, g_weight, g_ord, g_col_start, g_col_index, g_col_rgb, tmp,
                                stream);
        } else {
            check_cuda(cudaMemsetAsync(g_col_start, 0, (size_t(n) + 1) * sizeof(int), stream), "zero g_col_start");
        }

        if (in.exit_scale) {
            g_rel->exit_scale = g_rel->storage.upload(*in.exit_scale, stream);
            g_rel->exit_scale_count = int(in.exit_scale->size());
            if (auto* image = kept_arena ? kept_arena->scene() : nullptr; in.base_target && image)
                g_rel->delta_commit_clock = image->delta_commit;
            check_cuda(cudaEventCreateWithFlags(&g_rel->target_ready, cudaEventDisableTiming), "create target ready");
            check_cuda(cudaEventRecord(g_rel->target_ready, stream), "record target ready");
            ready(g_rel, *in.by_lines);
        }

        if (auto* image = kept_arena ? kept_arena->scene() : nullptr; image && image->target_rows) {
            check_cuda(cudaEventRecord(image->target_rows, stream), "time target rows");
            image->target_rows_recorded = true;
        }

        // 3b. Crossings: by_source CSR only (device-only).
        c_rel->nnz = c_nnz;
        int* c_target = c_rel->storage.alloc<int>(c_nnz);
        Colour* c_weight = c_rel->storage.alloc<Colour>(c_nnz);
        c_rel->by_source = {c_row_start, c_target, reinterpret_cast<float*>(c_weight)};
        c_rel->by_target = {};
        if (c_nnz > 0) {
            scatter_group<1><<<scatter_grid, warps_per_block * 32, 0, stream>>>(
                n, d_sources, in.pilot.d_rows, in.final_pass.d_rows, d_patch_cross, nullptr, c_row_start, c_target,
                c_weight, nullptr, nullptr);
            check_cuda(cudaGetLastError(), "scatter_group<Crossing>");
        }

        // 3c. Private incidents (receiver >= entry_count): by_target CSR (device-only).
        i_rel->nnz = i_nnz;
        int* i_col_start = i_rel->storage.alloc<int>(size_t(n) + 1);
        int* i_col_index = i_rel->storage.alloc<int>(i_nnz);
        Colour* i_col_rgb = i_rel->storage.alloc<Colour>(i_nnz);
        i_rel->by_source = {};
        i_rel->by_target = {i_col_start, i_col_index, reinterpret_cast<float*>(i_col_rgb)};
        if (i_nnz > 0) {
            int* i_target = tmp.alloc<int>(i_nnz);
            Colour* i_weight = tmp.alloc<Colour>(i_nnz);
            int* i_src = tmp.alloc<int>(i_nnz);
            int* i_ord = tmp.alloc<int>(i_nnz);
            scatter_group<2><<<scatter_grid, warps_per_block * 32, 0, stream>>>(
                n, d_sources, in.pilot.d_rows, in.final_pass.d_rows, d_patch_inc, nullptr, i_src_start, i_target,
                i_weight, i_src, i_ord);
            check_cuda(cudaGetLastError(), "scatter_group<Incident>");
            build_by_target_csr(n, i_nnz, i_target, i_src, i_weight, i_ord, i_col_start, i_col_index, i_col_rgb, tmp,
                                stream);
        } else {
            check_cuda(cudaMemsetAsync(i_col_start, 0, (size_t(n) + 1) * sizeof(int), stream), "zero i_col_start");
        }

        // 3d. Straight entries (when flight == true): flat device scatter -> single D2H copy.
        RelationValue* d_straight = nullptr;
        if (in.want_flight && s_nnz > 0) {
            d_straight = tmp.alloc<RelationValue>(s_nnz);
            scatter_straight<<<scatter_grid, warps_per_block * 32, 0, stream>>>(
                n, d_sources, in.pilot.d_rows, in.final_pass.d_rows, d_patch_straight, s_row_start, d_straight);
            check_cuda(cudaGetLastError(), "scatter_straight");
        }
        const auto t2 = Clock::now();
        span.next("publish_enqueue_account");

        // 4. Device-side kept / lost / landed accounting (account_g).
        const char* d_inc = in.d_incoming;
        if (!d_inc && in.h_incoming && !in.h_incoming->empty()) {
            d_inc = tmp.upload(*in.h_incoming, stream);
        }
        Colour* d_lost = tmp.alloc<Colour>(n);
        Colour* d_landed = in.want_landed ? tmp.alloc<Colour>(n) : nullptr;
        if (d_inc) {
            account_g_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                n, g_row_start, g_target, g_weight, d_inc, d_kept, d_lost, d_landed);
            check_cuda(cudaGetLastError(), "account_g_kernel");
        } else {
            check_cuda(kept_copy_async(d_lost, d_kept, size_t(n) * sizeof(Colour), cudaMemcpyDeviceToDevice, stream),
                       "copy kept->lost");
            if (d_landed) check_cuda(cudaMemsetAsync(d_landed, 0, size_t(n) * sizeof(Colour), stream), "zero landed");
        }
        KeptTotals* totals = nullptr;
        if (in.entry_measure) {
            const PatchLedger* patch = in.host_patches ? tmp.upload(in.host_patches->ledger, stream) : nullptr;
            totals = tmp.alloc<KeptTotals>(1);
            check_cuda(cudaMemsetAsync(totals, 0, sizeof(KeptTotals), stream), "clear ledger");
            reduce_ledger<<<(n + 255) / 256, 256, 0, stream>>>(n, in.entry_count, in.entry_measure, d_sources,
                                                               in.pilot.d_results, in.final_pass.d_results, patch,
                                                               d_kept, d_landed, totals);
            check_cuda(cudaGetLastError(), "reduce_ledger");
        }
        const auto t3 = Clock::now();
        span.next("publish_grow_output_vectors");

        const size_t straight = in.want_flight && s_nnz > 0 ? s_nnz : 0;
        auto* prepared = in.download;
        const bool pinned = prepared && (!prepared->direct || totals);
        auto& host = pinned ? prepared->host : out;
        const bool direct = pinned && prepared->direct;
        // Each publication hands the allocations to its own relation.
        if (direct && !host.registration)
            prepared->prepare_direct(n, straight);
        const bool grow = direct && straight > host.straight_inc.capacity();
        if (grow) {
            auto& pins = *host.registration;
            if (!host.straight_inc.empty())
                pins.release_last();
            host.straight_inc.resize(straight);
            pins.pin(host.straight_inc);
        }
        // Flight length comes from the same scan total that sizes d_straight.
        size_download(host, n, i_nnz > 0, in.want_landed && !totals, straight);
        if (pinned && !direct && straight)
            check_cuda(
                cudaHostAlloc(&prepared->straight_pinned, straight * sizeof(RelationValue), cudaHostAllocDefault),
                "allocate pinned straight output");
        const double host_prepare_ms = ms(Clock::now() - t3);
        Downloads copies;
        copies.add(host.row_start, g_row_start);
        copies.add(host.col_start, g_col_start);
        copies.add(host.cross_start, c_row_start);
        copies.add(host.inc_start, i_col_start);
        copies.add(host.kept, d_kept);
        copies.add(host.lost, d_lost);
        copies.add(host.landed, d_landed);
        copies.add(host.straight_inc, d_straight, pinned ? prepared->straight_pinned : nullptr);
        if (totals)
            copies.add(&host.totals, totals, 1);

        span.next("publish_download_and_host_copy");
        const bool log = std::getenv("BOLT_KEPT_SWEEP_LOG");
        CopyEvents legacy_events;
        const CopyEvents* events = &legacy_events;
        double materialize_ms = 0;
        if (pinned) {
            prepared->receive(copies, stream);
            events = &prepared->events;
            const auto start = Clock::now();
            if (!direct)
                prepared->materialize(copies);
            if (in.want_landed && !totals)
                std::memcpy(host.ledger_kept.data(), host.kept.data(), size_t(n) * sizeof(Colour));
            else
                host.ledger_kept.clear();
            out = std::move(host);
            materialize_ms = ms(Clock::now() - start);
        } else {
            if (log) {
                legacy_events.create();
                check_cuda(cudaEventRecord(legacy_events.begin, stream), "record download start");
            }
            for (size_t i = 0; i < copies.count; ++i)
                check_cuda(kept_copy_async(copies.destination[i], copies.source[i], copies.sizes[i],
                                           cudaMemcpyDeviceToHost, stream),
                           "publication download");
            if (log)
                check_cuda(cudaEventRecord(legacy_events.end, stream), "record download completion");
            check_cuda(cudaStreamSynchronize(stream), "sync publish_device");
        }
        if (d_stitch && log) {
            StitchCounts stitch{};
            check_cuda(cudaMemcpy(&stitch, d_stitch, sizeof(stitch), cudaMemcpyDeviceToHost), "read stitch counts");
            std::printf("T3_DELTA terms=%d affected_rows=%d affected_base_terms=%d target_payload_bytes=%zu\n",
                        stitch.delta_terms, stitch.affected_rows, stitch.affected_base_terms,
                        size_t(2) * g_nnz * (sizeof(int) + sizeof(Colour)));
        }
        const auto t4 = Clock::now();
        span.finish();
        if (log) {
            float device_ms = 0;
            check_cuda(cudaEventElapsedTime(&device_ms, events->begin, events->end), "publication download span");
            std::printf("T3_DOWNLOAD pinned=%d bytes=%zu span_ms=%.3f host_prepare_ms=%.3f materialize_ms=%.3f "
                        "direct=%d flight_growth=%d\n",
                        int(pinned), copies.bytes, double(device_ms), host_prepare_ms, materialize_ms, int(direct),
                        int(grow));
        }
        out.g_nnz = g_nnz;
        out.cross_nnz = c_nnz;
        out.inc_nnz = i_nnz;
        out.straight_nnz = s_nnz;
        out.device_g = g_rel;
        out.device_crossings = c_rel;
        out.device_incidents = i_rel;
        out.resolve_ms = ms(t1 - t0);
        out.csr_ms = ms(t2 - t1);
        out.account_ms = ms(t3 - t2);
        out.copy_ms = ms(t4 - t3);
        return out;
    }

}  // namespace bolt::resident::sweep
