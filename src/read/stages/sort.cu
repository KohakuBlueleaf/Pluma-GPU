// The sort stage. classify: one thread a line (the work of a line is the same few lookups); the order: a radix sort of the lines by
// (queue, cell), which is the compaction with the grouping by cell in one pass (cub). Lengths: 129,600 to 2,073,600 lines.
#include <algorithm>
#include <vector>

#include <cub/cub.cuh>

#include "src/read/physics/lobe_mask.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/spawn.cuh"
#include "src/read/physics/stride.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

#ifdef BCU_WALK_COUNTERS
        struct ClassifyWave {
            int lines;
            float ms;
            unsigned largest[4];  // the largest lookups of one line of the wave (locator pieces, entry polygons, key steps, fragments)
        };
        std::vector<ClassifyWave> g_classify_waves;
        std::vector<unsigned> g_classify_lines[4];
#endif

        // The place of the count of the lines left to a warp (queues.counts) and the list of them (queues.scratch_index, which the sort does not use before the reading).
        constexpr int LATER = Q_COUNT;

        // What the class of the line q is: its queue, patch, sort key and row class are kept, and the line is counted in its queue.
        __device__ void store_class(const Picture& picture, const Queues& queues, int q, int cell, const Classified& c) {
            queues.queue_of[q] = c.queue;
            queues.patch_of[q] = c.patch;
            queues.key[q] = (static_cast<unsigned>(c.queue) << 20) | static_cast<unsigned>(cell < 0 ? 0 : cell);
            picture.klass[q] = c.klass;
            if (c.queue != Q_NONE) {
                atomicAdd(&queues.counts[c.queue], 1);
            }
        }

        // The class of the line q (one thread a line: the work of a line is a few table lookups; lines: 0.13 M to 2.1 M). A line whose piece has more candidate
        // fragments than LOOKUP_FEW is put in the list for classify_long_kernel (a warp a line) and kept nowhere else yet.
        __device__ void classify_line(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, int q) {
            Classified c{Q_NONE, ROW_NOT_EVENT, -1};
            const int cell = events.cell[q];
#ifdef BCU_WALK_COUNTERS
            const long long began = clock64();
            walk_add(WC_CLS_LINES, events.kind[q] == KIND_EVENT && cell >= 0 ? 1 : 0);
            walk_add(WC_CLS_FACE, events.kind[q] == KIND_EVENT && cell >= 0 && scene.piece_face[scene.piece_first[cell] + events.piece[q]] >= 0 ? 1 : 0);
#endif
            if (events.kind[q] == KIND_EVENT && cell >= 0) {
                const Placement placement = load_placement(scene, cell);
                const float4 d = lines.direction[q], p = events.point[q];
                if (!classify_event(SoloTeam{}, scene, cell, events.piece[q], events.back[q] != 0, make3(p.x, p.y, p.z), to_local_direction(placement, make3(d.x, d.y, d.z)), &c, LOOKUP_FEW)) {
                    queues.scratch_index[atomicAdd(&queues.counts[LATER], 1)] = q;
                    return;
                }
            } else if (events.kind[q] == KIND_EMPTY_SPACE) {
                c = Classified{Q_SKY, 0, -1};
            }
            store_class(picture, queues, q, cell, c);
#ifdef BCU_WALK_COUNTERS
            walk_fine(WF_CLS_CYCLES, static_cast<float>(clock64() - began));
#endif
        }

        // The lines classify_line left to a warp: a warp a line, the candidates of its piece 32 at a time (the same answer).
        __global__ void classify_long_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture,
                                             const __grid_constant__ Queues queues) {
            for_each_warp(queues.counts[LATER], [&](int i) {
                const int q = queues.scratch_index[i];
                const int cell = events.cell[q];
                const Placement placement = load_placement(scene, cell);
                const float4 d = lines.direction[q], p = events.point[q];
                Classified c{Q_NONE, ROW_NOT_EVENT, -1};
                classify_event(WarpTeam{}, scene, cell, events.piece[q], events.back[q] != 0, make3(p.x, p.y, p.z), to_local_direction(placement, make3(d.x, d.y, d.z)), &c);
                if ((threadIdx.x & 31u) == 0) {
                    store_class(picture, queues, q, cell, c);
                }
            });
        }

        // The step's lines: the events whose spawn needs the patch (a rough surface or a coat: the lobes' mask reads the patch's axis) are classified now, the others
        // wait for the reading (queue_of unset). Each event that can give lines goes to the list of its spawn (a smooth glass or mirror: a thread; a partly covered
        // surface or a coated glass or mirror: a warp; the others of a rough surface or a coat when their mask is made), and the lattices the lines owe are counted.
        __global__ void classify_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture,
                                        const __grid_constant__ Queues queues, const __grid_constant__ PathPool pool, const __grid_constant__ DirectionalRead read) {
            int owed = 0;
            for_each_item(lines.wave[W_STEP], [&](int i) {
                const int q = lines.wave[W_AT] + i;
                bool needs_patch = false;
                if (events.kind[q] == KIND_EVENT && events.cell[q] >= 0) {
                    const int cell = events.cell[q], material = scene.piece_mat[scene.piece_first[cell] + events.piece[q]];
                    needs_patch = lobe_mask_used(scene, material);
                    owed += lattice_owed(scene, lines, events, q) ? 1 : 0;
                    if (smooth_material(scene, material)) {
                        read.list_smooth[atomicAdd(&read.counts[4], 1)] = q;
                    } else if (spawn_by_warp_always(scene, material)) {
                        read.list_warp[atomicAdd(&read.counts[5], 1)] = q;
                    }
                }
                if (needs_patch) {
                    classify_line(scene, lines, events, picture, queues, q);
                } else {
                    queues.queue_of[q] = Q_UNSET;
                }
            });
            owed = warp_count(owed);
            if ((threadIdx.x & 31u) == 0 && owed != 0) {
                atomicAdd(pool.count + PP_OWED, owed);
                atomicAdd(pool.count + PP_OWED_ALL, owed);
            }
        }

        // The slots that are read: the lines not classified at their step.
        __global__ void classify_late_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture,
                                             const __grid_constant__ Queues queues) {
            for_each_item(lines.wave[W_FILLED], [&](int q) {
                if (queues.queue_of[q] == Q_UNSET) {
                    classify_line(scene, lines, events, picture, queues, q);
                }
            });
        }

        // The first place of each queue in the sorted order and its lines: the lines of no queue come first.
        __global__ void range_kernel(const __grid_constant__ Queues queues, int n) {
            int at = n;
            for (int k = 1; k < Q_COUNT; ++k) {
                at -= queues.counts[k];
            }
            for (int k = 1; k < Q_COUNT; ++k) {
                queues.range[2 * k] = at;
                queues.range[2 * k + 1] = queues.counts[k];
                at += queues.counts[k];
            }
        }

        __global__ void iota_kernel(int* values, int count, int base) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q < count) {
                values[q] = base + q;
            }
        }

    }  // namespace

    std::size_t sort_storage_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, bytes, static_cast<unsigned*>(nullptr), static_cast<unsigned*>(nullptr),
                                        static_cast<int*>(nullptr), static_cast<int*>(nullptr), count, 0, 23);  // (the keys are below 2^23: the queue is the key's bits 20 to 22)
        return bytes;
    }

    namespace {
        // The lines left to a warp: as many blocks as the card holds at most (a warp takes line after line), at most as many warps as there are lines.
        void launch_long(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, int bound, cudaStream_t stream) {
            int sms = 1, device = 0, per_sm = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, classify_long_kernel, 128, 0);
            classify_long_kernel<<<std::min(step_blocks(32LL * bound, 128), std::max(1, sms * per_sm)), 128, 0, stream>>>(scene, lines, events, picture, queues);
        }
    }  // namespace

    void launch_classify(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const PathPool& pool, const DirectionalRead& read, int bound,
                         cudaStream_t stream) {
#ifdef BCU_WALK_COUNTERS
        // The lookups of each event are kept (4 numbers a thread) and, once the kernel is done, the largest of the step and the time of the launch are written
        // to the record of the steps (classify_wave_record).
        const int n = lines.count;
        static unsigned* record = nullptr;
        static int record_threads = 0;
        if (record_threads < n) {
            cudaFree(record);
            cudaMalloc(reinterpret_cast<void**>(&record), static_cast<std::size_t>(n) * 4 * sizeof(unsigned));
            record_threads = n;
        }
        cudaMemsetAsync(record, 0, static_cast<std::size_t>(n) * 4 * sizeof(unsigned), stream);
        cudaMemcpyToSymbolAsync(g_cls_record, &record, sizeof(record), 0, cudaMemcpyHostToDevice, stream);
        cudaEvent_t begin, end;
        cudaEventCreate(&begin);
        cudaEventCreate(&end);
        cudaEventRecord(begin, stream);
#endif
        cudaMemsetAsync(queues.counts + LATER, 0, sizeof(int), stream);
        classify_kernel<<<step_blocks(bound, 128), 128, 0, stream>>>(scene, lines, events, picture, queues, pool, read);
        launch_long(scene, lines, events, picture, queues, bound, stream);
#ifdef BCU_WALK_COUNTERS
        cudaEventRecord(end, stream);
        cudaEventSynchronize(end);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, begin, end);
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        int wave[W_COUNT] = {};
        cudaMemcpy(wave, lines.wave, sizeof wave, cudaMemcpyDeviceToHost);
        std::vector<unsigned> rows(static_cast<std::size_t>(wave[W_STEP]) * 4);
        cudaMemcpy(rows.data(), record, rows.size() * sizeof(unsigned), cudaMemcpyDeviceToHost);
        ClassifyWave w{wave[W_STEP], ms, {}};
        for (std::size_t i = 0; i < rows.size(); i += 4) {
            for (int k = 0; k < 4; ++k) {
                w.largest[k] = std::max(w.largest[k], rows[i + k]);
                g_classify_lines[k].push_back(rows[i + k]);
            }
        }
        g_classify_waves.push_back(w);
        const unsigned* none = nullptr;
        cudaMemcpyToSymbolAsync(g_cls_record, &none, sizeof(none), 0, cudaMemcpyHostToDevice, stream);
#endif
    }

    void launch_classify_late(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, int n, cudaStream_t stream) {
        cudaMemsetAsync(queues.counts + LATER, 0, sizeof(int), stream);
        classify_late_kernel<<<step_blocks(n, 128), 128, 0, stream>>>(scene, lines, events, picture, queues);
        launch_long(scene, lines, events, picture, queues, n, stream);
    }

    void run_sort(const Lines& lines, const Queues& queues, int from, int n, cudaStream_t stream) {
        (void)lines;
        iota_kernel<<<(n + 255) / 256, 256, 0, stream>>>(queues.scratch_index, n, from);
        std::size_t bytes = queues.sort_bytes;
        cub::DeviceRadixSort::SortPairs(queues.sort_storage, bytes, queues.key + from, queues.scratch_key, queues.scratch_index, queues.order, n, 0,
                                        23, stream);  // (the lines of the queue none, key < 2^20, come first and are never launched)
        range_kernel<<<1, 1, 0, stream>>>(queues, n);
    }

    void print_classify_counters(std::FILE* out) {
#ifdef BCU_WALK_COUNTERS
        unsigned long long w[WC_COUNT] = {}, fine[WF_COUNT * WF_BUCKETS] = {}, fine_sum[WF_COUNT * WF_BUCKETS] = {};
        cudaMemcpyFromSymbol(w, g_walk_counters, sizeof(w));
        cudaMemcpyFromSymbol(fine, g_walk_fine, sizeof(fine));
        cudaMemcpyFromSymbol(fine_sum, g_walk_fine_sum, sizeof(fine_sum));
        std::fprintf(out, "classify counters: events %llu, on a face %llu, locator pieces %llu, entry polygons %llu, whole lists after a finer cell %llu, key bisection steps %llu, entry fragments %llu, piece fragments %llu, "
                          "off-face fragments %llu, plane signs %llu\n",
                     w[WC_CLS_LINES], w[WC_CLS_FACE], w[WC_CLS_LOC_PIECES], w[WC_CLS_LOC_POLYS], w[WC_CLS_LOC_WHOLE], w[WC_CLS_KEY_STEPS], w[WC_CLS_ENTRY_FRAGS], w[WC_CLS_PIECE_FRAGS],
                     w[WC_CLS_OFF_FRAGS], w[WC_CLS_OFF_PLANES]);
        // The cycles of a classified line (every thread of a wave, events or not): the buckets are four a doubling from 1, a value is placed at the bucket's lower edge.
        unsigned long long total = 0, sum = 0;
        for (int c = 0; c < WF_BUCKETS; ++c) {
            total += fine[WF_CLS_CYCLES * WF_BUCKETS + c];
            sum += fine_sum[WF_CLS_CYCLES * WF_BUCKETS + c];
        }
        const auto edge = [](int bucket) { return bucket == 0 ? 0.0f : exp2f(static_cast<float>(bucket - 1) / 4.0f); };
        std::fprintf(out, "classify cycles a line: lines %llu, mean %s", total, Profile::fixed(total > 0 ? static_cast<float>(sum) / static_cast<float>(total) : 0.0f, 1).c_str());
        const unsigned long long percent[3] = {50, 90, 99};
        for (unsigned long long p : percent) {
            unsigned long long run = 0;
            int at = 0;
            for (int c = 0; c < WF_BUCKETS; ++c) {
                run += fine[WF_CLS_CYCLES * WF_BUCKETS + c];
                if (run * 100 >= p * total) {
                    at = c;
                    break;
                }
            }
            std::fprintf(out, ", %llu%% >= %s", p, Profile::fixed(edge(at), 0).c_str());
        }
        std::fprintf(out, "\n");
        static const char* const what[4] = {"locator pieces", "entry polygons", "key bisection steps", "fragments tried"};
        for (int k = 0; k < 4; ++k) {
            std::vector<unsigned>& v = g_classify_lines[k];
            std::sort(v.begin(), v.end());
            unsigned long long all = 0;
            for (unsigned x : v) {
                all += x;
            }
            const std::size_t n = v.size();
            if (n > 0) {
                std::fprintf(out, "classify lookups a line (all lines of the waves): %s: mean %s median %u 99%% %u largest %u\n", what[k],
                             Profile::fixed(static_cast<float>(all) / static_cast<float>(n), 2).c_str(), v[n / 2], v[std::min(n - 1, n * 99 / 100)], v.back());
            }
            v.clear();
        }
        for (const ClassifyWave& w : g_classify_waves) {
            std::fprintf(out, "classify wave: lines %d, ms %s, largest of a line: pieces %u polygons %u key_steps %u fragments %u\n", w.lines, Profile::fixed(w.ms, 3).c_str(),
                         w.largest[0], w.largest[1], w.largest[2], w.largest[3]);
        }
        g_classify_waves.clear();
        const unsigned long long zero[WF_COUNT * WF_BUCKETS] = {};
        const unsigned long long zero_w[WC_COUNT] = {};
        cudaMemcpyToSymbol(g_walk_counters, zero_w, sizeof(zero_w));
        cudaMemcpyToSymbol(g_walk_fine, zero, sizeof(zero));
        cudaMemcpyToSymbol(g_walk_fine_sum, zero, sizeof(zero));
#else
        (void)out;
#endif
    }

}  // namespace bcu
