#include "bolt/core/gpu_fast.hpp"
#include "ray_tail.hpp"
#include <set>
#include "read2_buffer.cuh"
#include "src/kept/relation/continuation.cuh"

namespace bolt::read2 {
    namespace {
        struct Product {
            const Colour* value;
            int size;
        };
        struct Cell {
            answer_kernel::View answer;
            int first, end, arrival;
            bool emitter;
        };

        // Ray-only chains consume at most one terminal observation when there
        // are no sharp branches. A failed chain has no externally visible writes.
        __device__ TailResult follow(kept_gpu::Geometry g, const Cell* cells, const Product* products, Tail q,
                                     resident::AnswerSlot& a) {
            TailResult r;
            if (q.cell < 0)
                return r;
            resident::Packet p{};
            p.w = q.weight;
            p.leave = true;
            p.face = -1;
            p.handle = q.word;
            for (; r.steps < q.remaining; ) {
                auto& cell = cells[q.cell];
                // Reader::counted suppresses emission on connected lines
                // when this cell provides source.toward. Until a branch,
                // all supported PASS events preserve that connection.
                if (cell.emitter && (!q.connected || q.read_row)) {
                    r.cell = q.cell;
                    r.status = TailResult::Piece;
                    return r;
                }
                if (!cell.answer.covered) {
                    r.status = TailResult::Cell;
                    return r;
                }
                const auto& c = g.cells[q.cell];
                // Camera walks have no LIGHT cell salt. Each crossing takes
                // the key of the answer that created it.
                q.key = mix64(q.key ^ 0x51ed2701f3a5c2b7ULL);
                a.query(cell.answer, p, kept_gpu::local(c, q.direction), kept_gpu::local(c, q.point - c.origin),
                        q.key, {}, std::uint8_t(Line::Carries::RADIANCE));
                ++r.steps;
                if (a.status) {
                    r.cell = q.cell;
                    r.status = a.kind == int(AnswerHost::LAW) ? TailResult::Law : TailResult::Piece;
                    return r;
                }
                if (a.kind == int(Answer::Kind::PASS)) {
                    q.point = c.origin + resident::world(c, a.point);
                    kept_gpu::Query next{q.point, q.direction, a.st, q.key, q.cell, a.face, -1, c.face + a.face};
                    kept_gpu::Hit h;
                    const bool crossed = kept_gpu::next(g, next, h);
                    if (!crossed || h.cell < 0) {
                        if (crossed && q.black_escape) {
                            r.empty += h.empty;
                            r.status = TailResult::Done;
                            return r;
                        }
                        r.status = TailResult::Escape;
                        return r;
                    }
                    r.empty += h.empty;
                    q.cell = h.cell;
                    q.point = h.point;
                    p.leave = false;
                    p.face = h.face;
                    p.st = h.st;
                    continue;
                }
                if (a.kind == int(Answer::Kind::ENDED)) {
                    // The plain answer kernel only emits ENDED for absorption.
                    r.status = TailResult::Done;
                    return r;
                }
                if (a.kind != int(Answer::Kind::EVENT) || a.lines) {
                    r.status = TailResult::Branch;
                    return r;
                }
                // A pushed field line may terminate only at a complete
                // PRODUCT row. Match Reader::read_row in stored item order.
                if (q.read_row && !a.items) {
                    r.status = TailResult::Product;
                    return r;
                }
                if (q.observe || q.read_row) {
                    Colour lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY}, weights{};
                    r.items = a.items;
                    for (int j = 0; j < a.items; ++j) {
                        if (a.sets[j] != int(SetKind::PRODUCT) || unsigned(a.group[j]) >= unsigned(cell.end - cell.first)) {
                            r.status = TailResult::Product;
                            return r;
                        }
                        const auto prod = products[cell.first + a.group[j]];
                        if (unsigned(a.index[j]) >= unsigned(prod.size)) {
                            r.status = TailResult::Product;
                            return r;
                        }
                        const Colour weight{a.x[j], a.y[j], a.z[j]};
                        const auto value = prod.value[a.index[j]];
                        r.value = r.value + weight * value;
                        if (q.read_row) {
                            if (a.group[j] == cell.arrival)
                                r.arrival = r.arrival + weight;
                            weights = weights + Colour{fabsf(weight.x), fabsf(weight.y), fabsf(weight.z)};
                            lo = {fminf(lo.x, value.x), fminf(lo.y, value.y), fminf(lo.z, value.z)};
                            hi = {fmaxf(hi.x, value.x), fmaxf(hi.y, value.y), fmaxf(hi.z, value.z)};
                        }
                    }
                    if (q.read_row)
                        r.span = weights * (0.5f * (hi - lo));
                }
                r.cell = q.cell;
                r.status = TailResult::Done;
                return r;
            }
            r.status = TailResult::Limit;
            return r;
        }
#include "tail_probe.cuh"
#include "quiet_tail.cuh"
        template<bool profile> __global__ void run(kept_gpu::Geometry g, const Cell* cells, const Product* products, const Tail* input,
                            int n, TailResult* output, resident::AnswerSlot* slots, WarpLife* probes, unsigned* cursor,
                            const int* order, const unsigned* count) {
            if (count) n = int(*count);
            const int lane = blockIdx.x * blockDim.x + threadIdx.x;
            WarpLife w;
            if constexpr (profile) w.begin();
            // A warp claims 32 consecutive queries. Results remain in the
            // original slots, preserving the host stack order and draw keys.
            if (cursor) {
                const unsigned local = lane % 32;
                for (;;) {
                    unsigned base = local ? 0 : atomicAdd(cursor, 32u);
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (base >= unsigned(n))
                        break;
                    const unsigned j = base + local;
                    if (j < unsigned(n)) {
                        const unsigned i = order ? unsigned(order[j]) : j;
                        output[i] = follow(g, cells, products, input[i], slots[lane]);
                    }
                }
            } else {
                for (int j = lane; j < n; j += gridDim.x * blockDim.x) {
                    const int i = order ? order[j] : j;
                    output[i] = follow(g, cells, products, input[i], slots[lane]);
                }
            }
            if constexpr (profile) {
                __syncwarp();
                if (!(lane % 32)) {
                    w.finish();
                    probes[lane / 32] = w;
                }
            }
        }
    }
    void ray_tails(kept_gpu::Geometry g, const std::vector<TailCell>& tables, const Tail* in, int n, TailResult* out) {
        if (!n)
            return;
        Buffer<Cell> cells;
        Buffer<Product> products;
        Buffer<Colour> rgb;
        Buffer<Tail> queries;
        Buffer<TailResult> results;
        Buffer<resident::AnswerSlot> scratch;
        std::vector<Cell> host;
        std::vector<Product> list;
        size_t size = 0;
        for (auto& t : tables)
            if (t.answer)
                for (auto v : t.products)
                    if (v)
                        size += v->size();
        rgb.reserve(size);
        size_t offset = 0;
        for (auto& t : tables) {
            Cell c{};
            if (t.answer) {
                c.emitter = bool(t.connected_answer);
                c.answer = answer_device_view(c.emitter ? *t.connected_answer : *t.answer);
                c.first = int(list.size());
                c.arrival = t.arrival;
                for (auto v : t.products) {
                    Product p{};
                    if (v && !v->empty()) {
                        transfer_bytes(true, v->size() * sizeof(Colour));
                        check(cudaMemcpy(rgb.p + offset, v->data(), v->size() * sizeof(Colour), cudaMemcpyHostToDevice));
                        p = {rgb.p + offset, int(v->size())};
                        offset += v->size();
                    }
                    list.push_back(p);
                }
                c.end = int(list.size());
            }
            host.push_back(c);
        }
        cells.upload(host.data(), host.size());
        if (!list.empty())
            products.upload(list.data(), list.size());
        queries.upload(in, n);
        results.reserve(n);
        int device, sm;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        int blocks = std::min(sm * 4, (n + 127) / 128);
        Buffer<unsigned> cursor;
        const char* balance = std::getenv("BOLT_READ2_BALANCE");
        if (balance && !std::strcmp(balance, "1")) {
            int resident;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, hardware() ? run<true> : run<false>, 128, 0));
            // A second grid of scratch cannot help an already resident queue.
            blocks = std::min(blocks, sm * resident);
            cursor.reserve(1);
            check(cudaMemset(cursor.p, 0, sizeof(unsigned)));
        }
        Buffer<int> order;
        Buffer<unsigned> count;
        const char* split = gpu_setting("BOLT_READ2_QUIET");
        if (split && !std::strcmp(split, "1")) {
            order.reserve(n);
            count.reserve(1);
            check(cudaMemset(count.p, 0, sizeof(unsigned)));
            measure("quiet_wave", quiet_wave, (n+127)/128, 128, nullptr, [&] {
                quiet_wave<<<(n+127)/128,128>>>(g, cells.p, queries.p, n, results.p, order.p, count.p);
            });
            check(cudaGetLastError());
        }
        scratch.reserve(128 * blocks);
        Buffer<WarpLife> probes;
        if (hardware()) {
            probes.reserve(4 * blocks);
            measure("run", run<true>, blocks, 128, nullptr, [&] {
                run<true><<<blocks, 128>>>(g, cells.p, products.p, queries.p, n, results.p, scratch.p, probes.p, cursor.p, order.p, count.p);
            });
        } else {
            run<false><<<blocks, 128>>>(g, cells.p, products.p, queries.p, n, results.p, scratch.p, nullptr, cursor.p, order.p, count.p);
        }
        check(cudaGetLastError());
        results.download(out, n);
        if (count.p) {
            unsigned remaining;
            count.download(&remaining, 1);
            std::printf("READ2_QUIET n=%d remaining=%u\n", n, remaining);
        }
        if (hardware()) {
            std::vector<WarpLife> stats(4 * blocks);
            probes.download(stats.data(), stats.size());
            report_warps(stats, out, n, sm);
        }
    }
}
