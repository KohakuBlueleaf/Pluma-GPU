#include "ray_tail.hpp"
#include "read2_buffer.cuh"
#include "src/kept/relation/continuation.cuh"

namespace bolt::read2 {
    namespace {
        // DirectionalProjection consumes the unquantized wide response.
        // A list of products alone is insufficient for this receiver.
        struct Wide {
            static constexpr bool accounts = false;
            Primary& result;
            Vec3 m;
            int side, count = 0;
            bool valid = true;
            __device__ void line(const law::Draw& draw, bool) {
                if (count == 32 || (dot(draw.direction, m) >= 0 ? 1 : -1) != side)
                    valid = false;
                else
                    result.law[count++] = {draw.direction, draw.weight};
            }
        };
        __device__ void sample(Primary& r, const answer_kernel::View& t, const resident::AnswerSlot& a,
                               const law::Event& e, std::uint64_t stream, std::uint64_t key, bool shell) {
            // surface_line applies the same geometric-side rejection as
            // the host after sampling the perturbed shading frame.
            r.reason = a.handle ? 1 : e.material.kind != law::MaterialData::LAMBERT ? 2 :
                       e.material.coated ? 3 : 0;
            if (r.reason)
                return;
            using namespace answer_kernel::plain_law;
            const auto& pc = t.pieces[a.piece];
            const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                               ? Vec2{fixed(a.word[1] >> 32, 3), fixed(a.word[1] & 0xffffffffu, 3)}
                               : Vec2{unpack(a.word[1]), unpack(a.word[2])};
            const auto point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
            const Vec2 shift{keyed_uniform(stream, 0, key, 3000), keyed_uniform(stream, 0, key, 3001)};
            bool retry = false;
            for (int j = 0; j < 4; ++j) {
                constexpr int quarter[4] = {1, 3, 2, 0};
                const int k = shell ? quarter[j] : (3 * j) % 4;
                const Real x = (j + 0.5f) / 4 + shift.x, y = (k + 0.5f) / 4 + shift.y;
                r.u[j] = {x - floorf(x), y - floorf(y)};
                Colour raw;
                const auto d = law::surface_line(t.laws, e, {}, 0, 0, resident::number(e, 0, 0, r.u[j], retry), &raw);
                r.child[j] = {point, d.direction, d.weight, d.density};
            }
            r.draws = !retry;
            r.reason = retry ? 5 : 6;
        }
        __device__ void first(const answer_kernel::View* tables, const kept_gpu::Query& q, int i,
                              std::uint64_t stream, bool shell, resident::AnswerSlot& a, Primary& r) {
            r.size = 0;
            if (q.cell < 0)
                return;
            const auto& t = tables[q.cell];
            if (!t.covered || !t.formula)
                return;
            const auto sequence = mix64(std::uint64_t(i) ^ mix64(stream));
            const auto key = mix64(mix64(sequence ^ mix64(1)) ^ 0x51ed2701f3a5c2b7ULL);
            resident::Packet p{};
            p.w = {1, 1, 1};
            p.face = q.face;
            p.st = q.st;
            a.query(t, p, q.direction, {}, key, {}, std::uint8_t(Line::Carries::RADIANCE));
            if (a.status || a.kind != int(Answer::Kind::EVENT) || a.lines || a.narrow || a.flight.chart < 0)
                return;
            const auto& pc = t.pieces[a.piece];
            law::Event e{};
            const bool decoded = answer_kernel::law_event(t, a.piece, a.word, e);
            if (a.flight.directional && decoded) {
                Wide terms{r, pc.frame.m, a.side};
                const auto split = law::respond_by_scale(t.laws, e, a.handle, t.K, pc.frame.m, false, terms);
                if (!terms.valid || split.narrow || split.branches || !terms.count)
                    return;
                r.size = terms.count;
            } else if (a.flight.diffuse && a.items && a.items <= 3) {
                for (int j = 0; j < a.items; ++j) {
                    if (a.sets[j] != int(SetKind::PRODUCT))
                        return;
                    r.product[j] = a.group[j];
                    r.index[j] = a.index[j];
                    r.weight[j] = {a.x[j], a.y[j], a.z[j]};
                }
                r.size = a.items;
            } else
                return;
            r.hit = {};
            r.hit.distance = a.distance;
            r.hit.point = a.point;
            r.hit.handle.word = {a.word[0], a.word[1], a.word[2], a.word[3]};
            r.hit.handle.lines = a.handle;
            r.hit.visibility = {a.point, a.normal, a.normal, a.side, std::uint64_t(a.piece)};
            r.hit.flight_chart = a.flight.chart;
            r.hit.diffuse_row = a.flight.diffuse;
            r.hit.directional_row = a.flight.directional;
            r.draws = false;
            r.reason = 0;
            if (decoded)
                sample(r, t, a, e, sequence, key, shell);
        }
        __global__ void roots(const answer_kernel::View* tables, const kept_gpu::Query* queries, int n,
                              std::uint64_t stream, bool shell, resident::AnswerSlot* slots, Primary* result) {
            const int lane = blockIdx.x * blockDim.x + threadIdx.x;
            for (int i = lane; i < n; i += gridDim.x * blockDim.x)
                first(tables, queries[i], i, stream, shell, slots[lane], result[i]);
        }
    }
    void primary_wave(const std::vector<TailCell>& cells, const kept_gpu::Query* q, int n, uint64_t stream,
                      bool shell, Primary* out) {
        std::vector<answer_kernel::View> tables(cells.size());
        for (size_t c = 0; c < cells.size(); ++c)
            if (cells[c].answer)
                tables[c] = answer_device_view(*cells[c].answer);
        Buffer<answer_kernel::View> views;
        Buffer<kept_gpu::Query> queries;
        Buffer<resident::AnswerSlot> scratch;
        Buffer<Primary> result;
        views.upload(tables.data(), tables.size());
        queries.upload(q, n);
        result.reserve(n);
        int device, sm;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        const int blocks = std::min(sm * 4, (n + 127) / 128);
        scratch.reserve(blocks * 128);
        roots<<<blocks, 128>>>(views.p, queries.p, n, stream, shell, scratch.p, result.p);
        check(cudaGetLastError());
        result.download(out, n);
    }
}
