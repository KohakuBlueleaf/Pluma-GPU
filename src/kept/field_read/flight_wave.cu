#include "read2_buffer.cuh"
#include "backend/read/wave.hpp"
#include "connect_visibility.cuh"

namespace bolt::read2 {
    namespace {
        __global__ void meetings(read_connect::SceneView scene, const kept_gpu::Query* queries, int n,
                                 Meeting* out, Seed* seeds, uint64_t stream) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            if (seeds) {
                Seed s;
                s.stream = mix64(uint64_t(i) ^ mix64(stream));
                s.key = mix64(s.stream ^ mix64(1));
                const auto step = mix64(s.key ^ 0x51ed2701f3a5c2b7ULL);
                s.shift = {keyed_uniform(s.stream, 0, step, 3000), keyed_uniform(s.stream, 0, step, 3001)};
                seeds[i] = s;
            }
            const auto& q = queries[i];
            Meeting m{};
            if (q.cell >= 0) {
                const auto& c = scene.g.cells[q.cell];
                m.valid = c.lends && kept_gpu::content(scene.g, c, q.face, q.st, q.piece, q.point, q.direction, m.value);
            }
            out[i] = m;
        }
        __global__ void visibility(read_connect::SceneView s, const Pair* pairs, int m, signed char* flags) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= m)
                return;
            const Pair& p = pairs[i];
            if (p.small < 0) {
                // A zero pair contributes only its ordered prefix. An
                // unsupported law needs the CPU replay of this pixel.
                flags[i] = p.small == -2 ? 0 : -1;
                return;
            }
            read_connect::Ray ray{};
            ray.cell = p.cell;
            ray.source = p.target_cell;
            ray.key = p.seed;
            ray.target = p.target[p.choose()];
            const Vec3 delta = ray.target - p.origin;
            ray.length = length(delta);
            if (!(ray.length > 0)) {
                flags[i] = 1;
                return;
            }
            const auto& c = s.g.cells[p.cell];
            ray.origin = kept_gpu::local(c, p.origin - c.origin);
            ray.direction = kept_gpu::local(c, Real(1.0 / ray.length) * delta);
            ray.face = -1;
            if (ray.cell != ray.source) {
                Real best = INFINITY;
                for (int f = c.face; f < c.end; ++f) {
                    const auto& face = s.g.faces[f];
                    const Real d = dot(ray.direction, face.normal);
                    if (d > 0) {
                        const Real t = dot(face.origin - ray.origin, face.normal) / d;
                        if (t < best) {
                            best = t;
                            ray.face = f - c.face;
                        }
                    }
                }
                if (ray.face >= 0)
                    ray.st = kept_gpu::coords(s.g.faces[c.face + ray.face], ray.origin + best * ray.direction);
            }
            flags[i] = read_connect::trace(s, ray);
        }
        __global__ void sum(const Pair* pairs, const Pixel* pixels, int n, const signed char* flags, Term* terms) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            Pixel pixel = pixels[i];
            Term t{};
            for (int k = pixel.first; k < pixel.end; ++k) {
                const Pair& p = pairs[k];
                t.light = t.light + p.before;
                if (flags[k] > 0)
                    t.light = t.light + p.contribution(p.choose());
                t.fallback += flags[k] < 0;
            }
            t.light = t.light + pixel.after;
            terms[i] = t;
        }
        struct DeviceWave final : WaveDevice {
            Buffer<kept_gpu::Bundle> bundles;
            Buffer<int> listed, members, in_face;
            Buffer<kept_gpu::Cell> cells;
            Buffer<kept_gpu::Face> faces;
            Buffer<Vec2> polygons;
            Buffer<TracePiece> pieces;
            Buffer<TraceNode> nodes;
            Buffer<read_connect::CellLimits> limits;
            Buffer<kept_gpu::Query> queries;
            Buffer<Seed> seeds;
            Buffer<Meeting> out;
            Buffer<Pixel> pixels;
            Buffer<Pair> pairs;
            Buffer<signed char> flags;
            Buffer<Term> terms;
            read_connect::SceneView view{};
            explicit DeviceWave(const read_connect::Scene& host) {
                const auto& s = host.storage;
                auto copy = [](auto& buf, const auto& a) {
                    if (!a.empty())
                        buf.upload(a.data(), a.size());
                    return buf.p;
                };
                view = {{copy(bundles, s.bundles), copy(listed, s.listed), copy(cells, s.cells), copy(faces, s.faces),
                         copy(polygons, s.polygons), copy(pieces, s.pieces), copy(nodes, s.nodes), copy(members, s.members),
                         copy(in_face, s.in_face), s.channel_pad}, copy(limits, host.limits), int(s.cells.size())};
            }
            kept_gpu::Geometry geometry() const override { return view.g; }
            void trace(const kept_gpu::Query* q, int n, Meeting* result, Seed* start, uint64_t stream) override {
                if (!n)
                    return;
                queries.upload(q, n);
                out.reserve(n);
                if (start)
                    seeds.reserve(n);
                measure("meetings", meetings, (n + 127) / 128, 128, nullptr, [&] {
                    meetings<<<(n + 127) / 128, 128>>>(view, queries.p, n, out.p, start ? seeds.p : nullptr, stream);
                });
                check(cudaGetLastError());
                out.download(result, n);
                if (start)
                    seeds.download(start, n);
            }
            void direct(const Pair* p, int m, const Pixel* a, int n, Term* result, signed char* pass, const std::function<void(Pair*)>& generate) override {
                if (!m)
                    return;
                pairs.upload(p, m);
                pixels.upload(a, n);
                flags.reserve(m);
                terms.reserve(n);
                if (generate) generate(pairs.p);
                measure("visibility", visibility, (m + 127) / 128, 128, nullptr, [&] {
                    visibility<<<(m + 127) / 128, 128>>>(view, pairs.p, m, flags.p);
                });
                check(cudaGetLastError());
                measure("sum", sum, (n + 127) / 128, 128, nullptr, [&] {
                    sum<<<(n + 127) / 128, 128>>>(pairs.p, pixels.p, n, flags.p, terms.p);
                });
                check(cudaGetLastError());
                terms.download(result, n);
                flags.download(pass, m);
            }
        };
    }
    std::unique_ptr<WaveDevice> make_wave(const read_connect::Scene& scene) {
        return std::make_unique<DeviceWave>(scene);
    }
}  // namespace bolt::read2
