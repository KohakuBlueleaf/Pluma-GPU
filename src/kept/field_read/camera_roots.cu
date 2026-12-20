#include "camera_roots.hpp"
#include "bolt/core/squares.hpp"
#include "read2_buffer.cuh"
#include "src/kept/relation/walk.cuh"

namespace bolt::read2 {
    namespace {
        struct Camera {
            Vec3 o, f, right, above;
            int width, height, inside;
            Real tx, ty, tolerance;
            uint64_t stream;
        };
        __global__ void project_roots(kept_gpu::Geometry g, Camera a, const PencilHit* hits,
                                      const int* first, const PencilCrossing* crossings,
                                      const RegionEntry* entries, const unsigned char* at_face,
                                      CameraRoot* roots, Meeting* meetings, Seed* seeds) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= a.width * a.height)
                return;
            // Match the FP32 camera target, compiled with
            // -fsingle-precision-constant on the host.
            const Real x = (2.0f * (i % a.width + 0.5f) / a.width - 1.0f) * a.tx;
            const Real y = (2.0f * (i / a.width + 0.5f) / a.height - 1.0f) * a.ty;
            CameraRoot r;
            r.direction = normalize(a.f + x * a.right - y * a.above);
            Seed s;
            s.stream = mix64(uint64_t(i) ^ mix64(a.stream));
            s.key = mix64(s.stream ^ mix64(1));
            const uint64_t key = mix64(s.key ^ 0x51ed2701f3a5c2b7ULL);
            s.shift = {keyed_uniform(s.stream, 0, key, 3000), keyed_uniform(s.stream, 0, key, 3001)};
            seeds[i] = s;
            Meeting m{};
            const auto& h = hits[i];
            r.cell = h.kind == PencilHit::Kind::NONE ? -1 : h.cell;
            if (entries && entries[i].cell >= 0)
                r.cell = entries[i].cell;
            if (r.cell >= 0) {
                const auto& c = g.cells[r.cell];
                const Vec3 d = kept_gpu::local(c, r.direction);
                if (at_face[r.cell]) {
                    if (r.cell != a.inside && entries && entries[i].face >= 0) {
                        r.face = entries[i].face;
                        r.distance = entries[i].distance;
                        r.point = a.o + r.distance * r.direction;
                        r.st = kept_gpu::coords(g.faces[c.face + r.face], kept_gpu::local(c, r.point - c.origin));
                        r.entered = true;
                    }
                } else {
                    Real gap = INFINITY;
                    for (int k = first[i]; k < first[i+1]; ++k) {
                        const auto& p = crossings[k];
                        if (p.cell == r.cell && p.entering && fabsf(p.distance - h.distance) < gap) {
                            gap = fabsf(p.distance - h.distance);
                            r.face = p.face;
                        }
                    }
                    if (r.face >= 0) {
                        const auto& f = g.faces[c.face + r.face];
                        const Real dn = dot(d, f.normal);
                        if (dn < 0) {
                            const Real t = dot(f.origin - kept_gpu::local(c, a.o - c.origin), f.normal) / dn;
                            if (t > 0 && isfinite(t)) {
                                const Vec3 point = a.o + t * r.direction;
                                const Vec2 st = kept_gpu::coords(f, kept_gpu::local(c, point - c.origin));
                                if (kept_gpu::margin(g, f, st) >= 0 &&
                                    t - h.distance <= a.tolerance * fmaxf(t, h.distance)) {
                                    r.distance = t;
                                    r.point = point;
                                    r.st = st;
                                    r.entered = true;
                                    r.hinted = h.cell == r.cell && h.key_known && h.kind == PencilHit::Kind::SURFACE;
                                }
                            }
                        }
                    }
                }
                if (r.entered && c.lends)
                    m.valid = kept_gpu::content(g, c, r.face, r.st, -1, {}, d, m.value);
            }
            roots[i] = r;
            meetings[i] = m;
        }
    }
    void camera_roots(kept_gpu::Geometry g, const CarryCamera& cam, const PencilMap& map,
                      const std::vector<RegionEntry>& entries, const std::vector<unsigned char>& at_face,
                      Real tolerance, uint64_t stream, CameraRoot* out, Meeting* result, Seed* seeds) {
        const int n = cam.width * cam.height;
        const Vec3 f = normalize(cam.forward), right = normalize(cross(f, cam.up));
        const Real tx = std::tan(0.5f * cam.fov_x_degrees * PI / 180.0f);
        const Camera a{cam.position, f, right, cross(right, f), cam.width, cam.height, map.origin_cell[0],
                       tx, tx * Real(cam.height) / Real(cam.width), tolerance, stream};
        Buffer<PencilHit> h;
        Buffer<PencilCrossing> list;
        Buffer<int> first;
        Buffer<RegionEntry> e;
        Buffer<unsigned char> face;
        Buffer<CameraRoot> roots;
        Buffer<Meeting> m;
        Buffer<Seed> s;
        h.upload(map.hits[0].data(), n);
        first.upload(map.crossing_first[0].data(), n+1);
        if (!map.crossing_list[0].empty())
            list.upload(map.crossing_list[0].data(), map.crossing_list[0].size());
        if (!entries.empty()) e.upload(entries.data(), n);
        face.upload(at_face.data(), at_face.size());
        roots.reserve(n);
        m.reserve(n);
        s.reserve(n);
        measure("project_roots", project_roots, (n+127)/128, 128, nullptr, [&] {
            project_roots<<<(n+127)/128, 128>>>(g, a, h.p, first.p, list.p, e.p, face.p, roots.p, m.p, s.p);
        });
        check(cudaGetLastError());
        roots.download(out, n);
        m.download(result, n);
        s.download(seeds, n);
    }
}
