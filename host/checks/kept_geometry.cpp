// FP32 comparison of the kept geometry against the original triangle cell.
// This does not construct a frame. BOLT_GPU_KEPT=1 runs the CUDA batch as well.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "frontend/triangles/surface_event.hpp"
#include "src/kept/relation/walk.cuh"

using namespace bolt;

namespace {
    struct Collect final : TraceReceiver {
        kept_gpu::Storage& s;
        explicit Collect(kept_gpu::Storage& storage) : s(storage) {}
        void piece(const TracePiece& p) override {
            s.pieces.push_back(p);
            s.pieces.back().mirror = 0;
        }
        void node(const TraceNode& n) override { s.nodes.push_back(n); }
        void member(int i) override { s.members.push_back(i); }
    };

    bool equal(Vec3 a, Vec3 b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
    bool equal(Vec2 a, Vec2 b) {
        return a.x == b.x && a.y == b.y;
    }
    bool equal(const LineMeeting& a, const LineMeeting& b) {
        return a.kind == b.kind && a.face == b.face && a.piece == b.piece && a.back == b.back &&
               a.distance == b.distance && equal(a.point, b.point) && equal(a.st, b.st);
    }
}  // namespace

int main() {
    using namespace kept_gpu;
    Storage s;
    s.channel_pad = numerics().channel_pad;
    const Vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    s.cells.push_back({{}, x, y, z, 0, 6, 0, 0, 0, true, true});
    CellGeometry box;
    auto face = [&](Vec3 o, Vec3 u, Vec3 v, int hand) {
        FaceGeometry f;
        f.origin = o;
        f.eu = u;
        f.ev = v;
        f.hand = hand;
        f.polygon = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        const int i = static_cast<int>(s.faces.size());
        s.faces.push_back({o, f.normal(), o, f.normal(), u, v, 0, i, 4 * i, 4 * i + 4, 0, 0});
        s.polygons.insert(s.polygons.end(), f.polygon.begin(), f.polygon.end());
        box.faces.push_back(f);
    };
    face({}, x, y, -1);
    face(z, x, y, 1);
    face({}, y, z, -1);
    face(x, y, z, 1);
    face({}, z, x, -1);
    face(y, z, x, 1);

    // Several BVH leaves. The first two triangles coincide to exercise the
    // nearest-piece tie rule. LEAVE skips the whole plane even with a tie.
    Scene scene;
    scene.materials.resize(1);
    scene.materials[0].mirror = true;
    scene.materials[0].rho = {0.5, 0.75, 0.25};
    std::vector<Piece> pieces;
    for (int i = 0; i < 10; ++i) {
        const int k = std::max(i, 1);
        const Real t = k / 10.f;
        Piece p;
        p.p = {Vec3{0, 0, t}, Vec3{0, 1, t + 0.02f}, Vec3{1, 0, t}};
        p.plane = k;
        p.frame = triangle_frame(p.p);
        p.triangle = i;
        pieces.push_back(p);
        scene.triangles.push_back({p.p});
    }
    detail::RegionContent reference(pieces, {}, box, 0);
    Collect collect(s);
    reference.export_geometry(collect);
    s.bundles = {{-1, 0, 1}, {0, 0, 0}, {-1, 0, 0}};
    s.listed = {0};

    std::vector<Query> input;
    // Exceed the transfer capacity to check the tail of a split CUDA batch.
    for (std::uint64_t i = 0; i < 70001; ++i) {
        auto u = [&](int dimension) { return keyed_uniform(11, i, 0, dimension); };
        Query q;
        q.cell = 0;
        q.face = i % 4 == 0 ? 1 : 0;
        q.st = {u(0), u(1)};
        q.direction = normalize(Vec3{u(2) - 0.5f, u(3) - 0.5f, q.face ? -1.f : 1.f});
        if (i % 4 == 2) {
            q.face = -1;
            q.piece = 0;
            q.point = {0.2f, 0.2f, 0.104f};
        } else if (i % 4 == 3) {
            q.point = {q.st.x, q.st.y, -0.5f};
            q.bundle = 0;
            q.key = i;
        }
        input.push_back(q);
    }
    Query edge;
    edge.direction = z;
    edge.point = {0, 0, -1};
    edge.bundle = 0;
    input.push_back(edge);
    edge.point = {-s.channel_pad / 2, 0, -1};
    input.push_back(edge);
    edge.bundle = 1;
    edge.point = {0.25f, 0.5f, 0};
    input.push_back(edge);
    edge.bundle = 2;
    input.push_back(edge);

    const char* flag = std::getenv("BOLT_GPU_KEPT");
    const bool cuda = flag && std::strcmp(flag, "1") == 0;
    std::vector<Hit> hits(input.size());
    if (cuda) {
        std::unique_ptr<Device, decltype(&release)> device(upload(s), release);
        trace(device.get(), input.data(), hits.data(), static_cast<int>(input.size()));
    } else {
        for (std::size_t i = 0; i < input.size(); ++i)
            hits[i] = walk(s.view(), input[i]);
    }
    int errors = 0, mirrors = 0, passes = 0, absorbed = 0, sinks = 0, near = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& q = input[i];
        const auto& h = hits[i];
        int entry = q.face;
        Vec2 st = q.st;
        if (q.bundle >= 0) {
            const Vec3 p = q.bundle == 1 ? q.point : q.point + (-q.point.z / q.direction.z) * q.direction;
            entry = 0;
            st = box.faces[0].coords(p);
            const auto m = inside_margin(box.faces[0].polygon, st);
            if (q.bundle == 2 || m < -s.channel_pad) {
                ++sinks;
                errors += !h.channel || h.cell != -1 || h.content;
                continue;
            }
            if (m < 0) {
                ++near;
                errors += h.channel || h.content;
                continue;
            }
            errors += !h.channel || h.cell != 0 || h.face != 0 || !equal(p, h.point) || !equal(st, h.st);
        }
        const auto expected =
            entry < 0 ? reference.leave(q.piece, q.point, q.direction) : reference.enter(entry, st, q.direction);
        errors += !h.content || !equal(expected, h.meeting);
        if (expected.kind == LineMeeting::Kind::SURFACE) {
            ++mirrors;
            const auto handle =
                detail::pack_surface(pieces[expected.piece], expected.piece, false, expected.point, q.direction);
            const auto draw = detail::surface_line(detail::met_surface(scene, reference, handle), handle, 0, {});
            errors += h.mirror != 0 || !equal(h.origin, draw.origin) || !equal(h.reflected, draw.direction);
        } else if (expected.kind == LineMeeting::Kind::EXIT)
            ++passes;
        else
            ++absorbed;
    }
    std::printf("KEPT_GEOMETRY backend=%s queries=%zu mirrors=%d passes=%d absorbed=%d sinks=%d near=%d errors=%d\n",
                cuda ? "cuda" : "host", input.size(), mirrors, passes, absorbed, sinks, near, errors);
    return errors || !mirrors || !passes || !absorbed || !sinks || !near;
}
