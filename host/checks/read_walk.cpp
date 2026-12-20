// The read takes shared faces before the carrier's empty-space search. Test
// both types of crossing against the original host carrier, without a frame.
#include <cstdio>
#include <memory>

#include "src/kept/relation/walk.cuh"
#include "backend/read/walks.hpp"
#include "bolt/backend/read/gpu_read.hpp"
#include "bolt/frontend/handmade/box.hpp"

using namespace bolt;

int main() {
    // A shared face split in two, a gap, then a rotated cell.
    UnifiedCell a, b, c, d, empty;
    a.geometry = d.geometry = box_geometry({1, 1, 1}, 1, 1);
    b.geometry = c.geometry = box_geometry({1, 0.5, 1}, 1, 1);
    b.placement.origin = {2, -0.5, 0};
    c.placement.origin = {2, 0.5, 0};
    d.placement.origin = {5, 0, 0};
    d.placement.axis = {Vec3{0, 1, 0}, Vec3{-1, 0, 0}, Vec3{0, 0, 1}};
    const Carrier carrier({&a, &b, &c, &d, &empty});
    const auto storage = gpu_read::walk_geometry(carrier);
    std::vector<kept_gpu::Query> queries;
    for (std::uint64_t i = 0; i < 1024; ++i) {
        const Real y = keyed_uniform(11, i, 0, 1);
        const Real z = 2 * keyed_uniform(11, i, 0, 2) - 1;
        const int camera = static_cast<int>(storage.faces.size());
        queries.push_back({{1, 0, z}, {1, 0, 0}, {}, i, 0, 1, -1, storage.cells[0].face + 1});
        queries.push_back({{1, -y, z}, {1, 0, 0}, {}, i, 0, 1, -1, storage.cells[0].face + 1});
        queries.push_back({{3, y, z}, {1, 0, 0}, {}, i, 2, 1, -1, storage.cells[2].face + 1});
        queries.push_back({{3, 0, z}, {-1, 0, 0}, {}, i, -1, -1, -1, camera});
        queries.push_back({{7, y, z}, {1, 0, 0}, {}, i, -1, -1, -1, camera});
        queries.push_back({{3, y, z}, normalize(Vec3{1, y, z}), {}, i, -1, -1, -1, camera});
    }
    std::vector<kept_gpu::Hit> hits(queries.size());
    const bool device = gpu_read::enabled();
    if (device) {
        std::unique_ptr<kept_gpu::Device, decltype(&kept_gpu::release)> gpu(kept_gpu::upload(storage),
                                                                            kept_gpu::release);
        kept_gpu::trace(gpu.get(), queries.data(), hits.data(), static_cast<int>(queries.size()));
    } else {
        for (std::size_t i = 0; i < queries.size(); ++i) {
            hits[i] = kept_gpu::walk(storage.view(), queries[i]);
        }
    }
    int across = 0, entries = 0, sinks = 0, errors = 0, left = 0, right = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto& q = queries[i];
        const auto& h = hits[i];
        CarrierHit expected;
        if (q.cell == 0) {
            const auto other = carrier.across(q.cell, q.face, q.point, q.key);
            expected = {other.cell, other.face, other.st, q.point, 0};
            ++across;
            left += other.cell == 1;
            right += other.cell == 2;
        } else if (carrier.first_region(q.point, q.direction, q.cell, q.key, &expected)) {
            ++entries;
        } else {
            ++sinks;
        }
        errors += !h.channel || h.content || h.empty != (q.cell != 0) || h.cell != expected.cell ||
                  h.face != expected.face || h.distance != expected.distance || h.st.x != expected.st.x ||
                  h.st.y != expected.st.y || h.point.x != expected.point.x || h.point.y != expected.point.y ||
                  h.point.z != expected.point.z;
    }
    std::printf("READ_WALK backend=%s queries=%zu across=%d entries=%d sinks=%d errors=%d\n", device ? "cuda" : "host",
                queries.size(), across, entries, sinks, errors);
    return errors || !left || !right || !entries || !sinks;
}
