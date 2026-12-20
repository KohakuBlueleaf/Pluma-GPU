// The host's side of the triangles' cut on the device (device_cut.hpp): the scene as flat arrays, the pieces counted,
// placed by the counts' running sums, written and brought down.
#include <cstring>
#include <memory>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/frontend/triangles/optix/own/device_cut.hpp"
#include "cut_arrays.hpp"
#include "kept_pieces.hpp"

namespace bolt {

    namespace {

        using namespace device_own;
        using device_walk::check;
        using device_walk::Clock;
        using device_walk::ms_since;
        using device_walk::PoolBlock;

        V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }

        template <class T> T* upload(PoolBlock& block, const std::vector<T>& from) {
            block.allocate(from.size() * sizeof(T));
            check(
                cudaMemcpyAsync(block.data, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                "the cut's inputs up");
            return reinterpret_cast<T*>(block.data);
        }
        template <class T> T* room(PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        void download(void* to, const void* from, std::size_t bytes, cudaStream_t s) {
            check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, s), "the cut's pieces down");
        }

    }  // namespace

    bool device_cut(const CutScene& scene, TriangleCut& cut, DeviceTriangles& shared, DeviceCutTimes* times,
                    bool keep) {
        static_assert(sizeof(Real) == sizeof(0.0F), "the device's cut is made in single precision");
        static_assert(sizeof(FlatPiece) == sizeof(CutPiece), "the device writes the pieces as the host reads them");
        DeviceCutTimes tm;
        const std::vector<Triangle>& triangles = scene.scene.triangles;
        const std::size_t n = triangles.size();
        for (const CutRegion& r : scene.regions) {
            if (r.faces > FACES_ROOM) {
                return false;
            }
        }
        if (n == 0) {
            return false;
        }
        auto t0 = Clock::now();
        const DeviceTriangles::View up = shared.of(scene.scene);
        std::vector<FlatFace> faces;
        for (const CutFace& f : scene.faces) {
            faces.push_back(
                {flat(f.normal), flat(f.point), flat(f.base), flat(f.along), flat(f.outward), f.sign, f.turn, f.half});
        }
        std::vector<FlatRegion> regions;
        for (const CutRegion& r : scene.regions) {
            regions.push_back({r.face, r.faces, r.thin ? 1 : 0});
        }
        tm.pack = ms_since(t0);

        t0 = Clock::now();
        device_walk::kept_pool();
        // The stream and the pieces outlive this call where the pieces are kept on the device.
        const auto held = std::make_shared<CutHeld>();
        const cudaStream_t s = held->stream;
        PoolBlock face_block(s), region_block(s), count_block(s), first_block(s), owned_block(s), dropped_block(s),
            refused_block(s), gap_block(s), sum_block(s);
        PoolBlock& piece_block = *held->pieces;
        const CutArrays arrays{static_cast<const V3*>(up.corners),
                               static_cast<const int*>(up.two_sided),
                               upload(region_block, regions),
                               upload(face_block, faces),
                               static_cast<int>(n),
                               static_cast<int>(regions.size()),
                               scene.tolerance,
                               scene.sliver,
                               scene.unowned};
        held->wait();
        tm.upload = ms_since(t0);

        t0 = Clock::now();
        int* counts = room<int>(count_block, n + 1);
        int* first = room<int>(first_block, n + 1);
        Real* owned = room<Real>(owned_block, n);
        Real* dropped = room<Real>(dropped_block, n);
        int* refused = room<int>(refused_block, 1);
        Real* gaps = room<Real>(gap_block, n);
        Real* sums = room<Real>(sum_block, 2);
        check(cudaMemsetAsync(counts + n, 0, sizeof(int), s), "the last count emptied");
        check(cudaMemsetAsync(refused, 0, sizeof(int), s), "the refusal emptied");
        count_pieces(arrays, counts, owned, dropped, gaps, refused, s);
        sum_areas(gaps, static_cast<int>(n), sums, s);
        sum_areas(dropped, static_cast<int>(n), sums + 1, s);
        device_table::running_sums(counts, first, static_cast<int>(n) + 1, s);
        int told = 0, total = 0;
        download(&told, refused, sizeof told, s);
        download(&total, first + n, sizeof total, s);
        held->wait();
        if ((told & 1) != 0) {
            return false;
        }
        FlatPiece* pieces = room<FlatPiece>(piece_block, static_cast<std::size_t>(total));
        write_pieces(arrays, first, pieces, s);
        held->wait();
        tm.kernels = ms_since(t0);

        t0 = Clock::now();
        keep = keep && total > 0;
        cut.pieces.resize(keep ? 0 : static_cast<std::size_t>(total));
        if (!cut.pieces.empty()) {
            download(cut.pieces.data(), pieces, cut.pieces.size() * sizeof(CutPiece), s);
        }
        // The areas of each triangle only where the host must name one.
        cut.accounted = told == 0;
        if (cut.accounted) {
            download(&cut.unowned_sum, sums, sizeof(Real), s);
            download(&cut.dropped_sum, sums + 1, sizeof(Real), s);
        } else {
            cut.owned_area.resize(n);
            cut.dropped_area.resize(n);
            download(cut.owned_area.data(), owned, n * sizeof(Real), s);
            download(cut.dropped_area.data(), dropped, n * sizeof(Real), s);
        }
        held->wait();
        tm.download = ms_since(t0);
        for (const PoolBlock* b : {&face_block, &region_block, &count_block, &first_block, &owned_block, &dropped_block,
                                   &refused_block, &piece_block}) {
            tm.device_bytes += static_cast<long long>(b->size);
        }
        if (keep) {
            cut.keep = keep_cells(scene.scene, held, total, shared, *shared.marks());
        }
        if (times) {
            *times = tm;
        }
        return true;
    }

}  // namespace bolt
