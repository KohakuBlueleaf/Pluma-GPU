// The host's side of the cells' pieces kept on the device (kept_pieces.hpp).
#include "kept_pieces.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "../walk/resident_inputs.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt::device_own {

    namespace {

        using device_walk::check;
        using device_walk::Clock;
        using device_walk::ms_since;
        using device_walk::PoolBlock;

        V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }
        Vec3 vec(V3 v) {
            return {v.x, v.y, v.z};
        }
        Vec2 vec(V2 v) {
            return {v.x, v.y};
        }
        template <class T> T* room(PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        template <class T> T* upload(PoolBlock& block, const std::vector<T>& from) {
            T* to = room<T>(block, from.size());
            check(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                  "the pieces' marks up");
            return to;
        }
        template <class T> void download(std::vector<T>& to, const T* from, cudaStream_t s) {
            check(cudaMemcpyAsync(to.data(), from, to.size() * sizeof(T), cudaMemcpyDeviceToHost, s),
                  "the cells' numbers down");
        }

    }  // namespace

    CutHeld::CutHeld() {
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        pieces = std::make_unique<PoolBlock>(stream);
    }
    CutHeld::~CutHeld() {
        pieces.reset();
        cudaStreamDestroy(stream);
    }
    void CutHeld::wait() const {
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    DeviceKept::DeviceKept(const Scene& scene, std::shared_ptr<CutHeld> held)
        : scene_(scene), held_(std::move(held)), piece_(held_->stream), vertex_(held_->stream),
          triangle_(held_->stream), area_(held_->stream) {
    }

    std::vector<Piece> DeviceKept::all(int cell) const {
        const std::size_t c = static_cast<std::size_t>(cell), from = static_cast<std::size_t>(first[c]);
        const std::size_t count = static_cast<std::size_t>(first[c + 1]) - from;
        std::vector<device_walk::Piece> flat_pieces(count);
        std::vector<int> triangle(count);
        std::vector<Real> area(count);
        std::vector<Piece> out(count);
        if (count == 0) {
            return out;
        }
        check(
            cudaMemcpy(flat_pieces.data(), pieces() + from, count * sizeof(device_walk::Piece), cudaMemcpyDeviceToHost),
            "a cell's pieces down");
        check(cudaMemcpy(triangle.data(), reinterpret_cast<const int*>(triangle_.data) + from, count * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "a cell's pieces down");
        check(cudaMemcpy(area.data(), reinterpret_cast<const Real*>(area_.data) + from, count * sizeof(Real),
                         cudaMemcpyDeviceToHost),
              "a cell's pieces down");
        for (std::size_t i = 0; i < count; ++i) {
            const device_walk::Piece& f = flat_pieces[i];
            Piece& pc = out[i];
            pc.triangle = triangle[i];
            pc.p = {vec(f.p0), vec(f.p1), vec(f.p2)};
            pc.frame = {vec(f.t1), vec(f.t2), vec(f.m)};
            pc.material = f.material;
            pc.two_sided = (f.flags & device_walk::TWO_SIDED) != 0;
            pc.mesh = scene_.triangles[static_cast<std::size_t>(triangle[i])].mesh;
            pc.plane = f.plane;
            pc.face = f.face;
            pc.st = {vec(f.s0), vec(f.s1), vec(f.s2)};
            pc.back_across = (f.flags & device_walk::BACK_ACROSS) != 0;
            pc.area = area[i];
        }
        return out;
    }

    void DeviceKept::mark_back_across(const std::vector<std::pair<int, int>>& cell_and_place) {
        if (cell_and_place.empty()) {
            return;
        }
        std::vector<int> list;
        for (const auto& [cell, place] : cell_and_place) {
            list.push_back(first[static_cast<std::size_t>(cell)] + place);
        }
        PoolBlock list_block(held_->stream);
        mark_across(upload(list_block, list), static_cast<int>(list.size()),
                    reinterpret_cast<device_walk::Piece*>(piece_.data), held_->stream);
        held_->wait();
    }

    std::function<std::shared_ptr<KeptPieces>(const std::vector<int>&)>
    keep_cells(const Scene& scene, const std::shared_ptr<CutHeld>& held, int total, DeviceTriangles& triangles,
               SceneMarks& marks) {
        const auto t0 = Clock::now();
        const DeviceTriangles::View up = triangles.of(scene);
        const cudaStream_t s = held->stream;
        const std::size_t count = static_cast<std::size_t>(total), region_count = scene.regions.size(),
                          material_count = scene.materials.size();
        const auto kept = std::make_shared<DeviceKept>(scene, held);
        kept->parents = std::move(marks.parents);
        PoolBlock key_block(s), sorted_block(s), id_block(s), order_block(s), start_block(s);
        int* order = room<int>(order_block, count);
        int* start = room<int>(start_block, region_count + 1);
        const FlatPiece* cut = reinterpret_cast<const FlatPiece*>(held->pieces->data);
        order_by_region(cut, total, static_cast<int>(region_count), room<unsigned>(key_block, count),
                        room<unsigned>(sorted_block, count), room<int>(id_block, count), order, start, s);

        std::vector<FlatRegion> regions;
        std::vector<FaceAxes> faces;
        std::vector<V3> origins;
        for (const Region& r : scene.regions) {
            origins.push_back(flat(r.centre));
            regions.push_back({static_cast<int>(faces.size()), r.face_count(), 0});
            for (int f = 0; f < r.face_count(); ++f) {
                if (r.is_box()) {
                    const int b = (f / 2 + 1) % 3, c = (f / 2 + 2) % 3;
                    faces.push_back({flat(r.centre), flat(r.axis[b]), flat(r.axis[c]), r.half[b], r.half[c], 1});
                } else {
                    const RegionFace& rf = r.rectangles[static_cast<std::size_t>(f)];
                    faces.push_back({flat(rf.origin), flat(rf.eu), flat(rf.ev), 0, 0, 0});
                }
            }
        }
        PoolBlock origin_block(s), region_block(s), face_block(s), read_block(s), sum_block(s), used_block(s),
            list_block(s), count_block(s), some_block(s);
        const std::size_t uses = region_count * material_count;
        KeptArrays a{cut,
                     order,
                     start,
                     static_cast<const V3*>(up.corners),
                     static_cast<const int*>(up.two_sided),
                     marks.triangles(),
                     marks.materials(),
                     upload(origin_block, origins),
                     upload(region_block, regions),
                     upload(face_block, faces),
                     total,
                     static_cast<int>(material_count),
                     PIECE_HASH_SEED,
                     room<device_walk::Piece>(kept->piece_, count),
                     room<V3>(kept->vertex_, 3 * count),
                     room<int>(kept->triangle_, count),
                     room<Real>(kept->area_, count),
                     room<unsigned char>(read_block, count),
                     room<unsigned long long>(sum_block, region_count),
                     room<int>(used_block, uses)};
        check(cudaMemsetAsync(a.sums, 0, region_count * sizeof(unsigned long long), s), "the sums emptied");
        check(cudaMemsetAsync(a.used, 0, uses * sizeof(int), s), "the uses emptied");
        int* list = room<int>(list_block, count);
        int* listed = room<int>(count_block, 1);
        keep_pieces(a, list, listed, s);
        std::vector<int> some_count(1), used(uses);
        std::vector<unsigned long long> sums(region_count);
        kept->first.resize(region_count + 1);
        download(some_count, listed, s);
        download(kept->first, start, s);
        download(sums, a.sums, s);
        download(used, a.used, s);
        held->wait();
        std::vector<FlatSome> some(static_cast<std::size_t>(some_count[0]));
        FlatSome* some_up = room<FlatSome>(some_block, some.size());
        keep_some(a, list, some_count[0], some_up, s);
        if (!some.empty()) {
            download(some, some_up, s);
        }
        held->wait();

        kept->hash.assign(sums.begin(), sums.end());
        kept->some.resize(region_count);
        kept->materials.resize(region_count);
        for (std::size_t r = 0; r < region_count; ++r) {
            for (std::size_t m = 0; m < material_count; ++m) {
                if (used[r * material_count + m] != 0) {
                    kept->materials[r].push_back(static_cast<int>(m));
                }
            }
        }
        for (const FlatSome& f : some) {
            const Triangle& t = scene.triangles[static_cast<std::size_t>(f.triangle)];
            Piece pc;
            pc.triangle = f.triangle;
            pc.p = {vec(f.p[0]), vec(f.p[1]), vec(f.p[2])};
            pc.frame = {vec(f.t1), vec(f.t2), vec(f.m)};
            pc.material = t.material;
            pc.two_sided = f.two_sided != 0;
            pc.mesh = t.mesh;
            pc.face = f.face;
            pc.st = {vec(f.st[0]), vec(f.st[1]), vec(f.st[2])};
            pc.area = f.area;
            KeptPieces::Some& cell = kept->some[static_cast<std::size_t>(f.region)];
            cell.place.push_back(f.place);
            cell.pieces.push_back(pc);
        }
        held->pieces->release();
        std::printf("pieces kept on the device: %d, %zu of them read by the host, %.1f ms\n", total, some.size(),
                    ms_since(t0));
        return [kept, held, total, &triangles](const std::vector<int>& plane) -> std::shared_ptr<KeptPieces> {
            const cudaStream_t s = held->stream;
            if (plane.empty() && !triangles.planes()) {
                throw std::logic_error("the kept pieces: the triangles' planes are given or on the device");
            }
            PoolBlock plane_block(s), of_block(s), number_block(s);
            const int* planes =
                plane.empty() ? static_cast<const int*>(triangles.planes()) : upload(plane_block, plane);
            write_planes(planes, reinterpret_cast<const int*>(kept->triangle_.data), total,
                         reinterpret_cast<device_walk::Piece*>(kept->piece_.data), s);
            // The host's pieces take theirs by their triangles.
            std::vector<int> of;
            for (const KeptPieces::Some& cell : kept->some) {
                for (const Piece& pc : cell.pieces) {
                    of.push_back(pc.triangle);
                }
            }
            std::vector<int> number(of.size());
            if (!of.empty()) {
                int* numbers = room<int>(number_block, of.size());
                take_planes(planes, upload(of_block, of), static_cast<int>(of.size()), numbers, s);
                download(number, numbers, s);
            }
            held->wait();
            std::size_t k = 0;
            for (KeptPieces::Some& cell : kept->some) {
                for (Piece& pc : cell.pieces) {
                    pc.plane = number[k++];
                }
            }
            return kept;
        };
    }

}  // namespace bolt::device_own
