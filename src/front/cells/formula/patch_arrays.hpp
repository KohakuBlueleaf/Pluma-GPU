// The flat arrays of the patches' device stage (private to frontend/formula/device): what the host packs for the whole
// scene, what the kernels leave. Plain structures: read by patch_host.cpp and patch_kernels.cu alike. A cell is a
// "request" of the maker; its pieces, faces, planes and entry polygons are numbered from 0 in the cell, as the host
// numbers them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "patch_clip.hpp"

namespace bolt::formula_device {

    using patch_clip::Numbers;
    using patch_clip::Plane;
    using patch_clip::V2;
    using patch_clip::V3;

    // A vector whose `resize` does not clear what it adds: the arrays of the scene are written by many threads at once
    // (the pages are first touched where they are written) and the product is copied into them.
    template <class T> struct DefaultInit {
        using value_type = T;
        DefaultInit() = default;
        template <class U> DefaultInit(const DefaultInit<U>&) {}
        T* allocate(std::size_t n) { return static_cast<T*>(::operator new(n * sizeof(T))); }
        void deallocate(T* p, std::size_t) { ::operator delete(p); }
        template <class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
        template <class U, class... A> void construct(U* p, A&&... a) {
            ::new (static_cast<void*>(p)) U(static_cast<A&&>(a)...);
        }
        template <class U> bool operator==(const DefaultInit<U>&) const { return true; }
        template <class U> bool operator!=(const DefaultInit<U>&) const { return false; }
    };
    template <class T> using HostVec = std::vector<T, DefaultInit<T>>;

    // The pages of [at, at + bytes) touched by all threads at once (patch_host.cpp).
    void touch_pages(void* at, std::size_t bytes);

    struct CellRec {
        int plane_first, plane_count, piece_first, piece_count, face_first, face_count, K;
        float tol, crease;
    };
    // A piece in the cell's frame: its corners, its front normal, and, for a surface lying in a face, the face and the
    // corners in the face's (s, t).
    struct PieceRec {
        V3 p[3];
        V3 m;
        V2 st[3];
        int face, material, two_sided;
    };
    // A face of a cell: the plane's origin and axes, the area of a unit of (s, t), and the entry polygons that cut it,
    // from `poly_first` of the cell's list (the polygons of the entry pieces of the face, the pieces in order and the
    // polygons of a piece in order).
    struct FaceRec {
        V3 origin, eu, ev;
        float scale;
        int poly_first, poly_count;
    };
    struct PolyRec {
        int entry, vfirst, n;
    };

    struct Input {
        Numbers num;
        // Bring the fragments' boxes (the signs of the centroids against the planes) down too (the check).
        bool boxes = false;
        HostVec<CellRec> cells;
        HostVec<Plane> planes;
        HostVec<PieceRec> pieces;
        HostVec<FaceRec> faces;
        HostVec<PolyRec> polys;
        HostVec<V2> poly_vertices;
    };

    // What the stage leaves, by the cell numbers and the order of the host's own part A.
    struct Product {
        // By cell: 1 where the cell's product is whole (0: a polygon or a list did not fit: the host makes the cell).
        std::vector<char> ok;
        std::vector<int> dropped;  // by cell: the parts of surfaces lying in faces dropped as slivers
        // The fragments of all cells, a cell's after the cell before's (`fragment_first`, one more than the cells).
        HostVec<int> fragment_first;
        HostVec<int> f_piece, f_entry, f_n;  // the piece (in the cell), the entry piece (-1), the corners
        HostVec<long long> f_voff;           // where its corners start in `corners` (and, less `st_first`, in `st`)
        HostVec<float> f_area;
        HostVec<V3> f_centroid;
        HostVec<std::uint64_t> f_signs;
        // The box: bit 63 - k of b0 is plane k's sign, planes 64 and up in b1 (only when asked).
        HostVec<std::uint64_t> f_b0, f_b1;
        HostVec<int> f_patch;  // two a fragment (front, back), the patch in the cell before the sliver merge, -1 none
        HostVec<V3> corners;
        // The corners of the fragments of surfaces lying in faces, in the face's (s, t): the corner at `corners[k]` of
        // such a fragment is `st[k - st_first]` (they are the last corners).
        HostVec<V2> st;
        long long st_first = 0;
        // The non-face pieces (the pieces' numbers in the scene's list), and by such a piece where its list of crossing
        // planes starts in `crossing` (one more at the end).
        std::vector<int> nf_piece;
        HostVec<int> nf_cross_first;
        std::vector<int> crossing_first;  // by piece of all cells (one more at the end): where its list starts
        HostVec<int> crossing;
        // The patches before the sliver merge: by cell the first (`patch_first`), by patch its side; the members
        // (fragment, side) of all the patches in the order the host lists them, by cell (`member_first`).
        HostVec<int> patch_first;
        HostVec<signed char> patch_side;
        HostVec<int> member_first;
        HostVec<int> member_fragment, member_patch;
        HostVec<signed char> member_side;
        // By patch (of all cells, in the cell's numbering) the root of its connected surface (the least patch of it),
        // and the pairs of patches (of all cells, global numbers) that share an edge, once each: the smaller number in
        // the upper word of the key, the larger in the lower, in order.
        HostVec<int> surface;
        HostVec<std::uint64_t> adjacent_keys;
    };

    // What the sweep's threads do, counted (BOLT_PATCH_STATS=1: a diagnostic, one extra pass over each sweep): a thread
    // is one member; `iter` the members it scans along x, `calls` the pairs that reach the edge test; a warp is 32
    // threads in a row of the sweep's order; its lanes' use is the sum of its lanes' counts over 32 times the largest
    // of them.
    struct SweepStats {
        unsigned long long threads = 0, warps = 0;
        unsigned long long iter = 0, bbox = 0, calls = 0, hits = 0;
        unsigned long long warp_iter_max32 = 0, warp_calls_max32 = 0;
        unsigned long long hist_iter[32] = {}, hist_calls[32] = {};  // by log2 (count + 1)
    };

    struct Timings {
        // The device's time of each part in milliseconds, in the order they ran, and the host's wall between the first
        // and the last call.
        std::vector<std::pair<std::string, float>> parts;
        float wall_ms = 0.0f;
        std::size_t peak_bytes = 0;
        long fragments = 0, members = 0, pairs = 0, edges = 0, rounds = 0;
        // The surfaces' pass: the pairs of patches whose boxes meet, the members that went to the sweep, the pairs of
        // patches left once each.
        long patch_pairs = 0, candidates = 0, pairs_unique = 0;
        bool have_stats = false;
        SweepStats stats[2];  // the patches' sweep, the surfaces' sweep
    };

    // Part A of the shapes of the cells of `in` on the device, in single precision. Throws std::runtime_error on a
    // device fault.
    void make_patches(const Input& in, Product* out, Timings* times);

}  // namespace bolt::formula_device
