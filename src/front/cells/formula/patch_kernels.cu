// The patches of the formula kind's cells on the device (formula_patches.cpp, shape_a_host): the pieces of every cell
// of the scene clipped in one launch, the fragments counted, scanned and written, the patches as the components of the
// graph of fragments that share an edge, the connected surfaces and the graph of the patches. Single precision, no
// fused multiply-add (--fmad=false); the clips are patch_clip.hpp, the same functions as the host's. A thread takes a
// piece (a pair of a piece and an entry polygon for a surface lying in a face), a fragment, a member of a group, an
// edge; the sorts and scans are CUB's.
#include <cuda_runtime.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/front/device_memory.hpp"
#include "patch_arrays.hpp"

namespace bolt::formula_device {

    namespace dw = bolt::device_walk;
    using namespace patch_clip;

    namespace {

        constexpr int BLOCK = 256;
        // The fragments' kernels hold a stack of polygons a thread: fewer threads a block.
        constexpr int HEAVY = 64;

        inline int blocks_of(long long items, int block = BLOCK) {
            return static_cast<int>((items + block - 1) / block);
        }

        // The device's blocks of one call, counted: what is live now and the most that was.
        class Memory {
        public:
            explicit Memory(cudaStream_t s) : stream_(s) {}
            template <class T> T* take(std::size_t count) {
                auto block = std::make_unique<dw::PoolBlock>(stream_);
                block->allocate(count * sizeof(T));
                live_ += block->size;
                peak_ = std::max(peak_, live_);
                T* at = reinterpret_cast<T*>(block->data);
                blocks_.push_back(std::move(block));
                return at;
            }
            // Gives back what `at` was taken as (a block that is no longer read).
            void give(const void* at) {
                for (auto& b : blocks_) {
                    if (b && b->data == at) {
                        live_ -= b->size;
                        b.reset();
                        return;
                    }
                }
            }
            std::size_t peak() const { return peak_; }

        private:
            cudaStream_t stream_;
            std::vector<std::unique_ptr<dw::PoolBlock>> blocks_;
            std::size_t live_ = 0, peak_ = 0;
        };

        // ---- the views the kernels read and write ----

        struct Scene {
            Numbers num;
            const CellRec* cells;
            const Plane* planes;
            const PieceRec* pieces;
            const FaceRec* faces;
            const PolyRec* polys;
            const V2* poly_vertices;
        };

        // The work: a non-face piece an item, a pair of a piece lying in a face and an entry polygon an item.
        struct Work {
            int nf_count, pair_count, if_count;
            const int* nf_piece;  // the piece (global), by item
            const int* nf_cell;
            const int* if_piece;  // the piece lying in a face (global), by piece of that list
            const int* if_cell;
            const int* if_pair_first;  // by piece of the list, one more
            // counted
            int* nf_nfrag;
            int* nf_ncorner;
            int* nf_ncross;
            int* if_keep;
            int* if_ncorner;
            int* cell_over;
            int* cell_dropped;
            // scans
            const int* nf_frag_first;  // by item, one more
            const int* nf_corner_first;
            const int* nf_cross_first;
            const int* if_frag_first;  // by pair, one more
            const int* if_corner_first;
            const int* cell_nf_first;    // by cell, one more: the first non-face item of the cell
            const int* cell_pair_first;  // by cell, one more: the first pair of the cell
            const int* cell_frag_first;  // by cell, one more: the first fragment of the cell
            int nf_corners_total;
            // written
            int* f_piece;
            int* f_entry;
            int* f_n;
            long long* f_voff;
            float* f_area;
            V3* f_centroid;
            std::uint64_t* f_signs;
            std::uint64_t* f_b0;
            std::uint64_t* f_b1;
            int* f_cell;
            V3* corners;
            V2* st;
            int* crossing;
        };

        // The first index of `first` (n + 1 entries, non-decreasing) whose next entry is above `at`: the list `at`
        // falls in.
        __device__ inline int list_of(const int* first, int n, int at) {
            int lo = 0, hi = n;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                (first[mid] <= at ? lo : hi) = mid;
            }
            return lo;
        }

        // One launch a piece that lies in no face, the first time to count its fragments, the second to write them: the
        // same clip both times. One thread a piece (the fragments of a piece are one depth-first walk), few threads a
        // block for the stack of polygons.
        template <bool WRITE> __global__ __launch_bounds__(HEAVY) void nonface_kernel(Scene sc, Work w) {
            const int i = blockIdx.x * HEAVY + threadIdx.x;
            if (i >= w.nf_count) {
                return;
            }
            const int c = w.nf_cell[i];
            const CellRec cr = sc.cells[c];
            const PieceRec& pc = sc.pieces[w.nf_piece[i]];
            const Plane* planes = sc.planes + cr.plane_first;
            int cross[MAX_CROSSING];
            const int nc = crossing_planes(pc.p, planes, cr.plane_count, cr.tol, cross);
            if (nc < 0) {
                if (!WRITE) {
                    w.nf_nfrag[i] = 0;
                    w.nf_ncorner[i] = 0;
                    w.nf_ncross[i] = 0;
                    atomicOr(&w.cell_over[c], 1);
                }
                return;
            }
            if (!WRITE) {
                int nfrag = 0, ncorner = 0;
                const bool ok =
                    fragments_of_piece(sc.num, pc.p, planes, cross, nc, [&](const Poly& poly, std::uint64_t, float) {
                        ++nfrag;
                        ncorner += poly.n;
                    });
                if (!ok) {
                    atomicOr(&w.cell_over[c], 1);
                }
                w.nf_nfrag[i] = nfrag;
                w.nf_ncorner[i] = ncorner;
                w.nf_ncross[i] = nc;
                return;
            }
            for (int k = 0; k < nc; ++k) {
                w.crossing[w.nf_cross_first[i] + k] = cross[k];
            }
            int k = 0;
            long long at = w.nf_corner_first[i];
            const int g0 = w.cell_frag_first[c] + (w.nf_frag_first[i] - w.nf_frag_first[w.cell_nf_first[c]]);
            fragments_of_piece(sc.num, pc.p, planes, cross, nc, [&](const Poly& poly, std::uint64_t signs, float area) {
                const int g = g0 + k++;
                w.f_piece[g] = w.nf_piece[i] - cr.piece_first;
                w.f_entry[g] = -1;
                w.f_n[g] = poly.n;
                w.f_voff[g] = at;
                w.f_area[g] = area;
                const V3 centroid = poly_centroid(poly);
                w.f_centroid[g] = centroid;
                w.f_signs[g] = signs;
                w.f_cell[g] = c;
                std::uint64_t b0 = 0, b1 = 0;
                for (int p = 0; p < cr.plane_count; ++p) {
                    if (plane_value(planes[p], centroid) >= -cr.tol) {
                        if (p < 64) {
                            b0 |= std::uint64_t(1) << (63 - p);
                        } else {
                            b1 |= std::uint64_t(1) << (63 - (p - 64));
                        }
                    }
                }
                w.f_b0[g] = b0;
                w.f_b1[g] = b1;
                for (int v = 0; v < poly.n; ++v) {
                    w.corners[at + v] = poly.v[v];
                }
                at += poly.n;
            });
        }

        // The part of a surface lying in a face that an entry polygon holds, as the host's loop finds it (the
        // triangle's polygon in (s, t), counter clockwise, clipped by every edge of the polygon). A pair whose boxes
        // are apart by more than a thousandth of their sizes holds nothing and is not clipped.
        __device__ inline bool in_face_part(const Scene& sc, const PieceRec& pc, const PolyRec& pr, Poly2* part,
                                            float* sliver) {
            Poly2 tri;
            tri.n = 3;
            tri.over = false;
            for (int c = 0; c < 3; ++c) {
                tri.v[c] = pc.st[c];
            }
            counter_clockwise(&tri);
            *sliver = sc.num.owned_sliver * area2(tri);
            const V2* cell = sc.poly_vertices + pr.vfirst;
            V2 tlo = tri.v[0], thi = tri.v[0], clo = cell[0], chi = cell[0];
            for (int v = 1; v < 3; ++v) {
                tlo = {fmin_(tlo.x, tri.v[v].x), fmin_(tlo.y, tri.v[v].y)};
                thi = {fmax_(thi.x, tri.v[v].x), fmax_(thi.y, tri.v[v].y)};
            }
            for (int v = 1; v < pr.n; ++v) {
                clo = {fmin_(clo.x, cell[v].x), fmin_(clo.y, cell[v].y)};
                chi = {fmax_(chi.x, cell[v].x), fmax_(chi.y, cell[v].y)};
            }
            const float margin =
                1.0e-3f * fmax_(fmax_(thi.x - tlo.x, thi.y - tlo.y), fmax_(chi.x - clo.x, chi.y - clo.y));
            if (thi.x < clo.x - margin || chi.x < tlo.x - margin || thi.y < clo.y - margin || chi.y < tlo.y - margin) {
                part->n = 0;
                part->over = false;
                return false;
            }
            intersect_convex2(tri, cell, pr.n, sc.num.polygon_vertex_merge, part);
            return true;
        }

        template <bool WRITE> __global__ __launch_bounds__(BLOCK) void inface_kernel(Scene sc, Work w) {
            const int p = blockIdx.x * BLOCK + threadIdx.x;
            if (p >= w.pair_count) {
                return;
            }
            const int k = list_of(w.if_pair_first, w.if_count, p);
            const int c = w.if_cell[k];
            const CellRec cr = sc.cells[c];
            const PieceRec& pc = sc.pieces[w.if_piece[k]];
            const FaceRec& face = sc.faces[cr.face_first + pc.face];
            const PolyRec pr = sc.polys[face.poly_first + (p - w.if_pair_first[k])];
            Poly2 part;
            float sliver;
            in_face_part(sc, pc, pr, &part, &sliver);
            if (part.over) {
                if (!WRITE) {
                    atomicOr(&w.cell_over[c], 1);
                    w.if_keep[p] = 0;
                    w.if_ncorner[p] = 0;
                }
                return;
            }
            const float a2 = part.n >= 3 ? area2(part) : 0.0f;
            const bool keep = a2 > sliver;
            if (!WRITE) {
                if (!keep && a2 > 0.0f) {
                    atomicAdd(&w.cell_dropped[c], 1);
                }
                w.if_keep[p] = keep ? 1 : 0;
                w.if_ncorner[p] = keep ? part.n : 0;
                return;
            }
            if (!keep) {
                return;
            }
            const int g = w.cell_frag_first[c] +
                          (w.nf_frag_first[w.cell_nf_first[c + 1]] - w.nf_frag_first[w.cell_nf_first[c]]) +
                          (w.if_frag_first[p] - w.if_frag_first[w.cell_pair_first[c]]);
            const long long at = static_cast<long long>(w.nf_corners_total) + w.if_corner_first[p];
            V3 poly[MAX_CORNERS_2D];
            for (int v = 0; v < part.n; ++v) {
                const V2 s = part.v[v];
                poly[v] = add(add(face.origin, scale(s.x, face.eu)), scale(s.y, face.ev));
                w.corners[at + v] = poly[v];
                w.st[w.if_corner_first[p] + v] = s;
            }
            w.f_piece[g] = w.if_piece[k] - cr.piece_first;
            w.f_entry[g] = pr.entry;
            w.f_n[g] = part.n;
            w.f_voff[g] = at;
            w.f_area[g] = a2 * face.scale;
            w.f_centroid[g] = poly_centroid(poly, part.n);
            w.f_signs[g] = 0;
            w.f_b0[g] = 0;
            w.f_b1[g] = 0;
            w.f_cell[g] = c;
        }

        // By cell: how many fragments the cell has (its non-face pieces', then its surfaces' in faces).
        __global__ void cell_counts_kernel(Work w, int cells, int* count) {
            const int c = blockIdx.x * BLOCK + threadIdx.x;
            if (c >= cells) {
                return;
            }
            const int a = w.nf_frag_first[w.cell_nf_first[c + 1]] - w.nf_frag_first[w.cell_nf_first[c]];
            const int b = w.if_frag_first[w.cell_pair_first[c + 1]] - w.if_frag_first[w.cell_pair_first[c]];
            count[c] = a + b;
        }

        // ---- the groups of fragments that may be one patch ----

        // A member: a fragment seen from one side. Its group is the cell, the kind of surface, the material, the side,
        // the entry piece of a surface lying in a face and the fragment's box (the signs of its centroid against every
        // plane); a member sorts by these, then by its fragment.
        struct MKey {
            unsigned cell;
            int cls, material, side, entry;
            std::uint64_t b0, b1;
            int g;
        };

        struct GroupLess {
            __device__ bool operator()(const MKey& a, const MKey& b) const {
                if (a.cell != b.cell)
                    return a.cell < b.cell;
                if (a.cls != b.cls)
                    return a.cls < b.cls;
                if (a.material != b.material)
                    return a.material < b.material;
                if (a.side != b.side)
                    return a.side < b.side;
                if (a.entry != b.entry)
                    return a.entry < b.entry;
                if (a.b0 != b.b0)
                    return a.b0 < b.b0;
                if (a.b1 != b.b1)
                    return a.b1 < b.b1;
                return a.g < b.g;
            }
        };
        // The classes of the connected surfaces: the cell, the face a surface lies in (-1: none), the material and the
        // side; then the fragment.
        struct ClassLess {
            __device__ bool operator()(const MKey& a, const MKey& b) const {
                if (a.cell != b.cell)
                    return a.cell < b.cell;
                if (a.cls != b.cls)
                    return a.cls < b.cls;
                if (a.material != b.material)
                    return a.material < b.material;
                if (a.side != b.side)
                    return a.side < b.side;
                return a.g < b.g;
            }
        };

        constexpr unsigned NO_CELL = 0xffffffffu;

        __global__ void member_keys_kernel(Scene sc, int fragments, const int* f_cell, const int* f_piece,
                                           const int* f_entry, const std::uint64_t* f_b0, const std::uint64_t* f_b1,
                                           MKey* keys) {
            const int g = blockIdx.x * BLOCK + threadIdx.x;
            if (g >= fragments) {
                return;
            }
            const int c = f_cell[g];
            const PieceRec& pc = sc.pieces[sc.cells[c].piece_first + f_piece[g]];
            for (int s = 0; s < 2; ++s) {
                const int side = s == 0 ? 1 : -1;
                MKey k;
                k.g = g;
                k.side = side;
                if (side < 0 && !pc.two_sided) {
                    k.cell = NO_CELL;
                    k.cls = k.material = k.entry = 0;
                    k.b0 = k.b1 = 0;
                } else {
                    k.cell = static_cast<unsigned>(c);
                    k.cls = pc.face >= 0 ? 1 : 0;
                    k.material = pc.material;
                    k.entry = pc.face >= 0 ? f_entry[g] : 0;
                    k.b0 = f_b0[g];
                    k.b1 = f_b1[g];
                }
                keys[2 * g + s] = k;
            }
        }

        __global__ void valid_kernel(const MKey* keys, int n, int* flag) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                flag[i] = keys[i].cell != NO_CELL ? 1 : 0;
            }
        }

        // The class keys of the members in the order of the first sort: the face the surface lies in, in `cls`.
        __global__ void class_keys_kernel(Scene sc, int members, const MKey* in, const int* f_cell, const int* f_piece,
                                          const int* patch_of_member, MKey* out) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= members) {
                return;
            }
            MKey k = in[i];
            const PieceRec& pc = sc.pieces[sc.cells[k.cell].piece_first + f_piece[k.g]];
            k.cls = pc.face;
            k.entry = 0;
            k.b0 = static_cast<std::uint64_t>(patch_of_member[i]);  // carries the member's patch (global)
            k.b1 = 0;
            out[i] = k;
            (void)f_cell;
        }

        // A group starts where the key changes (in the key's own order).
        template <bool CLASS> __global__ void heads_kernel(const MKey* keys, int n, int* head) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= n) {
                return;
            }
            bool starts = i == 0;
            if (i > 0) {
                const MKey a = keys[i - 1], b = keys[i];
                starts = a.cell != b.cell || a.cls != b.cls || a.material != b.material || a.side != b.side;
                if (!CLASS) {
                    starts = starts || a.entry != b.entry || a.b0 != b.b0 || a.b1 != b.b1;
                }
            }
            head[i] = starts ? 1 : 0;
        }

        // By member: the box of its fragment, the longest edge of it, its front normal; and the group's longest edge
        // (as an ordered integer).
        __global__ void boxes_kernel(Scene sc, int n, const MKey* keys, const int* group, const int* f_piece,
                                     const int* f_n, const long long* f_voff, const V3* corners, V3* lo, V3* hi,
                                     float* extent, V3* normal, unsigned* group_longest) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= n) {
                return;
            }
            const int g = keys[i].g;
            const V3* v = corners + f_voff[g];
            const int count = f_n[g];
            V3 l = v[0], h = v[0];
            for (int k = 0; k < count; ++k) {
                l = {fmin_(l.x, v[k].x), fmin_(l.y, v[k].y), fmin_(l.z, v[k].z)};
                h = {fmax_(h.x, v[k].x), fmax_(h.y, v[k].y), fmax_(h.z, v[k].z)};
            }
            const float e = poly_extent(v, count);
            lo[i] = l;
            hi[i] = h;
            extent[i] = e;
            normal[i] = sc.pieces[sc.cells[keys[i].cell].piece_first + f_piece[g]].m;
            atomicMax(&group_longest[group[i]], __float_as_uint(e));
        }

        // A float as an unsigned integer that orders as the float does (atomics on boxes, sort keys); a zero is a zero.
        __device__ inline unsigned ordered_of(float x) {
            if (x == 0.0f) {
                x = 0.0f;
            }
            const unsigned u = __float_as_uint(x);
            return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
        }
        __device__ inline float float_of_ordered(unsigned u) {
            return __uint_as_float((u & 0x80000000u) != 0 ? (u & 0x7fffffffu) : ~u);
        }

        // The key of the sweep's order: the group, then the least corner along x (the host's `lo[a].x < lo[b].x`; a
        // zero is a zero). With `candidate`, the members that are not one get the last key: they sort after all the
        // others and the sweep does not see them.
        __global__ void sweep_keys_kernel(int n, const int* group, const V3* lo, const int* candidate,
                                          std::uint64_t* keys, int* values) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= n) {
                return;
            }
            keys[i] = candidate != nullptr && candidate[i] == 0
                          ? ~0ull
                          : (static_cast<std::uint64_t>(group[i]) << 32) | ordered_of(lo[i].x);
            values[i] = i;
        }

        struct Sweep {
            int n;
            int mode;  // 0: the patches (edges between members), 1: the surfaces (edges between the members' patches)
            float component_edge;
            const CellRec* cells;
            const MKey* keys;
            const int* group;
            const int* group_end;  // by group, the end of its members (the groups lie in the order of the members)
            const unsigned* group_longest;
            const int* order;  // the members in the order of the sweep
            const V3* lo;
            const V3* hi;
            const float* extent;
            const V3* normal;
            const int* f_n;
            const long long* f_voff;
            const V3* corners;
            long long capacity;
            int2* edges;
            unsigned long long* count;
        };

        // One thread a member in the order of the sweep: it goes on over the members after it in its group while their
        // boxes can still reach along x, and tests the pair as the host's loop does; every pair that shares an edge is
        // an edge.
        __global__ __launch_bounds__(HEAVY) void sweep_kernel(Sweep s) {
            const int pos = blockIdx.x * HEAVY + threadIdx.x;
            if (pos >= s.n) {
                return;
            }
            const int a = s.order[pos];
            const int group = s.group[a];
            const int end = s.group_end[group];
            const float reach_most = s.component_edge * __uint_as_float(s.group_longest[group]);
            const int ga = s.keys[a].g;
            const V3* pa = s.corners + s.f_voff[ga];
            const int na = s.f_n[ga];
            for (int t = pos + 1; t < end; ++t) {
                const int b = s.order[t];
                if (s.lo[b].x > s.hi[a].x + reach_most) {
                    break;
                }
                const float reach = s.component_edge * fmax_(s.extent[a], s.extent[b]);
                if (s.lo[b].y > s.hi[a].y + reach || s.hi[b].y < s.lo[a].y - reach || s.lo[b].z > s.hi[a].z + reach ||
                    s.hi[b].z < s.lo[a].z - reach) {
                    continue;
                }
                if (dot(s.normal[a], s.normal[b]) < s.cells[s.keys[a].cell].crease) {
                    continue;
                }
                const int gb = s.keys[b].g;
                if (!share_edge(pa, na, s.corners + s.f_voff[gb], s.f_n[gb], reach, reach)) {
                    continue;
                }
                int2 e;
                if (s.mode == 0) {
                    e = {a, b};
                } else {
                    e = {static_cast<int>(s.keys[a].b0), static_cast<int>(s.keys[b].b0)};
                    if (e.x == e.y) {
                        continue;
                    }
                }
                const unsigned long long at = atomicAdd(s.count, 1ull);
                if (at < static_cast<unsigned long long>(s.capacity)) {
                    s.edges[at] = e;
                }
            }
        }

        // The counts of what the sweep's threads do (a diagnostic copy of sweep_kernel's loop, warp by warp).
        __device__ inline int log2_bucket(unsigned long long v) {
            int b = 0;
            for (v += 1; v > 1; v >>= 1) {
                ++b;
            }
            return b < 31 ? b : 31;
        }
        __global__ __launch_bounds__(BLOCK) void sweep_stats_kernel(Sweep s, SweepStats* out) {
            const int pos = blockIdx.x * BLOCK + threadIdx.x;
            unsigned long long iter = 0, bbox = 0, calls = 0, hits = 0;
            if (pos < s.n) {
                const int a = s.order[pos];
                const int group = s.group[a];
                const int end = s.group_end[group];
                const float reach_most = s.component_edge * __uint_as_float(s.group_longest[group]);
                const int ga = s.keys[a].g;
                const V3* pa = s.corners + s.f_voff[ga];
                const int na = s.f_n[ga];
                for (int t = pos + 1; t < end; ++t) {
                    const int b = s.order[t];
                    if (s.lo[b].x > s.hi[a].x + reach_most) {
                        break;
                    }
                    ++iter;
                    const float reach = s.component_edge * fmax_(s.extent[a], s.extent[b]);
                    if (s.lo[b].y > s.hi[a].y + reach || s.hi[b].y < s.lo[a].y - reach ||
                        s.lo[b].z > s.hi[a].z + reach || s.hi[b].z < s.lo[a].z - reach) {
                        continue;
                    }
                    ++bbox;
                    if (dot(s.normal[a], s.normal[b]) < s.cells[s.keys[a].cell].crease) {
                        continue;
                    }
                    ++calls;
                    const int gb = s.keys[b].g;
                    if (share_edge(pa, na, s.corners + s.f_voff[gb], s.f_n[gb], reach, reach)) {
                        ++hits;
                    }
                }
            }
            unsigned long long max_iter = iter, max_calls = calls, sum_iter = iter, sum_calls = calls;
            for (int d = 16; d > 0; d >>= 1) {
                max_iter = max(max_iter, __shfl_xor_sync(0xffffffffu, max_iter, d));
                max_calls = max(max_calls, __shfl_xor_sync(0xffffffffu, max_calls, d));
                sum_iter += __shfl_xor_sync(0xffffffffu, sum_iter, d);
                sum_calls += __shfl_xor_sync(0xffffffffu, sum_calls, d);
            }
            if (pos < s.n) {
                atomicAdd(&out->threads, 1ull);
                atomicAdd(&out->iter, iter);
                atomicAdd(&out->bbox, bbox);
                atomicAdd(&out->calls, calls);
                atomicAdd(&out->hits, hits);
                atomicAdd(&out->hist_iter[log2_bucket(iter)], 1ull);
                atomicAdd(&out->hist_calls[log2_bucket(calls)], 1ull);
                if ((threadIdx.x & 31) == 0) {
                    atomicAdd(&out->warps, 1ull);
                    atomicAdd(&out->warp_iter_max32, 32ull * max_iter);
                    atomicAdd(&out->warp_calls_max32, 32ull * max_calls);
                }
            }
        }

        // ---- the surfaces' pass: only the members that can reach another patch ----
        //
        // Two fragments of one group that share an edge are one patch already (the first pass made the same test), so
        // the surfaces' pass has to test fragments of different patches only; and a fragment can share an edge with a
        // fragment of another patch only if its box, widened by the reach the test allows, meets that patch's box (the
        // test's own first conditions, on boxes that hold the fragments and a reach that is at least the pair's). The
        // patches' boxes meet in a few pairs; a member is a candidate only if its box meets the box of a neighbour of
        // its patch. The sweep takes the candidates alone; every pair it could have tested is still tested, by the same
        // function and in the same order.

        // The box of every patch (the least and the greatest corner of its members, as ordered integers), its longest
        // member extent, and the class it lies in.
        __global__ void patch_boxes_kernel(int n, const MKey* keys, const int* group, const V3* lo, const V3* hi,
                                           const float* extent, unsigned* plo, unsigned* phi, unsigned* pext,
                                           int* pclass) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= n) {
                return;
            }
            const int P = static_cast<int>(keys[i].b0);
            atomicMin(&plo[3 * P + 0], ordered_of(lo[i].x));
            atomicMin(&plo[3 * P + 1], ordered_of(lo[i].y));
            atomicMin(&plo[3 * P + 2], ordered_of(lo[i].z));
            atomicMax(&phi[3 * P + 0], ordered_of(hi[i].x));
            atomicMax(&phi[3 * P + 1], ordered_of(hi[i].y));
            atomicMax(&phi[3 * P + 2], ordered_of(hi[i].z));
            atomicMax(&pext[P], __float_as_uint(extent[i]));
            pclass[P] = group[i];
        }
        // The key of the order of the patches: the class, then the least corner along x.
        __global__ void patch_keys_kernel(int n, const int* pclass, const unsigned* plo, std::uint64_t* keys,
                                          int* values) {
            const int P = blockIdx.x * BLOCK + threadIdx.x;
            if (P < n) {
                keys[P] = (static_cast<std::uint64_t>(pclass[P]) << 32) | plo[3 * P];
                values[P] = P;
            }
        }
        // By class, the end of its run in an order (the order's key is the class first).
        __global__ void run_end_kernel(int n, const int* order, const int* cls_of, int* end) {
            const int pos = blockIdx.x * BLOCK + threadIdx.x;
            if (pos >= n) {
                return;
            }
            const int c = cls_of[order[pos]];
            if (pos + 1 == n || cls_of[order[pos + 1]] != c) {
                end[c] = pos + 1;
            }
        }
        struct PatchSweep {
            int n;
            float component_edge;
            const int* order;
            const int* pclass;
            const int* class_end;
            const unsigned* class_longest;
            const unsigned* plo;
            const unsigned* phi;
            const unsigned* pext;
            // the neighbours: counted, then written
            int* count;
            const int* first;
            int* cursor;
            int* list;
        };
        // One thread a patch in the order: the patches after it in its class whose boxes, widened by the reach the
        // fragments' test allows (the longest member extent of either, times component_edge), meet its box: a pair.
        template <bool WRITE> __global__ void patch_pairs_kernel(PatchSweep s) {
            const int pos = blockIdx.x * BLOCK + threadIdx.x;
            if (pos >= s.n) {
                return;
            }
            const int P = s.order[pos];
            const int cls = s.pclass[P];
            const int end = s.class_end[cls];
            const float reach_most = s.component_edge * __uint_as_float(s.class_longest[cls]);
            float lo[3], hi[3];
            for (int c = 0; c < 3; ++c) {
                lo[c] = float_of_ordered(s.plo[3 * P + c]);
                hi[c] = float_of_ordered(s.phi[3 * P + c]);
            }
            for (int t = pos + 1; t < end; ++t) {
                const int Q = s.order[t];
                if (float_of_ordered(s.plo[3 * Q]) > hi[0] + reach_most) {
                    break;
                }
                const float reach = s.component_edge * fmax_(__uint_as_float(s.pext[P]), __uint_as_float(s.pext[Q]));
                bool meet = true;
                for (int c = 0; c < 3; ++c) {
                    meet = meet && float_of_ordered(s.plo[3 * Q + c]) <= hi[c] + reach &&
                           float_of_ordered(s.phi[3 * Q + c]) >= lo[c] - reach;
                }
                if (!meet) {
                    continue;
                }
                if (WRITE) {
                    s.list[s.first[P] + atomicAdd(&s.cursor[P], 1)] = Q;
                    s.list[s.first[Q] + atomicAdd(&s.cursor[Q], 1)] = P;
                } else {
                    atomicAdd(&s.count[P], 1);
                    atomicAdd(&s.count[Q], 1);
                }
            }
        }
        // A member is a candidate if its box, widened by the reach it can have with the longest fragment of a
        // neighbouring patch, meets that patch's box.
        __global__ void candidate_kernel(int n, const MKey* keys, const V3* lo, const V3* hi, const float* extent,
                                         float component_edge, const unsigned* plo, const unsigned* phi,
                                         const unsigned* pext, const int* nb_first, const int* nb_list, int* candidate,
                                         unsigned long long* total) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= n) {
                return;
            }
            const int P = static_cast<int>(keys[i].b0);
            const float l[3] = {lo[i].x, lo[i].y, lo[i].z}, h[3] = {hi[i].x, hi[i].y, hi[i].z};
            int is = 0;
            for (int k = nb_first[P]; k < nb_first[P + 1] && is == 0; ++k) {
                const int Q = nb_list[k];
                const float reach = component_edge * fmax_(extent[i], __uint_as_float(pext[Q]));
                bool meet = true;
                for (int c = 0; c < 3; ++c) {
                    meet = meet && float_of_ordered(plo[3 * Q + c]) <= h[c] + reach &&
                           float_of_ordered(phi[3 * Q + c]) >= l[c] - reach;
                }
                is = meet ? 1 : 0;
            }
            candidate[i] = is;
            if (is != 0) {
                atomicAdd(total, 1ull);
            }
        }
        // The pairs of patches an edge joins, as one number each: the smaller patch above, the larger below.
        __global__ void pair_keys_kernel(const int2* edges, long long count, std::uint64_t* keys) {
            const long long i = static_cast<long long>(blockIdx.x) * BLOCK + threadIdx.x;
            if (i < count) {
                const int a = min(edges[i].x, edges[i].y), b = max(edges[i].x, edges[i].y);
                keys[i] = (static_cast<std::uint64_t>(a) << 32) | static_cast<unsigned>(b);
            }
        }

        // The surfaces' sweep over the neighbouring patches. The candidates are put in the order (patch, least corner
        // along x, member): a patch's members lie together, each in a record of its own (a window of them is read in a
        // row, not gathered). A candidate scans, in each neighbour of its patch whose box its own meets, the members
        // that come after it in the host's order (least corner along x, then member) as long as their least corner can
        // still be reached by the host's own bound: the members the host's sweep goes over after it in the class,
        // restricted to the patches that can hold a pair; the pair is tested by the same tests, the earlier member
        // first.
        struct SweepRec {
            V3 lo;
            float extent;
            V3 hi;
            int g;
        };
        __global__ void patch_order_keys_kernel(int n, const MKey* keys, const V3* lo, const int* candidate,
                                                std::uint64_t* skeys, int* svalues) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= n) {
                return;
            }
            skeys[i] = candidate[i] == 0 ? ~0ull : (static_cast<std::uint64_t>(keys[i].b0) << 32) | ordered_of(lo[i].x);
            svalues[i] = i;
        }
        __global__ void records_kernel(int n, const int* order, const MKey* keys, const V3* lo, const V3* hi,
                                       const float* extent, SweepRec* recs, int* pbeg, int* pend) {
            const int pos = blockIdx.x * BLOCK + threadIdx.x;
            if (pos >= n) {
                return;
            }
            const int m = order[pos];
            recs[pos] = {lo[m], extent[m], hi[m], keys[m].g};
            const int P = static_cast<int>(keys[m].b0);
            if (pos == 0 || static_cast<int>(keys[order[pos - 1]].b0) != P) {
                pbeg[P] = pos;
            }
            if (pos + 1 == n || static_cast<int>(keys[order[pos + 1]].b0) != P) {
                pend[P] = pos + 1;
            }
        }
        struct SurfaceSweep {
            int n;
            float component_edge;
            const CellRec* cells;
            const MKey* keys;
            const int* group;
            const unsigned* group_longest;
            const int* order;
            const SweepRec* recs;
            const V3* normal;
            const int* f_n;
            const long long* f_voff;
            const V3* corners;
            const unsigned* plo;
            const unsigned* phi;
            const unsigned* pext;
            const int* nb_first;
            const int* nb_list;
            const int* pbeg;
            const int* pend;
            long long capacity;
            int2* edges;
            unsigned long long* count;
        };
        __global__ __launch_bounds__(HEAVY) void surface_sweep_kernel(SurfaceSweep s) {
            const int pos = blockIdx.x * HEAVY + threadIdx.x;
            if (pos >= s.n) {
                return;
            }
            const int m = s.order[pos];
            const int P = static_cast<int>(s.keys[m].b0);
            const SweepRec ra = s.recs[pos];
            const float reach_most = s.component_edge * __uint_as_float(s.group_longest[s.group[m]]);
            const float crease = s.cells[s.keys[m].cell].crease;
            const V3* pa = s.corners + s.f_voff[ra.g];
            const int na = s.f_n[ra.g];
            const float l[3] = {ra.lo.x, ra.lo.y, ra.lo.z}, h[3] = {ra.hi.x, ra.hi.y, ra.hi.z};
            for (int k = s.nb_first[P]; k < s.nb_first[P + 1]; ++k) {
                const int Q = s.nb_list[k];
                const float reach_q = s.component_edge * fmax_(ra.extent, __uint_as_float(s.pext[Q]));
                bool meet = true;
                for (int c = 0; c < 3; ++c) {
                    meet = meet && float_of_ordered(s.plo[3 * Q + c]) <= h[c] + reach_q &&
                           float_of_ordered(s.phi[3 * Q + c]) >= l[c] - reach_q;
                }
                if (!meet) {
                    continue;
                }
                const int first = s.pbeg[Q], end = s.pend[Q];
                // the first member of Q after this one in the host's order
                int lo = first, hi = end;
                while (lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    const float x = s.recs[mid].lo.x;
                    const bool after = x > ra.lo.x || (x == ra.lo.x && s.order[mid] > m);
                    if (after) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                for (int t = lo; t < end; ++t) {
                    const SweepRec rb = s.recs[t];
                    if (rb.lo.x > ra.hi.x + reach_most) {
                        break;
                    }
                    const float reach = s.component_edge * fmax_(ra.extent, rb.extent);
                    if (rb.lo.y > ra.hi.y + reach || rb.hi.y < ra.lo.y - reach || rb.lo.z > ra.hi.z + reach ||
                        rb.hi.z < ra.lo.z - reach) {
                        continue;
                    }
                    if (dot(s.normal[m], s.normal[s.order[t]]) < crease) {
                        continue;
                    }
                    if (!share_edge(pa, na, s.corners + s.f_voff[rb.g], s.f_n[rb.g], reach, reach)) {
                        continue;
                    }
                    const unsigned long long at = atomicAdd(s.count, 1ull);
                    if (at < static_cast<unsigned long long>(s.capacity)) {
                        s.edges[at] = {P, Q};
                    }
                }
            }
        }

        // ---- the components: hook the larger root under the smaller, compress, until nothing changes ----

        __device__ inline int root_of(const int* parent, int x) {
            for (;;) {
                const int p = parent[x];
                if (p == x) {
                    return x;
                }
                x = p;
            }
        }
        __global__ void iota_kernel(int* a, int n) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                a[i] = i;
            }
        }
        __global__ void hook_kernel(const int2* edges, long long count, int* parent, int* changed) {
            const long long e = static_cast<long long>(blockIdx.x) * BLOCK + threadIdx.x;
            if (e >= count) {
                return;
            }
            const int ra = root_of(parent, edges[e].x), rb = root_of(parent, edges[e].y);
            if (ra != rb) {
                const int hi = ra > rb ? ra : rb, lo = ra > rb ? rb : ra;
                if (atomicMin(&parent[hi], lo) > lo) {
                    *changed = 1;
                }
            }
        }
        __global__ void compress_kernel(int* parent, int n) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                parent[i] = root_of(parent, i);
            }
        }

        // ---- the patches ----

        __global__ void head_kernel(const int* parent, int n, int* head) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                head[i] = parent[i] == i ? 1 : 0;
            }
        }
        // By cell: the first member (the members lie in the order of the cells; the cells with none have the next
        // cell's first).
        __global__ void cell_first_kernel(const MKey* keys, int members, int cells, int* first) {
            const int c = blockIdx.x * BLOCK + threadIdx.x;
            if (c > cells) {
                return;
            }
            int lo = 0, hi = members;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (keys[mid].cell < static_cast<unsigned>(c)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            first[c] = lo;
        }
        __global__ void member_patch_kernel(int members, const MKey* keys, const int* parent, const int* pid,
                                            const int* patch_first, int* member_patch_global, int* member_patch_local,
                                            int* f_patch, signed char* patch_side) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i >= members) {
                return;
            }
            const int root = parent[i];
            const int global = pid[root];
            const int cell = static_cast<int>(keys[i].cell);
            const int local = global - patch_first[cell];
            member_patch_global[i] = global;
            member_patch_local[i] = local;
            f_patch[2 * keys[i].g + (keys[i].side > 0 ? 0 : 1)] = local;
            if (root == i) {
                patch_side[global] = static_cast<signed char>(keys[i].side);
            }
        }
        __global__ void fill_kernel(int* a, int n, int value) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                a[i] = value;
            }
        }
        // Down to the cell's numbers of the surfaces' roots.
        __global__ void surface_kernel(const int* parent, int patches, const int* patch_cell, const int* patch_first,
                                       int* surface) {
            const int p = blockIdx.x * BLOCK + threadIdx.x;
            if (p < patches) {
                surface[p] = parent[p] - patch_first[patch_cell[p]];
            }
        }
        __global__ void patch_cell_kernel(int patches, int cells, const int* patch_first, int* patch_cell) {
            const int p = blockIdx.x * BLOCK + threadIdx.x;
            if (p < patches) {
                // the cell whose patches p lies in: the last with patch_first <= p
                int lo = 0, hi = cells;
                while (hi - lo > 1) {
                    const int mid = lo + (hi - lo) / 2;
                    (patch_first[mid] <= p ? lo : hi) = mid;
                }
                patch_cell[p] = lo;
            }
        }

        // ---- the host's side ----

        template <class T, class A> void up(T* to, const std::vector<T, A>& from, cudaStream_t s) {
            if (!from.empty()) {
                dw::check(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, s),
                          "copy to the device");
            }
        }
        // The host's destination is made without clearing it, its pages are touched by all threads at once (a page's
        // first touch inside the copy is one thread's, 0.7 ms a MB), then the copy is queued on the stream.
        template <class T, class A> void down(std::vector<T, A>* to, const T* from, std::size_t n, cudaStream_t s) {
            to->resize(n);
            if (n > 0) {
                touch_pages(to->data(), n * sizeof(T));
                dw::check(cudaMemcpyAsync(to->data(), from, n * sizeof(T), cudaMemcpyDeviceToHost, s),
                          "copy from the device");
            }
        }
        template <class T> T value_of(const T* from, cudaStream_t s) {
            T v;
            dw::check(cudaMemcpyAsync(&v, from, sizeof v, cudaMemcpyDeviceToHost, s), "copy a value");
            dw::check(cudaStreamSynchronize(s), "wait for a value");
            return v;
        }
        inline void zero(void* at, std::size_t bytes, cudaStream_t s) {
            if (bytes > 0) {
                dw::check(cudaMemsetAsync(at, 0, bytes, s), "clear");
            }
        }

        __global__ void scan_total_kernel(const int* in, int* out, int n) {
            out[n] = n > 0 ? out[n - 1] + in[n - 1] : 0;
        }

        // An exclusive running sum of n ints into out[0 .. n], the total at out[n].
        void scan(Memory& mem, const int* in, int* out, int n, cudaStream_t s) {
            std::size_t bytes = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n, s);
            void* temp = mem.take<char>(bytes);
            cub::DeviceScan::ExclusiveSum(temp, bytes, in, out, n, s);
            scan_total_kernel<<<1, 1, 0, s>>>(in, out, n);
            mem.give(temp);
        }

        class Clock {
        public:
            Clock(cudaStream_t s, Timings* times) : stream_(s), times_(times), events_(1, true) {
                dw::check(cudaEventRecord(events_[0], stream_), "event");
            }
            // The device's time since the last lap, under `name` (the stream waited for).
            void lap(const char* name) {
                dw::Events next(1, true);
                dw::check(cudaEventRecord(next[0], stream_), "event");
                dw::check(cudaEventSynchronize(next[0]), "event");
                float ms = 0.0f;
                dw::check(cudaEventElapsedTime(&ms, events_[0], next[0]), "event time");
                times_->parts.push_back({name, ms});
                dw::check(cudaEventRecord(events_[0], stream_), "event");
            }

        private:
            cudaStream_t stream_;
            Timings* times_;
            dw::Events events_;
        };

        // ---- the passes ----

        struct Ctx {
            Memory* mem;
            cudaStream_t s;
            Clock* clock;
            Timings* tm;
            Scene sc;
            Work w;
            int cells;
            int members;
            const MKey* keys;
            int patches;  // of all cells (the surfaces' pass)
            bool stats;   // count what the sweeps' threads do (BOLT_PATCH_STATS)
        };
        struct Groups {
            int* group;  // by member, its group
            int* end;    // by group, the end of its members
            int count;
        };
        struct Edges {
            int2* list;
            long long count;
        };

        __global__ void group_number_kernel(const int* head, int* group, int n) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                group[i] = group[i] + head[i] - 1;
            }
        }
        __global__ void group_end_kernel(const int* head, const int* group, int n, int* end) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n && (i + 1 == n || head[i + 1] != 0)) {
                end[group[i]] = i + 1;
            }
        }
        __global__ void gather_kernel(const int* in, const int* index, int n, int* out) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                out[i] = in[index[i]];
            }
        }
        __global__ void member_lists_kernel(const MKey* keys, int n, int* fragment, signed char* side) {
            const int i = blockIdx.x * BLOCK + threadIdx.x;
            if (i < n) {
                fragment[i] = keys[i].g;
                side[i] = static_cast<signed char>(keys[i].side);
            }
        }

        // The groups of the members in the order of cx.keys: a group is a run of members whose keys agree.
        Groups make_groups(Ctx& cx, bool classes) {
            Memory& mem = *cx.mem;
            const int members = cx.members;
            int* head = mem.take<int>(static_cast<std::size_t>(members));
            int* group = mem.take<int>(static_cast<std::size_t>(members) + 1);
            if (classes) {
                heads_kernel<true><<<blocks_of(members), BLOCK, 0, cx.s>>>(cx.keys, members, head);
            } else {
                heads_kernel<false><<<blocks_of(members), BLOCK, 0, cx.s>>>(cx.keys, members, head);
            }
            scan(mem, head, group, members, cx.s);
            const int count = value_of(group + members, cx.s);
            group_number_kernel<<<blocks_of(members), BLOCK, 0, cx.s>>>(head, group, members);
            int* end = mem.take<int>(static_cast<std::size_t>(count) + 1);
            group_end_kernel<<<blocks_of(members), BLOCK, 0, cx.s>>>(head, group, members, end);
            mem.give(head);
            return {group, end, count};
        }

        // The sweep over the groups: the boxes of the members, the order by the least corner along x, one thread a
        // member going on while the boxes can reach, the edges into a buffer that is made larger where it did not hold
        // them.
        Edges sweep(Ctx& cx, int mode, const Groups& gr) {
            Memory& mem = *cx.mem;
            const cudaStream_t s = cx.s;
            const int members = cx.members;
            V3* lo = mem.take<V3>(static_cast<std::size_t>(members));
            V3* hi = mem.take<V3>(static_cast<std::size_t>(members));
            float* extent = mem.take<float>(static_cast<std::size_t>(members));
            V3* normal = mem.take<V3>(static_cast<std::size_t>(members));
            unsigned* longest = mem.take<unsigned>(static_cast<std::size_t>(gr.count));
            zero(longest, sizeof(unsigned) * static_cast<std::size_t>(gr.count), s);
            boxes_kernel<<<blocks_of(members), BLOCK, 0, s>>>(cx.sc, members, cx.keys, gr.group, cx.w.f_piece, cx.w.f_n,
                                                              cx.w.f_voff, cx.w.corners, lo, hi, extent, normal,
                                                              longest);
            // The surfaces' pass: which members can share an edge with a fragment of another patch.
            int* candidate = nullptr;
            int sweep_n = members;
            if (mode == 1) {
                const int patches = cx.patches;
                const std::size_t np = static_cast<std::size_t>(patches);
                unsigned* plo = mem.take<unsigned>(3 * np);
                unsigned* phi = mem.take<unsigned>(3 * np);
                unsigned* pext = mem.take<unsigned>(np);
                int* pclass = mem.take<int>(np);
                dw::check(cudaMemsetAsync(plo, 0xff, 3 * np * sizeof(unsigned), s), "clear");
                zero(phi, 3 * np * sizeof(unsigned), s);
                zero(pext, np * sizeof(unsigned), s);
                patch_boxes_kernel<<<blocks_of(members), BLOCK, 0, s>>>(members, cx.keys, gr.group, lo, hi, extent, plo,
                                                                        phi, pext, pclass);
                std::uint64_t* pkeys = mem.take<std::uint64_t>(np);
                int* pvalues = mem.take<int>(np);
                std::uint64_t* pkeys_out = mem.take<std::uint64_t>(np);
                int* porder = mem.take<int>(np);
                patch_keys_kernel<<<blocks_of(patches), BLOCK, 0, s>>>(patches, pclass, plo, pkeys, pvalues);
                {
                    std::size_t bytes = 0;
                    cub::DeviceRadixSort::SortPairs(nullptr, bytes, pkeys, pkeys_out, pvalues, porder, patches, 0, 64,
                                                    s);
                    void* temp = mem.take<char>(bytes);
                    cub::DeviceRadixSort::SortPairs(temp, bytes, pkeys, pkeys_out, pvalues, porder, patches, 0, 64, s);
                    mem.give(temp);
                }
                mem.give(pkeys);
                mem.give(pvalues);
                mem.give(pkeys_out);
                int* class_end = mem.take<int>(static_cast<std::size_t>(gr.count) + 1);
                run_end_kernel<<<blocks_of(patches), BLOCK, 0, s>>>(patches, porder, pclass, class_end);
                PatchSweep ps{};
                ps.n = patches;
                ps.component_edge = cx.sc.num.component_edge;
                ps.order = porder;
                ps.pclass = pclass;
                ps.class_end = class_end;
                ps.class_longest = longest;
                ps.plo = plo;
                ps.phi = phi;
                ps.pext = pext;
                int* nb_count = mem.take<int>(np);
                int* nb_first = mem.take<int>(np + 1);
                int* nb_cursor = mem.take<int>(np);
                zero(nb_count, np * sizeof(int), s);
                zero(nb_cursor, np * sizeof(int), s);
                ps.count = nb_count;
                patch_pairs_kernel<false><<<blocks_of(patches), BLOCK, 0, s>>>(ps);
                scan(mem, nb_count, nb_first, patches, s);
                const int nb_total = value_of(nb_first + patches, s);
                int* nb_list = mem.take<int>(static_cast<std::size_t>(nb_total) + 1);
                ps.first = nb_first;
                ps.cursor = nb_cursor;
                ps.list = nb_list;
                patch_pairs_kernel<true><<<blocks_of(patches), BLOCK, 0, s>>>(ps);
                cx.tm->patch_pairs += nb_total / 2;
                candidate = mem.take<int>(static_cast<std::size_t>(members));
                unsigned long long* total = mem.take<unsigned long long>(1);
                zero(total, sizeof(unsigned long long), s);
                candidate_kernel<<<blocks_of(members), BLOCK, 0, s>>>(members, cx.keys, lo, hi, extent,
                                                                      ps.component_edge, plo, phi, pext, nb_first,
                                                                      nb_list, candidate, total);
                sweep_n = static_cast<int>(value_of(total, s));
                cx.tm->candidates += sweep_n;
                mem.give(total);
                mem.give(pclass);
                mem.give(porder);
                mem.give(class_end);
                mem.give(nb_count);
                mem.give(nb_cursor);
                cx.clock->lap("the surfaces: patch boxes and candidates");
                // The candidates in the order (patch, least corner along x, member), in records.
                std::uint64_t* skeys = mem.take<std::uint64_t>(static_cast<std::size_t>(members));
                int* svalues = mem.take<int>(static_cast<std::size_t>(members));
                std::uint64_t* skeys_out = mem.take<std::uint64_t>(static_cast<std::size_t>(members));
                int* order = mem.take<int>(static_cast<std::size_t>(members));
                patch_order_keys_kernel<<<blocks_of(members), BLOCK, 0, s>>>(members, cx.keys, lo, candidate, skeys,
                                                                             svalues);
                {
                    std::size_t bytes = 0;
                    cub::DeviceRadixSort::SortPairs(nullptr, bytes, skeys, skeys_out, svalues, order, members, 0, 64,
                                                    s);
                    void* temp = mem.take<char>(bytes);
                    cub::DeviceRadixSort::SortPairs(temp, bytes, skeys, skeys_out, svalues, order, members, 0, 64, s);
                    mem.give(temp);
                }
                mem.give(skeys);
                mem.give(svalues);
                mem.give(skeys_out);
                SweepRec* recs = mem.take<SweepRec>(static_cast<std::size_t>(std::max(sweep_n, 1)));
                int* pbeg = mem.take<int>(np);
                int* pend = mem.take<int>(np);
                zero(pbeg, np * sizeof(int), s);
                zero(pend, np * sizeof(int), s);
                if (sweep_n > 0) {
                    records_kernel<<<blocks_of(sweep_n), BLOCK, 0, s>>>(sweep_n, order, cx.keys, lo, hi, extent, recs,
                                                                        pbeg, pend);
                }
                cx.clock->lap("the surfaces: boxes and order");
                SurfaceSweep ss{};
                ss.n = sweep_n;
                ss.component_edge = cx.sc.num.component_edge;
                ss.cells = cx.sc.cells;
                ss.keys = cx.keys;
                ss.group = gr.group;
                ss.group_longest = longest;
                ss.order = order;
                ss.recs = recs;
                ss.normal = normal;
                ss.f_n = cx.w.f_n;
                ss.f_voff = cx.w.f_voff;
                ss.corners = cx.w.corners;
                ss.plo = plo;
                ss.phi = phi;
                ss.pext = pext;
                ss.nb_first = nb_first;
                ss.nb_list = nb_list;
                ss.pbeg = pbeg;
                ss.pend = pend;
                unsigned long long* counter = mem.take<unsigned long long>(1);
                long long capacity = std::max<long long>(4LL * members, 1 << 20);
                for (;;) {
                    int2* list = mem.take<int2>(static_cast<std::size_t>(capacity));
                    zero(counter, sizeof(unsigned long long), s);
                    ss.capacity = capacity;
                    ss.edges = list;
                    ss.count = counter;
                    if (sweep_n > 0) {
                        surface_sweep_kernel<<<blocks_of(sweep_n, HEAVY), HEAVY, 0, s>>>(ss);
                    }
                    dw::check(cudaGetLastError(), "the surfaces' sweep");
                    const long long count = static_cast<long long>(value_of(counter, s));
                    if (count <= capacity) {
                        for (const void* block :
                             {static_cast<const void*>(lo), static_cast<const void*>(hi),
                              static_cast<const void*>(extent), static_cast<const void*>(normal),
                              static_cast<const void*>(longest), static_cast<const void*>(order),
                              static_cast<const void*>(counter), static_cast<const void*>(recs),
                              static_cast<const void*>(pbeg), static_cast<const void*>(pend),
                              static_cast<const void*>(candidate), static_cast<const void*>(plo),
                              static_cast<const void*>(phi), static_cast<const void*>(pext),
                              static_cast<const void*>(nb_first), static_cast<const void*>(nb_list)}) {
                            mem.give(block);
                        }
                        return {list, count};
                    }
                    mem.give(list);
                    capacity = count + count / 4;
                }
            }
            std::uint64_t* skeys = mem.take<std::uint64_t>(static_cast<std::size_t>(members));
            int* svalues = mem.take<int>(static_cast<std::size_t>(members));
            std::uint64_t* skeys_out = mem.take<std::uint64_t>(static_cast<std::size_t>(members));
            int* order = mem.take<int>(static_cast<std::size_t>(members));
            sweep_keys_kernel<<<blocks_of(members), BLOCK, 0, s>>>(members, gr.group, lo, candidate, skeys, svalues);
            {
                std::size_t bytes = 0;
                cub::DeviceRadixSort::SortPairs(nullptr, bytes, skeys, skeys_out, svalues, order, members, 0, 64, s);
                void* temp = mem.take<char>(bytes);
                cub::DeviceRadixSort::SortPairs(temp, bytes, skeys, skeys_out, svalues, order, members, 0, 64, s);
                mem.give(temp);
            }
            mem.give(skeys);
            mem.give(svalues);
            mem.give(skeys_out);
            const int* group_end = gr.end;
            cx.clock->lap("the patches: boxes and order");
            Sweep sw{};
            sw.n = sweep_n;
            sw.mode = mode;
            sw.component_edge = cx.sc.num.component_edge;
            sw.cells = cx.sc.cells;
            sw.keys = cx.keys;
            sw.group = gr.group;
            sw.group_end = group_end;
            sw.group_longest = longest;
            sw.order = order;
            sw.lo = lo;
            sw.hi = hi;
            sw.extent = extent;
            sw.normal = normal;
            sw.f_n = cx.w.f_n;
            sw.f_voff = cx.w.f_voff;
            sw.corners = cx.w.corners;
            if (cx.stats && sweep_n > 0) {
                sw.edges = nullptr;
                SweepStats* d_stats = mem.take<SweepStats>(1);
                zero(d_stats, sizeof(SweepStats), s);
                sweep_stats_kernel<<<blocks_of(sweep_n), BLOCK, 0, s>>>(sw, d_stats);
                SweepStats h;
                dw::check(cudaMemcpyAsync(&h, d_stats, sizeof h, cudaMemcpyDeviceToHost, s), "copy the counts");
                dw::check(cudaStreamSynchronize(s), "wait for the counts");
                cx.tm->stats[mode] = h;
                cx.tm->have_stats = true;
                mem.give(d_stats);
            }
            unsigned long long* counter = mem.take<unsigned long long>(1);
            long long capacity = std::max<long long>(4LL * members, 1 << 20);
            int2* list = nullptr;
            for (;;) {
                list = mem.take<int2>(static_cast<std::size_t>(capacity));
                zero(counter, sizeof(unsigned long long), s);
                sw.capacity = capacity;
                sw.edges = list;
                sw.count = counter;
                if (sweep_n > 0) {
                    sweep_kernel<<<blocks_of(sweep_n, HEAVY), HEAVY, 0, s>>>(sw);
                }
                dw::check(cudaGetLastError(), "the sweep");
                const long long count = static_cast<long long>(value_of(counter, s));
                if (count <= capacity) {
                    mem.give(lo);
                    mem.give(hi);
                    mem.give(extent);
                    mem.give(normal);
                    mem.give(longest);
                    mem.give(order);
                    mem.give(counter);
                    return {list, count};
                }
                mem.give(list);
                capacity = count + count / 4;
            }
        }

        // The components of the graph of `domain` nodes, as the least node of each: parent[i] is that node.
        void components(Ctx& cx, const Edges& e, int* parent, int domain) {
            Memory& mem = *cx.mem;
            const cudaStream_t s = cx.s;
            int* changed = mem.take<int>(1);
            for (;;) {
                zero(changed, sizeof(int), s);
                if (e.count > 0) {
                    hook_kernel<<<blocks_of(e.count), BLOCK, 0, s>>>(e.list, e.count, parent, changed);
                }
                compress_kernel<<<blocks_of(domain), BLOCK, 0, s>>>(parent, domain);
                ++cx.tm->rounds;
                if (value_of(changed, s) == 0) {
                    break;
                }
            }
            mem.give(changed);
        }

    }  // namespace

    void make_patches(const Input& in, Product* out, Timings* times) {
        const auto wall0 = std::chrono::steady_clock::now();
        Timings spare;
        Timings& tm = times ? *times : spare;
        tm = Timings{};
        dw::kept_pool();
        dw::Stream owner;
        const cudaStream_t s = owner.stream;
        Memory mem(s);
        Clock clock(s, &tm);
        const int cells = static_cast<int>(in.cells.size());
        Product& P = *out;
        P = Product{};
        P.ok.assign(static_cast<std::size_t>(cells), 1);
        P.dropped.assign(static_cast<std::size_t>(cells), 0);
        P.fragment_first.assign(static_cast<std::size_t>(cells) + 1, 0);
        P.patch_first.assign(static_cast<std::size_t>(cells) + 1, 0);
        P.member_first.assign(static_cast<std::size_t>(cells) + 1, 0);
        if (cells == 0) {
            return;
        }

        // The scene up.
        Scene sc;
        sc.num = in.num;
        CellRec* d_cells = mem.take<CellRec>(in.cells.size());
        Plane* d_planes = mem.take<Plane>(in.planes.size());
        PieceRec* d_pieces = mem.take<PieceRec>(in.pieces.size());
        FaceRec* d_faces = mem.take<FaceRec>(in.faces.size());
        PolyRec* d_polys = mem.take<PolyRec>(in.polys.size());
        V2* d_pverts = mem.take<V2>(in.poly_vertices.size());
        up(d_cells, in.cells, s);
        up(d_planes, in.planes, s);
        up(d_pieces, in.pieces, s);
        up(d_faces, in.faces, s);
        up(d_polys, in.polys, s);
        up(d_pverts, in.poly_vertices, s);
        sc.cells = d_cells;
        sc.planes = d_planes;
        sc.pieces = d_pieces;
        sc.faces = d_faces;
        sc.polys = d_polys;
        sc.poly_vertices = d_pverts;

        // The work lists, by the host in the host's order: the pieces in no face (cell after cell), the pieces lying in
        // a face, their pairs with entry polygons.
        std::vector<int> nf_piece, nf_cell, if_piece, if_cell, if_pair_first{0},
            cell_nf_first(static_cast<std::size_t>(cells) + 1, 0),
            cell_pair_first(static_cast<std::size_t>(cells) + 1, 0);
        for (int c = 0; c < cells; ++c) {
            const CellRec& cr = in.cells[static_cast<std::size_t>(c)];
            cell_nf_first[static_cast<std::size_t>(c)] = static_cast<int>(nf_piece.size());
            cell_pair_first[static_cast<std::size_t>(c)] = if_pair_first.back();
            for (int j = 0; j < cr.piece_count; ++j) {
                const int pg = cr.piece_first + j;
                const PieceRec& pc = in.pieces[static_cast<std::size_t>(pg)];
                if (pc.face < 0) {
                    nf_piece.push_back(pg);
                    nf_cell.push_back(c);
                } else {
                    if_piece.push_back(pg);
                    if_cell.push_back(c);
                    if_pair_first.push_back(if_pair_first.back() +
                                            in.faces[static_cast<std::size_t>(cr.face_first + pc.face)].poly_count);
                }
            }
        }
        cell_nf_first[static_cast<std::size_t>(cells)] = static_cast<int>(nf_piece.size());
        cell_pair_first[static_cast<std::size_t>(cells)] = if_pair_first.back();
        const int nf_count = static_cast<int>(nf_piece.size());
        const int if_count = static_cast<int>(if_piece.size());
        const int pair_count = if_pair_first.back();
        tm.pairs = pair_count;

        Work w{};
        w.nf_count = nf_count;
        w.pair_count = pair_count;
        w.if_count = if_count;
        int* d_nf_piece = mem.take<int>(nf_piece.size());
        int* d_nf_cell = mem.take<int>(nf_cell.size());
        int* d_if_piece = mem.take<int>(if_piece.size());
        int* d_if_cell = mem.take<int>(if_cell.size());
        int* d_if_pair_first = mem.take<int>(if_pair_first.size());
        int* d_cell_nf_first = mem.take<int>(cell_nf_first.size());
        int* d_cell_pair_first = mem.take<int>(cell_pair_first.size());
        up(d_nf_piece, nf_piece, s);
        up(d_nf_cell, nf_cell, s);
        up(d_if_piece, if_piece, s);
        up(d_if_cell, if_cell, s);
        up(d_if_pair_first, if_pair_first, s);
        up(d_cell_nf_first, cell_nf_first, s);
        up(d_cell_pair_first, cell_pair_first, s);
        w.nf_piece = d_nf_piece;
        w.nf_cell = d_nf_cell;
        w.if_piece = d_if_piece;
        w.if_cell = d_if_cell;
        w.if_pair_first = d_if_pair_first;
        w.cell_nf_first = d_cell_nf_first;
        w.cell_pair_first = d_cell_pair_first;
        w.nf_nfrag = mem.take<int>(static_cast<std::size_t>(nf_count));
        w.nf_ncorner = mem.take<int>(static_cast<std::size_t>(nf_count));
        w.nf_ncross = mem.take<int>(static_cast<std::size_t>(nf_count));
        w.if_keep = mem.take<int>(static_cast<std::size_t>(pair_count));
        w.if_ncorner = mem.take<int>(static_cast<std::size_t>(pair_count));
        w.cell_over = mem.take<int>(static_cast<std::size_t>(cells));
        w.cell_dropped = mem.take<int>(static_cast<std::size_t>(cells));
        zero(w.cell_over, sizeof(int) * static_cast<std::size_t>(cells), s);
        zero(w.cell_dropped, sizeof(int) * static_cast<std::size_t>(cells), s);
        clock.lap("the scene up");

        // Count.
        if (nf_count > 0) {
            nonface_kernel<false><<<blocks_of(nf_count, HEAVY), HEAVY, 0, s>>>(sc, w);
        }
        if (pair_count > 0) {
            inface_kernel<false><<<blocks_of(pair_count), BLOCK, 0, s>>>(sc, w);
        }
        dw::check(cudaGetLastError(), "the counting kernels");
        clock.lap("count the fragments");
        int* nf_frag_first = mem.take<int>(static_cast<std::size_t>(nf_count) + 1);
        int* nf_corner_first = mem.take<int>(static_cast<std::size_t>(nf_count) + 1);
        int* nf_cross_first = mem.take<int>(static_cast<std::size_t>(nf_count) + 1);
        int* if_frag_first = mem.take<int>(static_cast<std::size_t>(pair_count) + 1);
        int* if_corner_first = mem.take<int>(static_cast<std::size_t>(pair_count) + 1);
        scan(mem, w.nf_nfrag, nf_frag_first, nf_count, s);
        scan(mem, w.nf_ncorner, nf_corner_first, nf_count, s);
        scan(mem, w.nf_ncross, nf_cross_first, nf_count, s);
        scan(mem, w.if_keep, if_frag_first, pair_count, s);
        scan(mem, w.if_ncorner, if_corner_first, pair_count, s);
        w.nf_frag_first = nf_frag_first;
        w.nf_corner_first = nf_corner_first;
        w.nf_cross_first = nf_cross_first;
        w.if_frag_first = if_frag_first;
        w.if_corner_first = if_corner_first;
        int* cell_count = mem.take<int>(static_cast<std::size_t>(cells));
        int* cell_frag_first = mem.take<int>(static_cast<std::size_t>(cells) + 1);
        cell_counts_kernel<<<blocks_of(cells), BLOCK, 0, s>>>(w, cells, cell_count);
        scan(mem, cell_count, cell_frag_first, cells, s);
        w.cell_frag_first = cell_frag_first;
        const int nf_fragments = value_of(nf_frag_first + nf_count, s);
        const int if_fragments = value_of(if_frag_first + pair_count, s);
        const int nf_corners = value_of(nf_corner_first + nf_count, s);
        const int if_corners = value_of(if_corner_first + pair_count, s);
        const int nf_cross_total = value_of(nf_cross_first + nf_count, s);
        const int fragments = value_of(cell_frag_first + cells, s);
        (void)nf_fragments;
        (void)if_fragments;
        w.nf_corners_total = nf_corners;
        tm.fragments = fragments;
        clock.lap("scan the counts");

        // Write.
        w.f_piece = mem.take<int>(static_cast<std::size_t>(fragments));
        w.f_entry = mem.take<int>(static_cast<std::size_t>(fragments));
        w.f_n = mem.take<int>(static_cast<std::size_t>(fragments));
        w.f_voff = mem.take<long long>(static_cast<std::size_t>(fragments));
        w.f_area = mem.take<float>(static_cast<std::size_t>(fragments));
        w.f_centroid = mem.take<V3>(static_cast<std::size_t>(fragments));
        w.f_signs = mem.take<std::uint64_t>(static_cast<std::size_t>(fragments));
        w.f_b0 = mem.take<std::uint64_t>(static_cast<std::size_t>(fragments));
        w.f_b1 = mem.take<std::uint64_t>(static_cast<std::size_t>(fragments));
        w.f_cell = mem.take<int>(static_cast<std::size_t>(fragments));
        const std::size_t corner_total = static_cast<std::size_t>(nf_corners) + static_cast<std::size_t>(if_corners);
        w.corners = mem.take<V3>(corner_total);
        w.st = mem.take<V2>(static_cast<std::size_t>(if_corners));
        w.crossing = mem.take<int>(static_cast<std::size_t>(nf_cross_total));
        if (nf_count > 0) {
            nonface_kernel<true><<<blocks_of(nf_count, HEAVY), HEAVY, 0, s>>>(sc, w);
        }
        if (pair_count > 0) {
            inface_kernel<true><<<blocks_of(pair_count), BLOCK, 0, s>>>(sc, w);
        }
        dw::check(cudaGetLastError(), "the writing kernels");
        clock.lap("write the fragments");

        // Which cells did not fit (the fragments of such a cell are not used).
        std::vector<int> over, dropped;
        down(&over, w.cell_over, static_cast<std::size_t>(cells), s);
        down(&dropped, w.cell_dropped, static_cast<std::size_t>(cells), s);
        dw::check(cudaStreamSynchronize(s), "wait");
        for (int c = 0; c < cells; ++c) {
            P.ok[static_cast<std::size_t>(c)] = over[static_cast<std::size_t>(c)] == 0 ? 1 : 0;
            P.dropped[static_cast<std::size_t>(c)] = dropped[static_cast<std::size_t>(c)];
        }

        // The fragments come down on a stream of their own while the patches and the surfaces are made: nothing the
        // later parts do changes them, and none of their blocks is given back. The copies are queued after the host has
        // queued the next kernels (touching their pages takes the host a while: the card goes on meanwhile).
        dw::Stream copy_owner;
        const cudaStream_t cs = copy_owner.stream;
        dw::Events marks(4);
        const auto hand_over = [&](int k) {
            dw::check(cudaEventRecord(marks[static_cast<std::size_t>(k)], s), "event");
            dw::check(cudaStreamWaitEvent(cs, marks[static_cast<std::size_t>(k)], 0), "event wait");
        };
        hand_over(0);

        // ---- the patches: the members of the groups ----
        const int member_slots = 2 * fragments;
        MKey* keys = mem.take<MKey>(static_cast<std::size_t>(member_slots));
        int* valid_scan = nullptr;
        if (fragments > 0) {
            member_keys_kernel<<<blocks_of(fragments), BLOCK, 0, s>>>(sc, fragments, w.f_cell, w.f_piece, w.f_entry,
                                                                      w.f_b0, w.f_b1, keys);
            MKey* sorted = mem.take<MKey>(static_cast<std::size_t>(member_slots));
            std::size_t bytes = 0;
            cub::DeviceMergeSort::SortKeysCopy(nullptr, bytes, keys, sorted, member_slots, GroupLess(), s);
            void* temp = mem.take<char>(bytes);
            cub::DeviceMergeSort::SortKeysCopy(temp, bytes, keys, sorted, member_slots, GroupLess(), s);
            mem.give(temp);
            mem.give(keys);
            keys = sorted;
            int* valid = mem.take<int>(static_cast<std::size_t>(member_slots));
            valid_scan = mem.take<int>(static_cast<std::size_t>(member_slots) + 1);
            valid_kernel<<<blocks_of(member_slots), BLOCK, 0, s>>>(keys, member_slots, valid);
            scan(mem, valid, valid_scan, member_slots, s);
            mem.give(valid);
        }

        // The fragments' copies, queued while the device sorts the members.
        down(&P.fragment_first, cell_frag_first, static_cast<std::size_t>(cells) + 1, cs);
        down(&P.f_piece, w.f_piece, static_cast<std::size_t>(fragments), cs);
        down(&P.f_entry, w.f_entry, static_cast<std::size_t>(fragments), cs);
        down(&P.f_n, w.f_n, static_cast<std::size_t>(fragments), cs);
        down(&P.f_voff, w.f_voff, static_cast<std::size_t>(fragments), cs);
        down(&P.f_area, w.f_area, static_cast<std::size_t>(fragments), cs);
        down(&P.f_centroid, w.f_centroid, static_cast<std::size_t>(fragments), cs);
        down(&P.f_signs, w.f_signs, static_cast<std::size_t>(fragments), cs);
        if (in.boxes) {
            down(&P.f_b0, w.f_b0, static_cast<std::size_t>(fragments), cs);
            down(&P.f_b1, w.f_b1, static_cast<std::size_t>(fragments), cs);
        }
        down(&P.corners, w.corners, corner_total, cs);
        P.st_first = nf_corners;
        down(&P.st, w.st, static_cast<std::size_t>(if_corners), cs);
        P.nf_piece = nf_piece;
        down(&P.nf_cross_first, nf_cross_first, static_cast<std::size_t>(nf_count) + 1, cs);
        down(&P.crossing, w.crossing, static_cast<std::size_t>(nf_cross_total), cs);
        dw::check(cudaEventRecord(marks[3], cs), "event");
        int members = 0;
        if (fragments > 0) {
            members = value_of(valid_scan + member_slots, s);
            mem.give(valid_scan);
        }
        tm.members = members;
        clock.lap("members: keys and sort");

        Ctx cx{&mem, s, &clock, &tm, sc, w, cells, members, keys, 0, std::getenv("BOLT_PATCH_STATS") != nullptr};
        int* cell_member_first = mem.take<int>(static_cast<std::size_t>(cells) + 1);
        cell_first_kernel<<<blocks_of(cells + 1), BLOCK, 0, s>>>(keys, members, cells, cell_member_first);

        int* patch_first = mem.take<int>(static_cast<std::size_t>(cells) + 1);
        int patches = 0;
        int* member_patch_global = mem.take<int>(static_cast<std::size_t>(members) + 1);
        int* member_patch_local = mem.take<int>(static_cast<std::size_t>(members) + 1);
        int* f_patch = mem.take<int>(2 * static_cast<std::size_t>(fragments) + 1);
        signed char* patch_side = nullptr;
        if (members > 0) {
            fill_kernel<<<blocks_of(2 * static_cast<long long>(fragments)), BLOCK, 0, s>>>(f_patch, 2 * fragments, -1);
            Groups g1 = make_groups(cx, false);
            int* parent = mem.take<int>(static_cast<std::size_t>(members));
            iota_kernel<<<blocks_of(members), BLOCK, 0, s>>>(parent, members);
            Edges e1 = sweep(cx, 0, g1);
            clock.lap("the patches: sweep");
            tm.edges += e1.count;
            components(cx, e1, parent, members);
            clock.lap("the patches: components");
            mem.give(e1.list);
            mem.give(g1.group);
            mem.give(g1.end);
            // The patches: a head is the member the others of its patch point to; the heads in order are the patches,
            // cell after cell.
            int* head = mem.take<int>(static_cast<std::size_t>(members));
            int* pid = mem.take<int>(static_cast<std::size_t>(members) + 1);
            head_kernel<<<blocks_of(members), BLOCK, 0, s>>>(parent, members, head);
            scan(mem, head, pid, members, s);
            patches = value_of(pid + members, s);
            mem.give(head);
            gather_kernel<<<blocks_of(cells + 1), BLOCK, 0, s>>>(pid, cell_member_first, cells + 1, patch_first);
            patch_side = mem.take<signed char>(static_cast<std::size_t>(patches) + 1);
            member_patch_kernel<<<blocks_of(members), BLOCK, 0, s>>>(
                members, keys, parent, pid, patch_first, member_patch_global, member_patch_local, f_patch, patch_side);
            mem.give(pid);
            mem.give(parent);
        } else {
            zero(patch_first, sizeof(int) * (static_cast<std::size_t>(cells) + 1), s);
        }
        clock.lap("the patches: heads and numbers");

        // What the host lists of the members: before the keys are sorted again.
        int* m_fragment = mem.take<int>(static_cast<std::size_t>(members) + 1);
        signed char* m_side = mem.take<signed char>(static_cast<std::size_t>(members) + 1);
        if (members > 0) {
            member_lists_kernel<<<blocks_of(members), BLOCK, 0, s>>>(keys, members, m_fragment, m_side);
        }
        // The patches come down too, while the surfaces are made.
        hand_over(1);
        down(&P.f_patch, f_patch, 2 * static_cast<std::size_t>(fragments), cs);
        down(&P.patch_first, patch_first, static_cast<std::size_t>(cells) + 1, cs);
        down(&P.patch_side, patch_side, static_cast<std::size_t>(patches), cs);
        down(&P.member_first, cell_member_first, static_cast<std::size_t>(cells) + 1, cs);
        down(&P.member_fragment, m_fragment, static_cast<std::size_t>(members), cs);
        down(&P.member_side, m_side, static_cast<std::size_t>(members), cs);
        down(&P.member_patch, member_patch_local, static_cast<std::size_t>(members), cs);

        // ---- the connected surfaces and the graph of the patches: the members by class ----
        int* surface = mem.take<int>(static_cast<std::size_t>(patches) + 1);
        int2* adjacent_list = nullptr;
        long long adjacent_count = 0;
        if (members > 0) {
            MKey* by_class = mem.take<MKey>(static_cast<std::size_t>(members));
            class_keys_kernel<<<blocks_of(members), BLOCK, 0, s>>>(sc, members, keys, w.f_cell, w.f_piece,
                                                                   member_patch_global, by_class);
            MKey* sorted = mem.take<MKey>(static_cast<std::size_t>(members));
            std::size_t bytes = 0;
            cub::DeviceMergeSort::SortKeysCopy(nullptr, bytes, by_class, sorted, members, ClassLess(), s);
            void* temp = mem.take<char>(bytes);
            cub::DeviceMergeSort::SortKeysCopy(temp, bytes, by_class, sorted, members, ClassLess(), s);
            mem.give(temp);
            mem.give(by_class);
            mem.give(keys);
            cx.keys = sorted;
            keys = sorted;
            clock.lap("the surfaces: keys and sort");
            Groups g2 = make_groups(cx, true);
            cx.patches = patches;
            Edges e2 = sweep(cx, 1, g2);
            clock.lap("the surfaces: sweep");
            tm.edges += e2.count;
            int* parent2 = mem.take<int>(static_cast<std::size_t>(patches));
            iota_kernel<<<blocks_of(patches), BLOCK, 0, s>>>(parent2, patches);
            components(cx, e2, parent2, patches);
            clock.lap("the surfaces: components");
            int* patch_cell = mem.take<int>(static_cast<std::size_t>(patches));
            patch_cell_kernel<<<blocks_of(patches), BLOCK, 0, s>>>(patches, cells, patch_first, patch_cell);
            surface_kernel<<<blocks_of(patches), BLOCK, 0, s>>>(parent2, patches, patch_cell, patch_first, surface);
            adjacent_list = e2.list;
            adjacent_count = e2.count;
            clock.lap("the surfaces: roots");
        }

        // ---- down: what is left (the rest came while the device went on) ----
        HostVec<std::uint64_t> pair_keys;
        if (adjacent_count > 0) {
            // The graph of the patches: the pairs once each (the edges repeat a pair for every pair of fragments), by
            // the device.
            std::uint64_t* keys_in = mem.take<std::uint64_t>(static_cast<std::size_t>(adjacent_count));
            std::uint64_t* keys_sorted = mem.take<std::uint64_t>(static_cast<std::size_t>(adjacent_count));
            std::uint64_t* keys_unique = mem.take<std::uint64_t>(static_cast<std::size_t>(adjacent_count));
            int* selected = mem.take<int>(1);
            pair_keys_kernel<<<blocks_of(adjacent_count), BLOCK, 0, s>>>(adjacent_list, adjacent_count, keys_in);
            std::size_t bytes = 0;
            cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys_in, keys_sorted, static_cast<int>(adjacent_count), 0,
                                           64, s);
            void* temp = mem.take<char>(bytes);
            cub::DeviceRadixSort::SortKeys(temp, bytes, keys_in, keys_sorted, static_cast<int>(adjacent_count), 0, 64,
                                           s);
            mem.give(temp);
            std::size_t bytes2 = 0;
            cub::DeviceSelect::Unique(nullptr, bytes2, keys_sorted, keys_unique, selected,
                                      static_cast<int>(adjacent_count), s);
            void* temp2 = mem.take<char>(bytes2);
            cub::DeviceSelect::Unique(temp2, bytes2, keys_sorted, keys_unique, selected,
                                      static_cast<int>(adjacent_count), s);
            mem.give(temp2);
            const int unique = value_of(selected, s);
            tm.pairs_unique = unique;
            clock.lap("the patch graph: pairs once");
            down(&pair_keys, keys_unique, static_cast<std::size_t>(unique), s);
        }
        down(&P.surface, surface, static_cast<std::size_t>(patches), s);
        dw::check(cudaEventRecord(marks[2], s), "event");
        {
            const auto t_wait = std::chrono::steady_clock::now();
            dw::check(cudaStreamSynchronize(cs), "the product down");
            dw::check(cudaStreamSynchronize(s), "the product down");
            tm.parts.push_back(
                {"the copies: host waits",
                 std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_wait).count()});
        }
        // The crossing lists by piece of all cells: where a piece's list starts (the end is the next start).
        P.crossing_first.assign(in.pieces.size() + 1, 0);
        {
            std::size_t item = 0;
            for (std::size_t pg = 0; pg < in.pieces.size(); ++pg) {
                const bool listed = item < nf_piece.size() && nf_piece[item] == static_cast<int>(pg);
                P.crossing_first[pg] = listed ? P.nf_cross_first[item] : -1;
                item += listed ? 1 : 0;
            }
            int next = nf_cross_total;
            for (std::size_t pg = in.pieces.size(); pg-- > 0;) {
                if (P.crossing_first[pg] < 0) {
                    P.crossing_first[pg] = next;
                } else {
                    next = P.crossing_first[pg];
                }
            }
            P.crossing_first[in.pieces.size()] = nf_cross_total;
        }
        P.adjacent_keys = std::move(pair_keys);
        clock.lap("the product down");
        tm.peak_bytes = mem.peak();
        tm.wall_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - wall0).count();
        // The lists of the members are by cell in P.member_first (the members of cell c are member_first[c] ..
        // member_first[c + 1]).
    }

}  // namespace bolt::formula_device
