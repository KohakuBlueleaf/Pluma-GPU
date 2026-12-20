// The components as pieces: their polygons in geometry's canonical form as each side sees them, the pieces of both
// sides numbered in the order of the faces, their parts, their grid cells and the centroids' key.
#include "../device_memory.hpp"
#include "piece_geometry.cuh"

namespace bolt::device_pieces {

    namespace {

        __device__ __forceinline__ Real canonical_key(V2 p) {
            return p.x + Real(0.6180339887498949f) * p.y;
        }
        // The sums centroid_key divides.
        __device__ void centroid_sums(const V2* p, int n, Real* total, Real* moment) {
            *total = *moment = 0;
            for (int i = 1; i + 1 < n; ++i) {
                const Real a = Real(0.5f) * cross(p[i] - p[0], p[i + 1] - p[0]);
                *total += a;
                *moment += a * canonical_key(Real(1.0f / 3.0f) * (p[0] + p[i] + p[i + 1]));
            }
        }
        // The polygon from its corner of least key, to `to`.
        __device__ void write_from_least(const V2* p, int n, V2* to) {
            int first = 0;
            for (int i = 1; i < n; ++i) {
                first = canonical_key(p[i]) < canonical_key(p[first]) ? i : first;
            }
            for (int i = 0; i < n; ++i) {
                to[i] = p[(first + i) % n];
            }
        }
        // geometry's canonical of one polygon (but its first corner), into `p`: its corners, 0 where it is left out.
        __device__ int canonical(const PieceArrays& a, const V2* raw, int raw_n, Real drop_below, V2* p) {
            const Real original = magnitude(signed_area(raw, raw_n));
            if (!(original > 0) || original < drop_below) {
                return 0;
            }
            for (int i = 0; i < raw_n; ++i) {
                p[i] = raw[i];
            }
            int n = tidy(p, raw_n, a.polygon_vertex_merge);
            n = n > 0 ? tidy(p, n, a.canonical_vertex_merge) : 0;
            if (signed_area(p, n) < 0) {
                turned(p, n);
            }
            for (int i = 0; i < n && n >= 3;) {
                const V2 u = p[(i + n - 1) % n], v = p[i], d = p[(i + 1) % n] - u;
                const Real base = sqrtf(dot(d, d));
                const Real distance = base > 0 ? magnitude(cross(d, v - u)) / base : sqrtf(dot(v - u, v - u));
                V2 lo, hi;
                bounds(p, n, lo, hi);
                if (distance <= a.canonical_collinear * most(hi.x - lo.x, hi.y - lo.y)) {
                    for (int l = i + 1; l < n; ++l) {
                        p[l - 1] = p[l];
                    }
                    --n;
                    i = 0;
                } else {
                    ++i;
                }
            }
            const Real retained = signed_area(p, n);
            if (!(retained > 0) || retained < drop_below || magnitude(retained - original) > drop_below) {
                n = 0;
                for (int i = 0; i < raw_n; ++i) {
                    if (n == 0 || p[n - 1].x != raw[i].x || p[n - 1].y != raw[i].y) {
                        p[n++] = raw[i];
                    }
                }
                if (n > 1 && p[0].x == p[n - 1].x && p[0].y == p[n - 1].y) {
                    --n;
                }
                if (signed_area(p, n) < 0) {
                    turned(p, n);
                }
                n = signed_area(p, n) > 0 ? n : 0;
            }
            return n;
        }

        __global__ void side_polygons_kernel(PieceArrays a, int count, SidePolygon* polygons, unsigned long long* keys,
                                             int* ids) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= count) {
                return;
            }
            const Fragment f = a.fragments[i];
            for (int side = 0; side < 2; ++side) {
                keys[i + side * count] = ~0ULL;
                ids[i + side * count] = i + side * count;
            }
            if (f.n == 0 || f.root < 0) {
                return;
            }
            const PartIn& part = a.parts[a.items[a.work[f.item]].part];
            V2 p[ROOM];
            const int n = canonical(a, a.corners + f.at, f.n, a.piece_polygon_sliver * a.fragments[f.root].area, p);
            for (int side = 0; side < (part.b < 0 ? 1 : 2); ++side) {
                SidePolygon o{n, f.at, 0, 0, 0};
                if (side == 1 && n > 0) {
                    // The same polygon as the other side sees it.
                    for (int k = 0; k < n; ++k) {
                        p[k] = coords(a.faces[part.b], point(a.faces[part.a], p[k]));
                    }
                    if (signed_area(p, n) < 0) {
                        turned(p, n);
                    }
                    o.at = atomicAdd(&a.count->corners, n);
                    if (o.at + n > a.corner_room) {
                        refuse(a, FULL_CORNERS);
                        return;
                    }
                }
                // A polygon left out keeps a place, the last of its piece.
                unsigned place = 0xFFFFFFFFu;
                if (n > 0) {
                    write_from_least(p, n, a.corners + o.at);
                    o.area = signed_area(a.corners + o.at, n);
                    centroid_sums(a.corners + o.at, n, &o.total, &o.moment);
                    place = ordered(o.total != 0 ? o.moment / o.total : canonical_key(a.corners[o.at]));
                }
                polygons[i + side * count] = o;
                keys[i + side * count] =
                    (static_cast<unsigned long long>(2 * static_cast<unsigned>(f.root) + side) << 32) | place;
            }
        }

        // A thread a piece of a side: the first of its polygons in the order adds the rest.
        __global__ void find_pieces_kernel(PieceArrays a, const unsigned long long* keys, const int* order, int count,
                                           const SidePolygon* polygons, FoundPiece* found,
                                           unsigned long long* piece_keys, int* piece_ids, int* where,
                                           Dropped* dropped) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= count || keys[i] == ~0ULL) {
                return;
            }
            const unsigned own = static_cast<unsigned>(keys[i] >> 32);
            if (i > 0 && static_cast<unsigned>(keys[i - 1] >> 32) == own) {
                return;
            }
            const int root = static_cast<int>(own / 2), side = static_cast<int>(own % 2);
            const Fragment& f = a.fragments[root];
            if (!(f.area > 0)) {
                return;
            }
            const Item& item = a.items[a.work[f.item]];
            const PartIn& part = a.parts[item.part];
            FoundPiece o{i, 0, 0, root, side, a.work[f.item], 0};
            Real total = 0, moment = 0;
            for (int k = i; k < count && static_cast<unsigned>(keys[k] >> 32) == own; ++k) {
                const SidePolygon& p = polygons[order[k]];
                if (p.n > 0) {
                    ++o.polygons;
                    o.corners += p.n;
                    o.area += p.area;
                    total += p.total;
                    moment += p.moment;
                }
            }
            const PlaneFace& face = a.faces[side == 0 ? part.a : part.b];
            const int iu = side == 0 ? item.iu : item.ou, iv = side == 0 ? item.iv : item.ov;
            const unsigned cell = (side == 0 ? part.base_a : part.base_b) + static_cast<unsigned>(iu + face.nu * iv);
            const Real world = f.area * part.scale_a;
            if (world < item.floor || o.polygons == 0) {
                dropped[atomicAdd(&a.count->dropped, 1)] = {item.part, side, iu, iv, cell, world};
                return;
            }
            o.area *= part.scale_a;
            const int at = atomicAdd(&a.count->pieces, 1);
            atomicAdd(&a.count->polygons, o.polygons);
            atomicAdd(&a.count->piece_corners, o.corners);
            found[at] = o;
            where[own] = at;
            piece_ids[at] = at;
            piece_keys[at] = (static_cast<unsigned long long>(cell) << 32) | ordered(moment / total);
        }

        __global__ void count_pieces_kernel(const FoundPiece* found, const int* order, int count, int* rank,
                                            int* polygons, int* corners) {
            const int p = blockIdx.x * THREADS + threadIdx.x;
            if (p < count) {
                rank[order[p]] = p;
                polygons[p] = found[order[p]].polygons;
                corners[p] = found[order[p]].corners;
            }
        }

        __global__ void write_pieces_kernel(PieceArrays a, const FoundPiece* found, const int* order, int count,
                                            const int* rank, const int* where, const int* sorted_polygons,
                                            const SidePolygon* polygons, const int* corner_place, PieceOut out) {
            const int p = blockIdx.x * THREADS + threadIdx.x;
            if (p >= count) {
                return;
            }
            const FoundPiece& f = found[order[p]];
            const Item& item = a.items[f.item];
            const PartIn& part = a.parts[item.part];
            out.face[p] = f.side == 0 ? part.a : part.b;
            out.part[p] = item.part;
            out.iu[p] = f.side == 0 ? item.iu : item.ou;
            out.iv[p] = f.side == 0 ? item.iv : item.ov;
            out.twin[p] = part.b < 0 ? -1 : rank[where[2 * static_cast<unsigned>(f.root) + 1 - f.side]];
            out.area[p] = f.side == 0 ? f.area : found[where[2 * static_cast<unsigned>(f.root)]].area;
            int at = corner_place[p];
            for (int k = 0; k < f.polygons; ++k) {
                const SidePolygon& poly = polygons[sorted_polygons[f.first + k]];
                out.corner_first[out.polygon_first[p] + k] = at;
                for (int c = 0; c < poly.n; ++c) {
                    out.corners[at + c] = a.corners[poly.at + c];
                }
                at += poly.n;
            }
            if (p == count - 1) {
                out.corner_first[out.polygon_first[p] + f.polygons] = at;
            }
        }

    }  // namespace

    void side_polygons(const PieceArrays& a, int count, SidePolygon* polygons, unsigned long long* keys, int* ids,
                       cudaStream_t s) {
        side_polygons_kernel<<<blocks(count), THREADS, 0, s>>>(a, count, polygons, keys, ids);
    }
    void find_pieces(const PieceArrays& a, const unsigned long long* keys, const int* order, int count,
                     const SidePolygon* polygons, FoundPiece* found, unsigned long long* piece_keys, int* piece_ids,
                     int* where, Dropped* dropped, cudaStream_t s) {
        find_pieces_kernel<<<blocks(count), THREADS, 0, s>>>(a, keys, order, count, polygons, found, piece_keys,
                                                             piece_ids, where, dropped);
    }
    void count_pieces(const FoundPiece* found, const int* order, int count, int* rank, int* polygons, int* corners,
                      cudaStream_t s) {
        count_pieces_kernel<<<blocks(count), THREADS, 0, s>>>(found, order, count, rank, polygons, corners);
    }
    void write_pieces(const PieceArrays& a, const FoundPiece* found, const int* order, int count, const int* rank,
                      const int* where, const int* sorted_polygons, const SidePolygon* polygons,
                      const int* corner_place, const PieceOut& out, cudaStream_t s) {
        write_pieces_kernel<<<blocks(count), THREADS, 0, s>>>(a, found, order, count, rank, where, sorted_polygons,
                                                              polygons, corner_place, out);
    }

}  // namespace bolt::device_pieces
