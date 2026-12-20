#include "bolt/unified/scope_budget.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
// The device form of a batch of answers (unified/answer_batch.hpp): the tables uploaded once, one thread a line,
// the same function as the host reference (answer_kernel.hpp), built with -fmad=false.
#include <cuda_runtime.h>
#include "bolt/unified/kept_arena.cuh"
#include <cstring>
#include <future>
#include <cstdlib>
#include <stdexcept>

#include <cstdio>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "bolt/unified/answer_batch.hpp"
#include "bolt/unified/answer_kernel.hpp"
#include "answer_law.cuh"

namespace bolt {
    static double g_part_surfaces_ms, g_part_index_ms, g_part_laws_ms;
    static double part_now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    namespace {

        bool ok(cudaError_t e, const char* what, std::string* error) {
            if (e == cudaSuccess) {
                return true;
            }
            if (error != nullptr) {
                *error = std::string(what) + ": " + cudaGetErrorString(e);
            }
            return false;
        }

        // A device copy of a vector (null for an empty one).
        template <class T>
        bool upload(const std::vector<T>& v, T** out, std::vector<void*>* owned, std::string* error) {
            *out = nullptr;
            if (v.empty()) {
                return true;
            }
            void* p = nullptr;
            if (!ok(cudaMalloc(&p, v.size() * sizeof(T)), "cudaMalloc", error)) {
                return false;
            }
            owned->push_back(p);
            *out = static_cast<T*>(p);
            return ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy", error);
        }

        template <class T> bool alloc(std::size_t n, T** out, std::vector<void*>* owned, std::string* error) {
            void* p = nullptr;
            if (!ok(cudaMalloc(&p, (n > 0 ? n : 1) * sizeof(T)), "cudaMalloc", error)) {
                return false;
            }
            owned->push_back(p);
            *out = static_cast<T*>(p);
            return true;
        }

        template <class T> bool down(std::vector<T>* host, const T* dev, std::string* error) {
            if (host->empty()) {
                return true;
            }
            return ok(cudaMemcpy(host->data(), dev, host->size() * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy",
                      error);
        }

        __global__ void answer_kernel_run(answer_kernel::View v, answer_kernel::In in, answer_kernel::Out out, int n) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                answer_kernel::answer_one(v, in, out, i);
            }
        }

    }  // namespace

}  // namespace bolt

#include "answer_surface.cuh"

namespace bolt {

    struct DeviceAnswerTables {
        answer_kernel::View view;
        bool with_surface = false;
        std::shared_ptr<void> arena;
        std::vector<void*> owned;
        ~DeviceAnswerTables() {
            for (void* p : owned) {
                cudaFree(p);
            }
        }
    };

    answer_kernel::View answer_device_view(const DeviceAnswerTables& tables) {
        return tables.view;
    }

    bool answer_device_built() {
        return true;
    }

    // The locator's derived tables: each polygon edge's length, and each grid cell's
    // sub-cells. A cell whose candidate pieces hold P polygons gets s x s sub-cells,
    // s = ceil(sqrt(P / 32)), so a sub-cell lists about a warp of polygons; a polygon
    // stays in a sub-cell unless its margin is below the settle margin over all of it,
    // where it can make its piece neither closed, half-open nor the settled nearest.
    struct LocateIndex {
        std::vector<Real> lengths;
        std::vector<int> side, first, cell_first, polys;
        std::vector<answer_kernel::LocatePiece> pieces;
        std::vector<AnswerTables::EntryList> sorted_entries;
        int split = 0;
        long long cell_vertices = 0, sub_vertices = 0;  // the largest scan of a split cell, of a sub-cell
        // Of the sub-cells: how many; the worst one's pieces, polygons, pieces closed all over it
        // (a polygon's margin at least the settle margin at its four corners) and pieces that can be
        // closed in it; and the sub-cells with one closable piece that is closed all over them.
        long long subs = 0, single = 0, single_vertices = 0, all_vertices = 0;
        int worst_pieces = 0, worst_polys = 0, worst_covering = 0, worst_closable = 0;
    };

    namespace {
        // Whether some point of the rectangle [lo, hi] has every edge's signed distance
        // orient(a, b, p) / |b - a| at least -reach: the rectangle clipped by each edge's half-plane.
        bool reaches(const Vec2* poly, const Real* lengths, int n, Vec2 lo, Vec2 hi, Real reach) {
            Vec2 a_[64], b_[64];
            Vec2* in = a_;
            Vec2* out = b_;
            int m = 4;
            in[0] = {lo.x, lo.y};
            in[1] = {hi.x, lo.y};
            in[2] = {hi.x, hi.y};
            in[3] = {lo.x, hi.y};
            for (int i = 0; i < n && m > 0; ++i) {
                if (lengths[i] == 0.0) {
                    continue;
                }
                const Vec2 a = poly[i], b = poly[(i + 1) % n];
                const Real ex = b.x - a.x, ey = b.y - a.y, floor = -reach * lengths[i];
                const auto f = [&](Vec2 p) { return ex * (p.y - a.y) - ey * (p.x - a.x) - floor; };
                int k = 0;
                for (int j = 0; j < m && k + 2 <= 64; ++j) {
                    const Vec2 p = in[j], q = in[(j + 1) % m];
                    const Real fp = f(p), fq = f(q);
                    if (fp >= 0.0) {
                        out[k++] = p;
                    }
                    if ((fp >= 0.0) != (fq >= 0.0)) {
                        const Real t = fp / (fp - fq);
                        out[k++] = {p.x + t * (q.x - p.x), p.y + t * (q.y - p.y)};
                    }
                }
                m = k;
                std::swap(in, out);
            }
            return m > 0;
        }

        // The bounding box of a convex polygon's region {margin >= -r}: its edges' lines moved
        // out by r meet at the offset vertices. False when the polygon is not a proper
        // counter-clockwise convex polygon (the caller then takes the whole cell).
        bool reach_box(const Vec2* poly, const Real* lengths, int n, Real r, Vec2* lo, Vec2* hi) {
            int edge[64], m = 0;
            for (int i = 0; i < n && m < 64; ++i) {
                if (lengths[i] > 0) {
                    edge[m++] = i;
                }
            }
            if (m < 3 || m != n) {
                return false;
            }
            constexpr Real big = std::numeric_limits<Real>::infinity();
            *lo = {big, big};
            *hi = {-big, -big};
            for (int k = 0; k < m; ++k) {
                const int i = edge[(k + m - 1) % m], j = edge[k];
                const Vec2 a0 = poly[i], a1 = poly[(i + 1) % n], b0 = poly[j], b1 = poly[(j + 1) % n];
                const Vec2 e{a1.x - a0.x, a1.y - a0.y}, f{b1.x - b0.x, b1.y - b0.y};
                // The inside is left of an edge; the line moved r to its right: a0 + r (e.y, -e.x) / |e|.
                const Vec2 p{a0.x + r * e.y / lengths[i], a0.y - r * e.x / lengths[i]};
                const Vec2 q{b0.x + r * f.y / lengths[j], b0.y - r * f.x / lengths[j]};
                const Real den = e.x * f.y - e.y * f.x;
                if (!(den > 0)) {
                    return false;  // not strictly convex counter-clockwise here
                }
                const Real u = ((q.x - p.x) * f.y - (q.y - p.y) * f.x) / den;
                const Vec2 v{p.x + u * e.x, p.y + u * e.y};
                lo->x = std::min(lo->x, v.x), lo->y = std::min(lo->y, v.y);
                hi->x = std::max(hi->x, v.x), hi->y = std::max(hi->y, v.y);
            }
            return true;
        }

        // One grid cell as side x side sub-cells. A sub-cell lists, in the cell's order,
        // the polygons whose margin can reach -2 settle in it (grown by one settle). When
        // one piece covers it (a polygon with margin >= settle at its corners: margin is
        // concave) and no other can reach -settle, only the covering polygon is listed: the
        // locate finds that piece closed and the only one, the serial loop's answer.
        void build_owner_cell(const AnswerTables& t, LocateIndex& x, const AnswerTables::Face& fc, int cell, int iu,
                              int iv, int side, Real settle) {
            const Real du = (fc.hi.x - fc.lo.x) / Real(fc.nu), dv = (fc.hi.y - fc.lo.y) / Real(fc.nv);
            const Real x0 = fc.lo.x + du * Real(iu), y0 = fc.lo.y + dv * Real(iv);
            const auto sub_lo = [&](int su, int sv) {
                return Vec2{x0 + du * (Real(su) / Real(side)) - settle, y0 + dv * (Real(sv) / Real(side)) - settle};
            };
            const auto sub_hi = [&](int su, int sv) {
                return Vec2{x0 + du * (Real(su + 1) / Real(side)) + settle,
                            y0 + dv * (Real(sv + 1) / Real(side)) + settle};
            };
            struct Item {
                int k, q;
            };
            std::vector<std::vector<Item>> items(size_t(side) * side);
            const int k0 = t.cell_first[size_t(cell)], k1 = t.cell_first[size_t(cell) + 1];
            long long cell_n = 0;
            for (int k = k0; k < k1; ++k) {
                const int pid = t.cell_pieces[size_t(k)];
                for (int q = t.entry_poly_first[size_t(pid)]; q < t.entry_poly_first[size_t(pid) + 1]; ++q) {
                    const int v0 = t.poly_vertex_first[size_t(q)];
                    const int n = t.poly_vertex_first[size_t(q) + 1] - v0;
                    cell_n += n;
                    int a0 = 0, a1 = side - 1, b0 = 0, b1 = side - 1;
                    Vec2 lo, hi;
                    if (reach_box(t.vertices.data() + v0, x.lengths.data() + v0, n, 2 * settle, &lo, &hi)) {
                        const auto index = [&](Real c, Real origin, Real width) {
                            return int(std::floor((c - origin) / width * Real(side)));
                        };
                        a0 = std::max(0, index(lo.x - settle, x0, du) - 1);
                        a1 = std::min(side - 1, index(hi.x + settle, x0, du) + 1);
                        b0 = std::max(0, index(lo.y - settle, y0, dv) - 1);
                        b1 = std::min(side - 1, index(hi.y + settle, y0, dv) + 1);
                    }
                    for (int sv = b0; sv <= b1; ++sv) {
                        for (int su = a0; su <= a1; ++su) {
                            if (reaches(t.vertices.data() + v0, x.lengths.data() + v0, n, sub_lo(su, sv),
                                        sub_hi(su, sv), 2 * settle)) {
                                items[size_t(su + side * sv)].push_back({k, q});
                            }
                        }
                    }
                }
            }
            x.cell_vertices = std::max(x.cell_vertices, cell_n);
            x.side[size_t(cell)] = side;
            x.first[size_t(cell)] = int(x.cell_first.size()) - 1;
            for (int sv = 0; sv < side; ++sv) {
                for (int su = 0; su < side; ++su) {
                    const auto& list = items[size_t(su + side * sv)];
                    const Vec2 lo = sub_lo(su, sv), hi = sub_hi(su, sv);
                    const Vec2 corner[4] = {lo, {hi.x, lo.y}, hi, {lo.x, hi.y}};
                    int closable = 0, covering_q = -1, covering_k = -1, last_k = -1;
                    bool closes = false;
                    for (const Item& it : list) {
                        if (it.k != last_k) {
                            closable += closes;
                            closes = false;
                            last_k = it.k;
                        }
                        const int v0 = t.poly_vertex_first[size_t(it.q)];
                        const int n = t.poly_vertex_first[size_t(it.q) + 1] - v0;
                        closes = closes || reaches(t.vertices.data() + v0, x.lengths.data() + v0, n, lo, hi, settle);
                        bool all = n >= 3;
                        for (const Vec2 c : corner) {
                            all = all && answer_kernel::inside_margin(t.vertices.data() + v0, x.lengths.data() + v0, n,
                                                                      c) >= settle;
                        }
                        if (all && covering_q < 0) {
                            covering_q = it.q, covering_k = it.k;
                        }
                    }
                    closable += closes;
                    ++x.subs;
                    long long n_scan = 0;
                    if (closable == 1 && covering_q >= 0) {
                        ++x.single;
                        const int start = int(x.polys.size());
                        x.polys.push_back(covering_q);
                        x.pieces.push_back({t.cell_pieces[size_t(covering_k)], start, 1});
                        n_scan = t.poly_vertex_first[size_t(covering_q) + 1] - t.poly_vertex_first[size_t(covering_q)];
                    } else {
                        int k = -1;
                        for (const Item& it : list) {
                            if (it.k != k) {
                                k = it.k;
                                x.pieces.push_back({t.cell_pieces[size_t(k)], int(x.polys.size()), 0});
                            }
                            x.polys.push_back(it.q);
                            ++x.pieces.back().count;
                            n_scan += t.poly_vertex_first[size_t(it.q) + 1] - t.poly_vertex_first[size_t(it.q)];
                        }
                    }
                    x.all_vertices += n_scan;
                    x.sub_vertices = std::max(x.sub_vertices, n_scan);
                    x.cell_first.push_back(int(x.pieces.size()));
                }
            }
        }

        void build_locate_index(const AnswerTables& t, LocateIndex& x) {
            static const bool sort_entries = [] {
                const char* flag = std::getenv("BOLT_KEPT_PATCH_ENTRY_INDEX");
                return flag && *flag == '1';
            }();
            if (sort_entries) {
                x.sorted_entries = t.entry_lists;
                for (const auto& piece : t.pieces) {
                    if (piece.entries_count > 1) {
                        auto first = x.sorted_entries.begin() + piece.entries_first;
                        std::stable_sort(first, first + piece.entries_count,
                                         [](const auto& a, const auto& b) { return a.entry < b.entry; });
                    }
                }
            }
            x.lengths.resize(t.vertices.size());
            for (size_t q = 0; q + 1 < t.poly_vertex_first.size(); ++q) {
                const int first = t.poly_vertex_first[q], end = t.poly_vertex_first[q + 1];
                for (int i = first; i < end; ++i) {
                    const Vec2 a = t.vertices[size_t(i)], b = t.vertices[size_t(i + 1 < end ? i + 1 : first)];
                    const Real ex = b.x - a.x, ey = b.y - a.y;
                    x.lengths[size_t(i)] = std::sqrt(ex * ex + ey * ey);
                }
            }
            static const bool grid = [] {
                const char* e = std::getenv("BOLT_KEPT_LOCATE_GRID");
                return e && e[0] == '1';
            }();
            if (!grid) {
                return;
            }
            static const bool owner = [] {
                const char* e = std::getenv("BOLT_KEPT_LOCATE_OWNER");
                return e && e[0] == '1';
            }();
            const size_t cells = t.cell_first.empty() ? 0 : t.cell_first.size() - 1;
            x.side.assign(cells, 0);
            x.first.assign(cells, 0);
            x.cell_first.assign(1, 0);
            bool any = false;
            for (const AnswerTables::Face& fc : t.faces) {
                const Real settle = t.entry_settle / Real(fc.nu < fc.nv ? fc.nv : fc.nu);
                // The point a locate places in a sub-cell lies in it up to the rounding of its
                // coordinate, far inside the settle margin (a root of epsilon): the rectangle
                // grows by one settle margin and the polygon's reach is two.
                for (int iv = 0; iv < fc.nv; ++iv) {
                    for (int iu = 0; iu < fc.nu; ++iu) {
                        const int cell = fc.cells_first + iu + fc.nu * iv;
                        int polygons = 0;
                        for (int k = t.cell_first[size_t(cell)]; k < t.cell_first[size_t(cell) + 1]; ++k) {
                            const int pid = t.cell_pieces[size_t(k)];
                            polygons += t.entry_poly_first[size_t(pid) + 1] - t.entry_poly_first[size_t(pid)];
                        }
                        int edges = 0;
                        for (int k = t.cell_first[size_t(cell)]; k < t.cell_first[size_t(cell) + 1]; ++k) {
                            const int pid = t.cell_pieces[size_t(k)];
                            edges += t.poly_vertex_first[size_t(t.entry_poly_first[size_t(pid) + 1])] -
                                     t.poly_vertex_first[size_t(t.entry_poly_first[size_t(pid)])];
                        }
                        // Owner cells: as many sub-cells as edges, so a boundary crosses few of them
                        // and most hold one piece; else about a warp of polygons a sub-cell.
                        const int side = owner ? int(std::ceil(std::sqrt(Real(edges))))
                                               : int(std::ceil(std::sqrt(Real(polygons) / Real(32))));
                        if (side <= 1) {
                            continue;
                        }
                        if (owner) {
                            build_owner_cell(t, x, fc, cell, iu, iv, side, settle);
                            any = true;
                            continue;
                        }
                        {
                            const int k0 = t.cell_first[size_t(cell)], k1 = t.cell_first[size_t(cell) + 1];
                            long long n = 0;
                            for (int k = k0; k < k1; ++k) {
                                const int pid = t.cell_pieces[size_t(k)];
                                n += t.poly_vertex_first[size_t(t.entry_poly_first[size_t(pid) + 1])] -
                                     t.poly_vertex_first[size_t(t.entry_poly_first[size_t(pid)])];
                            }
                            x.cell_vertices = std::max(x.cell_vertices, n);
                        }
                        any = true;
                        x.side[size_t(cell)] = side;
                        x.first[size_t(cell)] = int(x.cell_first.size()) - 1;
                        const Real du = (fc.hi.x - fc.lo.x) / Real(fc.nu), dv = (fc.hi.y - fc.lo.y) / Real(fc.nv);
                        for (int sv = 0; sv < side; ++sv) {
                            for (int su = 0; su < side; ++su) {
                                const Vec2 lo{fc.lo.x + du * (Real(iu) + Real(su) / Real(side)) - settle,
                                              fc.lo.y + dv * (Real(iv) + Real(sv) / Real(side)) - settle};
                                const Vec2 hi{fc.lo.x + du * (Real(iu) + Real(su + 1) / Real(side)) + settle,
                                              fc.lo.y + dv * (Real(iv) + Real(sv + 1) / Real(side)) + settle};
                                for (int k = t.cell_first[size_t(cell)]; k < t.cell_first[size_t(cell) + 1]; ++k) {
                                    const int pid = t.cell_pieces[size_t(k)];
                                    const int start = int(x.polys.size());
                                    for (int q = t.entry_poly_first[size_t(pid)];
                                         q < t.entry_poly_first[size_t(pid) + 1]; ++q) {
                                        const int v0 = t.poly_vertex_first[size_t(q)];
                                        const int n = t.poly_vertex_first[size_t(q) + 1] - v0;
                                        if (reaches(t.vertices.data() + v0, x.lengths.data() + v0, n, lo, hi,
                                                    2 * settle)) {
                                            x.polys.push_back(q);
                                        }
                                    }
                                    if (int(x.polys.size()) > start) {
                                        x.pieces.push_back({pid, start, int(x.polys.size()) - start});
                                    }
                                }
                                long long n = 0;
                                for (int k = x.cell_first.back(); k < int(x.pieces.size()); ++k) {
                                    for (int f = x.pieces[size_t(k)].first;
                                         f < x.pieces[size_t(k)].first + x.pieces[size_t(k)].count; ++f) {
                                        n += t.poly_vertex_first[size_t(x.polys[size_t(f)]) + 1] -
                                             t.poly_vertex_first[size_t(x.polys[size_t(f)])];
                                    }
                                }
                                {
                                    int covering = 0, closable = 0, polys = 0;
                                    const Vec2 corner[4] = {lo, {hi.x, lo.y}, hi, {lo.x, hi.y}};
                                    for (int k = x.cell_first.back(); k < int(x.pieces.size()); ++k) {
                                        bool covers = false, closes = false;
                                        const auto& lp = x.pieces[size_t(k)];
                                        for (int f = lp.first; f < lp.first + lp.count; ++f) {
                                            const int q = x.polys[size_t(f)];
                                            const int v0 = t.poly_vertex_first[size_t(q)];
                                            const int nv = t.poly_vertex_first[size_t(q) + 1] - v0;
                                            ++polys;
                                            closes = closes || reaches(t.vertices.data() + v0, x.lengths.data() + v0,
                                                                       nv, lo, hi, settle);
                                            bool all = nv >= 3;
                                            for (const Vec2 c : corner) {
                                                all = all && answer_kernel::inside_margin(t.vertices.data() + v0,
                                                                                          x.lengths.data() + v0, nv,
                                                                                          c) >= settle;
                                            }
                                            covers = covers || all;
                                        }
                                        covering += covers;
                                        closable += closes;
                                    }
                                    ++x.subs;
                                    x.all_vertices += n;
                                    if (closable == 1 && covering == 1) {
                                        ++x.single;
                                        x.single_vertices += n;
                                    }
                                    if (n > x.sub_vertices) {
                                        x.worst_pieces = int(x.pieces.size()) - x.cell_first.back();
                                        x.worst_polys = polys;
                                        x.worst_covering = covering;
                                        x.worst_closable = closable;
                                    }
                                }
                                x.sub_vertices = std::max(x.sub_vertices, n);
                                x.cell_first.push_back(int(x.pieces.size()));
                            }
                        }
                    }
                }
            }
            if (!any) {
                x.side.clear();
            }
            x.split = int(std::count_if(x.side.begin(), x.side.end(), [](int k) { return k > 1; }));
        }
    }  // namespace

    namespace {
        // Size and populate the immutable vectors in identical order. The first
        // pass only computes offsets. All views share one allocation on the second.
        struct TableArena {
            std::shared_ptr<void> base;
            std::vector<KeptSpan> spans;
            std::unordered_map<const AnswerTables*, LocateIndex> derived;
            std::unordered_multimap<size_t, const void*> textures;
            // Cells can own separate copies of the same encoded texture atlas.
            const void* canonical(const void* src, size_t bytes) {
                auto [first, last] = textures.equal_range(bytes);
                for (; first != last; ++first) {
                    if (!std::memcmp(src, first->second, bytes))
                        return first->second;
                }
                textures.emplace(bytes, src);
                return src;
            }
            size_t offset = 0, reused = 0;
            struct Range {
                size_t offset, bytes;
            };
            std::unordered_map<const void*, Range> ranges;
            template <class T> bool append(const T* src, size_t n, T** dest, std::string* error) {
                *dest = nullptr;
                if (!n)
                    return true;
                // Some law tables are immutable process-wide arrays shared by
                // every cell. Upload each common pointer and byte range once.
                const void* key = src;
                if constexpr (std::is_same_v<T, std::uint8_t>) {
                    if (kept_arena || packing_scene)
                        key = canonical(src, n);
                }
                if (auto found = ranges.find(key); found != ranges.end() && found->second.bytes == n * sizeof(T)) {
                    if (base)
                        *dest = reinterpret_cast<T*>(static_cast<char*>(base.get()) + found->second.offset);
                    reused += n * sizeof(T);
                    return true;
                }
                constexpr size_t alignment = alignof(T) > 16 ? alignof(T) : 16;
                offset = (offset + alignment - 1) & ~(alignment - 1);
                ranges[key] = Range{offset, n * sizeof(T)};
                if (base) {
                    *dest = reinterpret_cast<T*>(static_cast<char*>(base.get()) + offset);
                    if (packing_scene) {
                        *dest = static_cast<T*>(packing_scene->store(src, n * sizeof(T), std::is_same_v<T, int>));
                        ranges[key].offset = reinterpret_cast<char*>(*dest) - static_cast<char*>(base.get());
                    } else if (kept_arena)
                        spans.push_back({offset, n * sizeof(T), src, std::is_same_v<T, int>});
                    else if (!ok(cudaMemcpyAsync(*dest, src, n * sizeof(T), cudaMemcpyHostToDevice),
                                 "kept answer upload", error))
                        return false;
                }
                offset += n * sizeof(T);
                return true;
            }
        };
        std::shared_ptr<DeviceAnswerTables> upload_answer(const AnswerTables& t, std::string* error,
                                                          TableArena* arena) {
            int count = 0;
            if (!kept_arena && !ok(cudaGetDeviceCount(&count), "cudaGetDeviceCount", error)) {
                return nullptr;
            }
            if (!kept_arena && count < 1) {
                if (error != nullptr) {
                    *error = "no CUDA device";
                }
                return nullptr;
            }
            auto d = std::make_shared<DeviceAnswerTables>();
            answer_kernel::View& v = d->view;
            v.covered = t.covered;
            v.formula = t.formula;
            v.deposit_hit = t.deposit_hit;
            v.K = t.K;
            v.product_field = t.product_field;
            v.product_slopes = t.product_slopes;
            v.order = t.order;
            v.entry_settle = t.entry_settle;
            v.face_count = static_cast<int>(t.faces.size());
            v.node_count = static_cast<int>(t.nodes.size());
            std::vector<void*>& o = d->owned;
            d->with_surface = t.has_surface_inputs();
            AnswerTables::Face* faces;
            int *cell_first, *cell_pieces, *members, *in_face_first, *in_face, *entry_poly_first, *poly_vertex_first;
            int *in_group_first, *out_group_first, *in_ref_piece, *out_ref_piece, *piece_fragments, *crossing;
            int* entry_fragments;
            AnswerTables::Piece* pieces;
            AnswerTables::Node* nodes;
            Vec2* vertices;
            AnswerTables::Fragment* fragments;
            AnswerTables::Plane* planes;
            signed char* signs;
            AnswerTables::SignEntry* sign_entries;
            AnswerTables::EntryList* entry_lists;
            AnswerTables::Patch* patches;
            auto part = [&](const auto& data, auto** target, auto* owner, std::string* why) {
                if (arena)
                    return arena->append(data.data(), data.size(), target, why);
                return upload(data, target, owner, why);
            };
            if (t.surface && (!arena || arena->base || kept_arena || packing_scene)) {
                auto surface = [&](const auto& data, auto** target, auto* owner, std::string* why) {
                    if ((kept_arena || packing_scene) && arena)
                        return arena->append(data.data(), data.size(), target, why);
                    return upload(data, target, owner, why);
                };
                const double t0 = part_now_ms();
                if (!upload_surfaces(*t.surface, &v.surface, &o, error, surface))
                    return nullptr;
                g_part_surfaces_ms += part_now_ms() - t0;
            }
            if (arena)
                d->arena = arena->base;
            Real* edge_lengths;
            LocateIndex own;
            LocateIndex* index = &own;
            if (arena) {
                const auto [at, fresh] = arena->derived.try_emplace(&t);
                index = &at->second;
                if (fresh) {
                    const double t0 = part_now_ms();
                    build_locate_index(t, *index);
                    g_part_index_ms += part_now_ms() - t0;
                }
            } else {
                build_locate_index(t, own);
            }
            const std::vector<Real>& lengths = index->lengths;
            v.entry_lists_sorted = !index->sorted_entries.empty();
            const auto& patch_entries = v.entry_lists_sorted ? index->sorted_entries : t.entry_lists;
            int *sub_side = nullptr, *sub_first = nullptr, *sub_cell_first = nullptr, *sub_polys = nullptr;
            answer_kernel::LocatePiece* sub_pieces = nullptr;
            const bool sub = index->side.empty() ||
                             (part(index->side, &sub_side, &o, error) && part(index->first, &sub_first, &o, error) &&
                              part(index->cell_first, &sub_cell_first, &o, error) &&
                              part(index->polys, &sub_polys, &o, error) && part(index->pieces, &sub_pieces, &o, error));
            if (!sub) {
                return nullptr;
            }
            const bool all =
                part(t.faces, &faces, &o, error) && part(t.cell_first, &cell_first, &o, error) &&
                part(t.cell_pieces, &cell_pieces, &o, error) && part(t.pieces, &pieces, &o, error) &&
                part(t.nodes, &nodes, &o, error) && part(t.members, &members, &o, error) &&
                part(t.in_face_first, &in_face_first, &o, error) && part(t.in_face, &in_face, &o, error) &&
                part(t.entry_poly_first, &entry_poly_first, &o, error) &&
                part(t.poly_vertex_first, &poly_vertex_first, &o, error) && part(t.vertices, &vertices, &o, error) &&
                part(lengths, &edge_lengths, &o, error) && part(t.in_group_first, &in_group_first, &o, error) &&
                part(t.out_group_first, &out_group_first, &o, error) &&
                part(t.in_ref_piece, &in_ref_piece, &o, error) && part(t.out_ref_piece, &out_ref_piece, &o, error) &&
                part(t.fragments, &fragments, &o, error) && part(t.piece_fragments, &piece_fragments, &o, error) &&
                part(t.crossing, &crossing, &o, error) && part(t.planes, &planes, &o, error) &&
                part(t.signs, &signs, &o, error) && part(t.sign_entries, &sign_entries, &o, error) &&
                part(patch_entries, &entry_lists, &o, error) && part(t.entry_fragments, &entry_fragments, &o, error) &&
                part(t.patches, &patches, &o, error);
            if (!all) {
                return nullptr;
            }
            v.edge_lengths = edge_lengths;
            v.sub_side = sub_side;
            v.sub_first = sub_first;
            v.sub_cell_first = sub_cell_first;
            v.sub_polys = sub_polys;
            v.sub_pieces = sub_pieces;
            v.faces = faces;
            v.cell_first = cell_first;
            v.cell_pieces = cell_pieces;
            v.pieces = pieces;
            v.nodes = nodes;
            v.members = members;
            v.in_face_first = in_face_first;
            v.in_face = in_face;
            v.entry_poly_first = entry_poly_first;
            v.poly_vertex_first = poly_vertex_first;
            v.vertices = vertices;
            v.in_group_first = in_group_first;
            v.out_group_first = out_group_first;
            v.in_ref_piece = in_ref_piece;
            v.out_ref_piece = out_ref_piece;
            v.fragments = fragments;
            v.piece_fragments = piece_fragments;
            v.crossing = crossing;
            v.planes = planes;
            v.signs = signs;
            v.sign_entries = sign_entries;
            v.entry_lists = entry_lists;
            v.entry_fragments = entry_fragments;
            v.patches = patches;
            v.row_items = t.laws.row_items;
            const auto copy = [&]<class T>(const T*& array, std::size_t n) {
                if (!n) {
                    array = nullptr;
                    return true;
                }
                T* dest = nullptr;
                if (arena) {
                    if (!arena->append(array, n, &dest, error))
                        return false;
                    array = dest;
                    return true;
                }
                if (!alloc(n, &dest, &o, error) ||
                    !ok(cudaMemcpy(dest, array, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy law", error)) {
                    return false;
                }
                array = dest;
                return true;
            };
            const double t1 = part_now_ms();
            if (!law::upload_tables(t.laws, &v.laws, copy)) {
                return nullptr;
            }
            g_part_laws_ms += part_now_ms() - t1;
            return d;
        }

    }  // namespace

    std::shared_ptr<DeviceAnswerTables> answer_tables_upload(const AnswerTables& t, std::string* error) {
        return upload_answer(t, error, nullptr);
    }

    bool kept_answer_upload(const std::vector<const AnswerTables*>& tables,
                            std::vector<std::shared_ptr<DeviceAnswerTables>>& views, std::future<void>& pending,
                            std::string* error) {
        g_part_surfaces_ms = g_part_index_ms = g_part_laws_ms = 0;
        TableArena arena;
        const auto grid_start = std::chrono::steady_clock::now();
        for (auto* table : tables)
            if (table && !upload_answer(*table, error, &arena))
                return false;
        const double grid_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - grid_start).count();
        bolt::prepare_part("    answer tables: first pass (sizes)");
        {
            int split = 0;
            long long before = 0, after = 0, subs = 0, single = 0, single_vertices = 0, all_vertices = 0;
            const LocateIndex* worst = nullptr;
            for (const auto& [table, x] : arena.derived) {
                split += x.split;
                before = std::max(before, x.cell_vertices);
                if (!worst || x.sub_vertices > worst->sub_vertices) {
                    worst = &x;
                }
                after = std::max(after, x.sub_vertices);
                subs += x.subs;
                single += x.single;
                single_vertices += x.single_vertices;
                all_vertices += x.all_vertices;
            }
            if (worst) {
                std::printf("KEPT_LOCATE_SUBS subs=%lld vertices=%lld single=%lld single_vertices=%lld worst: "
                            "pieces=%d polygons=%d covering=%d closable=%d\n",
                            subs, all_vertices, single, single_vertices, worst->worst_pieces, worst->worst_polys,
                            worst->worst_covering, worst->worst_closable);
            }
            std::printf(
                "KEPT_LOCATE_GRID split_cells=%d max_scan_vertices=%lld sub_max_scan_vertices=%lld build_ms=%.1f\n",
                split, before, after, grid_ms);
        }
        const auto bytes = arena.offset;
        void* data = nullptr;
        if (packing_scene) {
            data = packing_scene->begin(bytes);
            arena.base = std::shared_ptr<void>(packing_scene, data);
        } else if (kept_arena) {
            bolt::note_pool_alloc("answer tables", bytes);
            if (!ok(cudaMallocFromPoolAsync(&data, bytes ? bytes : 1, kept_arena->pool, nullptr), "sweep tables",
                    error))
                return false;
            arena.base = std::shared_ptr<void>(data, [owner = kept_arena](void* p) { cudaFreeAsync(p, nullptr); });
        } else {
            if (!ok(cudaMalloc(&data, bytes ? bytes : 1), "kept table arena", error))
                return false;
            arena.base = std::shared_ptr<void>(data, [](void* p) { cudaFree(p); });
        }
        bolt::prepare_part("    answer tables: image begin", bytes);
        arena.offset = arena.reused = 0;
        arena.textures.clear();
        arena.ranges.clear();
        views.resize(tables.size());
        for (size_t i = 0; i < tables.size(); ++i)
            if (tables[i] && !(views[i] = upload_answer(*tables[i], error, &arena)))
                return false;
        bolt::prepare_part("    answer tables: second pass (copies)", arena.offset);
        if (std::getenv("BOLT_PREPARE_PARTS"))
            std::printf("KEPT_PREPARE_PART     (both passes: surfaces %.1f ms, locate index %.1f ms, laws %.1f ms)\n", g_part_surfaces_ms, g_part_index_ms, g_part_laws_ms);
        // The consumers enqueue on the same default stream. The host can
        // construct origins and descriptors while the final slots transfer.
        if (arena.offset != bytes)
            return false;
        if (packing_scene)
            return true;
        const char* overlap = std::getenv("BOLT_KEPT_ARENA_OVERLAP");
        if (kept_arena && overlap && *overlap == '1') {
            int device;
            if (!ok(cudaGetDevice(&device), "sweep device", error))
                return false;
            pending =
                std::async(std::launch::async, [device, owner = kept_arena, base = arena.base,
                                                spans = std::move(arena.spans), derived = std::move(arena.derived)] {
                    const auto rc = cudaSetDevice(device);
                    if (rc != cudaSuccess)
                        throw std::runtime_error(cudaGetErrorString(rc));
                    owner->pack(base.get(), spans);
                });
        } else if (kept_arena) {
            kept_arena->pack(data, arena.spans);
        } else if (!ok(cudaStreamSynchronize(nullptr), "kept table upload", error))
            return false;
        std::printf("KEPT_ARENA cells=%zu bytes=%zu reuse_bytes=%zu\n", tables.size(), bytes, arena.reused);
        return arena.offset == bytes;
    }

    bool answer_batch_device(const DeviceAnswerTables& tables, const AnswerBatchIn& in, AnswerBatchOut* out,
                             std::string* error) {
        out->resize(in.n);
        if (in.n == 0) {
            return true;
        }
        std::vector<void*> o;
        struct Free {
            std::vector<void*>* list;
            ~Free() {
                for (void* p : *list) {
                    cudaFree(p);
                }
            }
        } release{&o};
        answer_kernel::In di{};
        std::uint8_t *start, *carries, *collision, *beam;
        int* face;
        Real *st_x, *st_y, *ox, *oy, *oz, *dx, *dy, *dz, *wx, *wy, *wz;
        std::uint64_t *word0, *line_key;
        bool all = upload(in.start, &start, &o, error) && upload(in.carries, &carries, &o, error) &&
                   upload(in.face, &face, &o, error) && upload(in.st_x, &st_x, &o, error) &&
                   upload(in.st_y, &st_y, &o, error) && upload(in.origin_x, &ox, &o, error) &&
                   upload(in.origin_y, &oy, &o, error) && upload(in.origin_z, &oz, &o, error) &&
                   upload(in.dir_x, &dx, &o, error) && upload(in.dir_y, &dy, &o, error) &&
                   upload(in.dir_z, &dz, &o, error) && upload(in.weight_x, &wx, &o, error) &&
                   upload(in.weight_y, &wy, &o, error) && upload(in.weight_z, &wz, &o, error) &&
                   upload(in.word0, &word0, &o, error) && upload(in.collision, &collision, &o, error) &&
                   upload(in.beam, &beam, &o, error) && upload(in.line_key, &line_key, &o, error);
        if (!all) {
            return false;
        }
        di = {start, carries, face, st_x, st_y, ox, oy, oz, dx, dy, dz, wx, wy, wz, word0, collision, beam, line_key};
        if (tables.view.row_items > ANSWER_ITEMS) {
            out->resize_rows(tables.view.row_items);
        }
        const std::size_t n = static_cast<std::size_t>(in.n), ni = n * out->row_items;
        answer_kernel::Out d{};
        if (tables.with_surface && !alloc_surfaces(n, &d.surface, &o, error)) {
            return false;
        }
        all = alloc(n, &d.flight, &o, error) && alloc(n, &d.status, &o, error) && alloc(n, &d.kind, &o, error) &&
              alloc(n, &d.distance, &o, error) && alloc(n, &d.face, &o, error) && alloc(n, &d.st_x, &o, error) &&
              alloc(n, &d.st_y, &o, error) && alloc(n, &d.point_x, &o, error) && alloc(n, &d.point_y, &o, error) &&
              alloc(n, &d.point_z, &o, error) && alloc(n, &d.dir_x, &o, error) && alloc(n, &d.dir_y, &o, error) &&
              alloc(n, &d.dir_z, &o, error) && alloc(n, &d.weight_x, &o, error) && alloc(n, &d.weight_y, &o, error) &&
              alloc(n, &d.weight_z, &o, error) && alloc(n, &d.word0, &o, error) && alloc(n, &d.word1, &o, error) &&
              alloc(n, &d.word2, &o, error) && alloc(n, &d.word3, &o, error) && alloc(n, &d.handle_lines, &o, error) &&
              alloc(n, &d.lines, &o, error) && alloc(n, &d.normal_x, &o, error) && alloc(n, &d.normal_y, &o, error) &&
              alloc(n, &d.normal_z, &o, error) && alloc(n, &d.side, &o, error) && alloc(n, &d.key, &o, error) &&
              alloc(n, &d.items, &o, error) && alloc(ni, &d.item_call, &o, error) &&
              alloc(ni, &d.item_set_kind, &o, error) && alloc(ni, &d.item_set_index, &o, error) &&
              alloc(ni, &d.item_index, &o, error) && alloc(ni, &d.item_x, &o, error) &&
              alloc(ni, &d.item_y, &o, error) && alloc(ni, &d.item_z, &o, error);
        if (!all) {
            return false;
        }
        d.row_items = out->row_items;
        if (!alloc(n, &d.narrow, &o, error) || !alloc(n, &d.lattice, &o, error) || !alloc(n, &d.shift_x, &o, error) ||
            !alloc(n, &d.shift_y, &o, error) ||
            !ok(cudaMemset(d.narrow, 0, n * sizeof(std::uint32_t)), "cudaMemset narrow", error)) {
            return false;
        }
        // The host's defaults of the fields a line does not set (AnswerBatchOut::resize), so that both outputs are
        // the same bytes.
        all = true;
        for (Real* p : {d.distance, d.st_x, d.st_y, d.point_x, d.point_y, d.point_z, d.dir_x, d.dir_y, d.dir_z,
                        d.weight_x, d.weight_y, d.weight_z, d.normal_x, d.normal_y, d.normal_z, d.shift_x, d.shift_y}) {
            all = all && ok(cudaMemset(p, 0, n * sizeof(Real)), "cudaMemset", error);
        }
        for (int* p : {d.face, d.handle_lines, d.lines, d.side, d.key, d.lattice}) {
            all = all && ok(cudaMemset(p, 0, n * sizeof(int)), "cudaMemset", error);
        }
        for (std::uint64_t* p : {d.word0, d.word1, d.word2, d.word3}) {
            all = all && ok(cudaMemset(p, 0, n * sizeof(std::uint64_t)), "cudaMemset", error);
        }
        all = all && ok(cudaMemset(d.kind, 0, n), "cudaMemset", error) &&
              ok(cudaMemset(d.item_call, 0, ni), "cudaMemset", error) &&
              ok(cudaMemset(d.item_set_kind, 0, ni), "cudaMemset", error) &&
              ok(cudaMemset(d.item_set_index, 0, ni * sizeof(int)), "cudaMemset", error) &&
              ok(cudaMemset(d.item_index, 0, ni * sizeof(int)), "cudaMemset", error);
        for (Real* p : {d.item_x, d.item_y, d.item_z}) {
            all = all && ok(cudaMemset(p, 0, ni * sizeof(Real)), "cudaMemset", error);
        }
        if (!all) {
            return false;
        }
        const int threads = 128;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        answer_kernel_run<<<blocks, threads>>>(tables.view, di, d, in.n);
        if (!ok(cudaGetLastError(), "answer kernel launch", error) ||
            !ok(cudaDeviceSynchronize(), "answer kernel", error)) {
            return false;
        }
        AnswerBatchOut& h = *out;
        if (tables.with_surface) {
            h.surface.resize(n);
            if (!down_surfaces(&h.surface, d.surface, error)) {
                return false;
            }
        }
        return down(&h.status, d.status, error) && down(&h.kind, d.kind, error) &&
               down(&h.distance, d.distance, error) && down(&h.face, d.face, error) && down(&h.st_x, d.st_x, error) &&
               down(&h.st_y, d.st_y, error) && down(&h.point_x, d.point_x, error) &&
               down(&h.point_y, d.point_y, error) && down(&h.point_z, d.point_z, error) &&
               down(&h.dir_x, d.dir_x, error) && down(&h.dir_y, d.dir_y, error) && down(&h.dir_z, d.dir_z, error) &&
               down(&h.weight_x, d.weight_x, error) && down(&h.weight_y, d.weight_y, error) &&
               down(&h.weight_z, d.weight_z, error) && down(&h.word0, d.word0, error) &&
               down(&h.word1, d.word1, error) && down(&h.word2, d.word2, error) && down(&h.word3, d.word3, error) &&
               down(&h.handle_lines, d.handle_lines, error) && down(&h.lines, d.lines, error) &&
               down(&h.normal_x, d.normal_x, error) && down(&h.normal_y, d.normal_y, error) &&
               down(&h.normal_z, d.normal_z, error) && down(&h.side, d.side, error) && down(&h.key, d.key, error) &&
               down(&h.flight, d.flight, error) && down(&h.narrow, d.narrow, error) &&
               down(&h.lattice, d.lattice, error) && down(&h.shift_x, d.shift_x, error) &&
               down(&h.shift_y, d.shift_y, error) && down(&h.items, d.items, error) &&
               down(&h.item_call, d.item_call, error) && down(&h.item_set_kind, d.item_set_kind, error) &&
               down(&h.item_set_index, d.item_set_index, error) && down(&h.item_index, d.item_index, error) &&
               down(&h.item_x, d.item_x, error) && down(&h.item_y, d.item_y, error) && down(&h.item_z, d.item_z, error);
    }

}  // namespace bolt
