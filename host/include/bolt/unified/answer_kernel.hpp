// One formula answer in plain data (answer_batch.hpp), one source for the host reference and the CUDA kernel.
// Match the cell's arithmetic and grouping. The device is built with -fmad=false. For the law's tent the
// angle also follows the host's float rounding convention (answer_law_angle.hpp).
#pragma once

#include <cstdint>
#include <limits>

#include "bolt/unified/answer_law_angle.hpp"
#include "bolt/core/colour.hpp"
#include "bolt/core/frame.hpp"
#include "bolt/unified/answer_batch.hpp"

#ifdef __CUDACC__
#define BOLT_HD __host__ __device__
#include <math.h>
#else
#define BOLT_HD
#include <algorithm>
#include <cmath>
#endif

namespace bolt {
    namespace answer_kernel {

        // The tables as raw pointers (host or device memory).
        // A candidate piece of a sub-cell: its polygons are sub_polys[first, first + count).
        struct LocatePiece {
            int piece, first, count;
        };

        struct LeafCandidate {
            std::array<Vec3, 3> p;
            int piece, plane;
        };
        struct FaceCandidate {
            std::array<Vec2, 3> st;
            int piece;
            std::uint32_t flags;
        };

        struct View {
            AnswerSurfaceTables::View surface;
            bool covered = false, formula = false, deposit_hit = false;
            bool entry_lists_sorted = false;
            int K = 1, product_field = -1, product_slopes = -1, order = 0;
            Real entry_settle = 0.0;
            const AnswerTables::Face* faces = nullptr;
            int face_count = 0;
            const int *cell_first = nullptr, *cell_pieces = nullptr;
            const AnswerTables::Piece* pieces = nullptr;
            const AnswerTables::Node* nodes = nullptr;
            int node_count = 0;
            const int *members = nullptr, *in_face_first = nullptr, *in_face = nullptr;
            const int *entry_poly_first = nullptr, *poly_vertex_first = nullptr;
            const Vec2* vertices = nullptr;
            const Real* edge_lengths = nullptr;  // per vertex: its polygon edge's length; null: computed
            // A grid cell's s x s sub-cells (sub_side[cell] = s, 0: none), each listing
            // the cell's pieces and polygons whose margin can reach the settle margin in it.
            const int *sub_side = nullptr, *sub_first = nullptr, *sub_cell_first = nullptr, *sub_polys = nullptr;
            const LocatePiece* sub_pieces = nullptr;
            const int *in_group_first = nullptr, *out_group_first = nullptr, *in_ref_piece = nullptr,
                      *out_ref_piece = nullptr;
            const AnswerTables::Fragment* fragments = nullptr;
            const int *piece_fragments = nullptr, *crossing = nullptr;
            const AnswerTables::Plane* planes = nullptr;
            const signed char* signs = nullptr;
            const AnswerTables::SignEntry* sign_entries = nullptr;
            const AnswerTables::EntryList* entry_lists = nullptr;
            const int* entry_fragments = nullptr;
            const AnswerTables::Patch* patches = nullptr;
            law::View laws;
            int row_items = ANSWER_ITEMS;
        };

        // The batch as raw pointers.
        struct In {
            const std::uint8_t *start, *carries;
            const int* face;
            const Real *st_x, *st_y, *origin_x, *origin_y, *origin_z, *dir_x, *dir_y, *dir_z, *weight_x, *weight_y,
                *weight_z;
            const std::uint64_t* word0;
            const std::uint8_t *collision, *beam;
            const std::uint64_t* line_key;
        };
        struct Out {
            AnswerSurfaceBatch::View surface;
            std::uint8_t *status, *kind;
            Real* distance;
            int* face;
            Real *st_x, *st_y, *point_x, *point_y, *point_z, *dir_x, *dir_y, *dir_z, *weight_x, *weight_y, *weight_z;
            std::uint64_t *word0, *word1, *word2, *word3;
            int *handle_lines, *lines;
            Real *normal_x, *normal_y, *normal_z;
            int *side, *key;
            std::uint8_t *items, *item_call, *item_set_kind;
            int *item_set_index, *item_index;
            Real *item_x, *item_y, *item_z;
            std::uint32_t* narrow;
            Real *shift_x, *shift_y;
            int* lattice;
            int row_items;
            AnswerFlight* flight;
        };

        // --- the operations of core/vec.hpp, in their order ---
        BOLT_HD inline Vec2 sub2(Vec2 a, Vec2 b) {
            return {a.x - b.x, a.y - b.y};
        }
        BOLT_HD inline Real cross2(Vec2 a, Vec2 b) {
            return a.x * b.y - a.y * b.x;
        }
        BOLT_HD inline Real dot2(Vec2 a, Vec2 b) {
            return a.x * b.x + a.y * b.y;
        }
        BOLT_HD inline Vec3 k_add(Vec3 a, Vec3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        BOLT_HD inline Vec3 k_sub(Vec3 a, Vec3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        BOLT_HD inline Vec3 k_mul(Real s, Vec3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }
        BOLT_HD inline Vec3 hadamard(Vec3 a, Vec3 b) {
            return {a.x * b.x, a.y * b.y, a.z * b.z};
        }
        BOLT_HD inline Real k_dot(Vec3 a, Vec3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        BOLT_HD inline Vec3 k_cross(Vec3 a, Vec3 b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        BOLT_HD inline Real at(Vec3 v, int i) {
            return i == 0 ? v.x : i == 1 ? v.y : v.z;
        }
        BOLT_HD inline Real rsqrt_exact(Real x) {
#ifdef __CUDA_ARCH__
            return sizeof(Real) == 4 ? static_cast<Real>(sqrtf(static_cast<float>(x)))
                                     : static_cast<Real>(::sqrt(static_cast<double>(x)));
#else
            return std::sqrt(x);
#endif
        }
        BOLT_HD inline Real k_length(Vec3 a) {
            return rsqrt_exact(k_dot(a, a));
        }
        BOLT_HD inline Real floor_real(Real x) {
#ifdef __CUDA_ARCH__
            return sizeof(Real) == 4 ? static_cast<Real>(floorf(static_cast<float>(x)))
                                     : static_cast<Real>(::floor(static_cast<double>(x)));
#else
            return std::floor(x);
#endif
        }
        BOLT_HD inline bool is_nan(Real x) {
            return x != x;
        }
        BOLT_HD inline Real min_real(Real a, Real b) {
            return (b < a) ? b : a;  // std::min
        }
        BOLT_HD inline Real max_real(Real a, Real b) {
            return (a < b) ? b : a;  // std::max
        }
        BOLT_HD inline int clamp_int(int v, int lo, int hi) {
            return v < lo ? lo : (hi < v ? hi : v);
        }
        BOLT_HD inline Real clamp_real(Real v, Real lo, Real hi) {
            return v < lo ? lo : (hi < v ? hi : v);
        }
        BOLT_HD inline Real atan2_real(Real y, Real x) {
#ifdef __CUDA_ARCH__
            return static_cast<Real>(::atan2(static_cast<double>(y), static_cast<double>(x)));
#else
            return std::atan2(y, x);
#endif
        }
        BOLT_HD inline long long llround_double(double x) {
#ifdef __CUDA_ARCH__
            return ::llround(x);
#else
            return std::llround(x);
#endif
        }
        BOLT_HD inline Real infinity() {
            return std::numeric_limits<Real>::infinity();
        }
        BOLT_HD inline std::uint64_t bits_of(Real r) {
            if (sizeof(Real) == 4) {
                union {
                    float f;
                    std::uint32_t u;
                } c;
                c.f = static_cast<float>(r);
                return c.u;
            }
            union {
                double f;
                std::uint64_t u;
            } c;
            c.f = static_cast<double>(r);
            return c.u;
        }

        // FaceGeometry::point and ::coords.
        BOLT_HD inline Vec3 face_point(const AnswerTables::Face& f, Vec2 st) {
            return k_add(k_add(f.origin, k_mul(st.x, f.eu)), k_mul(st.y, f.ev));
        }
        BOLT_HD inline Vec2 face_coords(const AnswerTables::Face& f, Vec3 x) {
            const Vec3 r = k_sub(x, f.origin);
            return {k_dot(r, f.eu) / k_dot(f.eu, f.eu), k_dot(r, f.ev) / k_dot(f.ev, f.ev)};
        }

        // primitive.cpp: ray_triangle, point_in_triangle_2d.
        template <class Triangle> BOLT_HD inline bool ray_triangle(Vec3 o, Vec3 d, const Triangle& pc, Real& t) {
            const Vec3 e1 = k_sub(pc.p[1], pc.p[0]), e2 = k_sub(pc.p[2], pc.p[0]);
            const Vec3 h = k_cross(d, e2);
            const Real det = k_dot(e1, h);
            if (det == 0.0) {
                return false;
            }
            const Real inv = 1.0f / det;
            const Vec3 s = k_sub(o, pc.p[0]);
            const Real u = k_dot(s, h) * inv;
            if (u < 0.0 || u > 1.0f) {
                return false;
            }
            const Vec3 q = k_cross(s, e1);
            const Real v = k_dot(d, q) * inv;
            if (v < 0.0 || u + v > 1.0f) {
                return false;
            }
            t = k_dot(e2, q) * inv;
            return t > 0.0;
        }
        BOLT_HD inline bool point_in_triangle_2d(Vec2 q, const Vec2* c) {
            const Real area = cross2(sub2(c[1], c[0]), sub2(c[2], c[0]));
            const Real sign = area > 0.0 ? 1.0f : -1.0f;
            for (int k = 0; k < 3; ++k) {
                const Vec2 a = c[k], b = c[(k + 1) % 3];
                if (sign * cross2(sub2(b, a), sub2(q, a)) < 0.0) {
                    return false;
                }
            }
            return area != 0.0;
        }

        // polygon.cpp: orient, holds_half_open, inside_margin.
        BOLT_HD inline Real orient(Vec2 a, Vec2 b, Vec2 p) {
            const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
            if (forward) {
                return cross2(sub2(b, a), sub2(p, a));
            }
            return -cross2(sub2(a, b), sub2(p, b));
        }
        BOLT_HD inline bool holds_half_open(const Vec2* convex, int n, Vec2 p) {
            if (n < 3) {
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const Vec2 a = convex[i], b = convex[(i + 1) % n];
                const Vec2 e = sub2(b, a);
                if (e.x == 0.0 && e.y == 0.0) {
                    continue;
                }
                const Real o = orient(a, b, p);
                if (o > 0.0) {
                    continue;
                }
                if (o < 0.0) {
                    return false;
                }
                if (!(e.y < 0.0 || (e.y == 0.0 && e.x > 0.0))) {
                    return false;
                }
            }
            return true;
        }
        // inside_margin with each edge's length given (the same lengths it computes).
        BOLT_HD inline Real inside_margin(const Vec2* convex, const Real* lengths, int n, Vec2 p) {
            Real m = infinity();
            for (int i = 0; i < n; ++i) {
                const Real len = lengths[i];
                if (len == 0.0) {
                    continue;
                }
                m = min_real(m, orient(convex[i], convex[(i + 1) % n], p) / len);
            }
            return m;
        }
        BOLT_HD inline Real inside_margin(const Vec2* convex, int n, Vec2 p) {
            Real m = infinity();
            for (int i = 0; i < n; ++i) {
                const Vec2 a = convex[i], b = convex[(i + 1) % n];
                const Vec2 e = sub2(b, a);
                const Real len = rsqrt_exact(dot2(e, e));
                if (len == 0.0) {
                    continue;
                }
                m = min_real(m, orient(a, b, p) / len);
            }
            return m;
        }

        // core/squares.hpp: disc_to_square, interval_of, face_square_of.
        BOLT_HD inline Vec2 disc_to_square(Vec2 d, bool float_atan = false) {
            const Real PI_ = static_cast<Real>(3.14159265358979323846);
            const Real r = rsqrt_exact(d.x * d.x + d.y * d.y);
            if (r == 0.0) {
                return {0.5f, 0.5f};
            }
            Real phi = float_atan ? law::float_quadrant(d.y, d.x) : atan2_real(d.y, d.x);
            if (phi < -PI_ / 4.0f) {
                phi += 2.0f * PI_;
            }
            Real a, b;
            if (phi < PI_ / 4.0f) {
                a = r;
                b = phi * a / (PI_ / 4.0f);
            } else if (phi < 3.0f * PI_ / 4.0f) {
                b = r;
                a = -(phi - PI_ / 2.0f) * b / (PI_ / 4.0f);
            } else if (phi < 5.0f * PI_ / 4.0f) {
                a = -r;
                b = (phi - PI_) * a / (PI_ / 4.0f);
            } else {
                b = -r;
                a = -(phi - 3.0f * PI_ / 2.0f) * b / (PI_ / 4.0f);
            }
            return {Real(0.5f * (a + 1.0f)), Real(0.5f * (b + 1.0f))};
        }
        BOLT_HD inline int interval_of(Real t, int n) {
            return clamp_int(static_cast<int>(floor_real(t * n)), 0, n - 1);
        }
        BOLT_HD inline int face_square_of(const Frame& f, Vec3 w, int K) {
            const Vec2 s = disc_to_square({k_dot(w, f.t1), k_dot(w, f.t2)});
            return interval_of(s.x, K) + K * interval_of(s.y, K);
        }

        // triangle_barycentric.hpp.
        BOLT_HD inline Vec2 triangle_barycentric(const Vec3* p, Vec3 x) {
            const Vec3 e1 = k_sub(p[1], p[0]), e2 = k_sub(p[2], p[0]), r = k_sub(x, p[0]);
            const Vec3 n = k_cross(e1, e2);
            const Real nn = k_dot(n, n), d11 = k_dot(e1, e1), d22 = k_dot(e2, e2);
            const Real eps = sizeof(Real) == 4 ? Real(1.1920928955078125e-07) : Real(2.220446049250313e-16);
            if (nn > 36.0f * eps * eps * d11 * d22) {
                return {k_dot(k_cross(r, e2), n) / nn, k_dot(k_cross(e1, r), n) / nn};
            }
            if (d11 >= d22) {
                if (!(d11 > 0.0)) {
                    return {0.0, 0.0};
                }
                const Real t = k_dot(r, e1) / d11, lambda = k_dot(e2, e1) / d11, s = 1.0f / (1.0f + lambda * lambda);
                return {t * s, lambda * t * s};
            }
            const Real t = k_dot(r, e2) / d22, lambda = k_dot(e1, e2) / d22, s = 1.0f / (1.0f + lambda * lambda);
            return {lambda * t * s, t * s};
        }

        // surface_event.cpp: quantise, quantise_barycentric, pack_surface (not exact arrival, chain 0).
        BOLT_HD inline std::uint64_t quantise(Real x) {
            const Real FIXED_ONE = 2147483648.0f;
            const Real clamped = clamp_real(x, -1.0f, 1.0f);
            return static_cast<std::uint64_t>(llround_double((clamped + 1.0f) * 0.5f * FIXED_ONE));
        }
        BOLT_HD inline std::uint64_t quantise_barycentric(Real b) {
            const Real FIXED_ONE = 2147483648.0f;
            const Real clamped = clamp_real(b, -1.0f, 2.0f);
            return static_cast<std::uint64_t>(llround_double((clamped + 1.0f) / 3.0f * FIXED_ONE));
        }
        BOLT_HD inline void pack_surface(const AnswerTables::Piece& pc, int piece, bool back, Vec3 point, Vec3 along,
                                         bool radiance, Real inside_length, std::uint64_t* w) {
            const Vec2 b = triangle_barycentric(pc.p.data(), point);
            w[0] =
                static_cast<std::uint64_t>(static_cast<std::uint32_t>(piece)) | (back ? (std::uint64_t(1) << 32) : 0);
            const std::uint64_t arrival =
                (quantise(k_dot(along, pc.frame.t1)) << 32) | quantise(k_dot(along, pc.frame.t2));
            if ((pc.flags & AnswerTables::TWO_SIDED) == 0) {
                w[1] = bits_of(b.x);
                w[2] = bits_of(b.y);
                w[3] = arrival;
                return;
            }
            w[0] |= radiance ? (std::uint64_t(1) << 33) : 0;
            w[1] = (quantise_barycentric(b.x) << 32) | quantise_barycentric(b.y);
            w[2] = arrival;
            w[3] = bits_of(inside_length);
        }

        // The meeting (region_content.cpp), with HOST for what the batch does not cover.
        struct Meeting {
            enum Kind { SURFACE, EXIT, ABSORBED, HOST } kind = ABSORBED;
            Real distance = 0.0;
            int piece = -1;
            bool back = false;
            int face = -1;
            Vec2 st{};
            Vec3 point{};
        };

        // unified/geometry.cpp: ray_exit.
        BOLT_HD inline bool ray_exit(const View& v, Vec3 o, Vec3 d, Real* distance, int* face, Vec2* st, Vec3* point) {
            bool found = false;
            Real best = infinity();
            for (int f = 0; f < v.face_count; ++f) {
                const AnswerTables::Face& fc = v.faces[f];
                const Vec3 m = fc.normal;
                const Real dn = k_dot(d, m);
                if (!(dn > 0.0)) {
                    continue;
                }
                const Real t = k_dot(k_sub(fc.origin, o), m) / dn;
                if (t < best) {
                    best = t;
                    *distance = t;
                    *face = f;
                    found = true;
                }
            }
            if (found) {
                *point = k_add(o, k_mul(*distance, d));
                *st = face_coords(v.faces[*face], *point);
            }
            return found;
        }

        // piece_tree.cpp: box_entry and nearest (two skipped planes, t_lo).
        BOLT_HD inline Real box_entry(Vec3 o, Vec3 inv, Vec3 lo, Vec3 hi) {
            Real t0 = -infinity();
            Real t1 = infinity();
            for (int a = 0; a < 3; ++a) {
                Real ta = (at(lo, a) - at(o, a)) * at(inv, a), tb = (at(hi, a) - at(o, a)) * at(inv, a);
                if (is_nan(ta) || is_nan(tb)) {
                    continue;
                }
                if (ta > tb) {
                    const Real s = ta;
                    ta = tb;
                    tb = s;
                }
                t0 = max_real(t0, ta);
                t1 = min_real(t1, tb);
            }
            return (t0 <= t1 && t1 >= 0.0) ? t0 : infinity();
        }
        // The member met first, or -1; -2: the tree's stack would overflow (HOST).
        template <bool Packed = false>
        BOLT_HD inline int nearest(const View& v, Vec3 o, Vec3 d, int skip_a, int skip_b, Real* t, Real t_lo,
                                   int* storage = nullptr, const LeafCandidate* leaves = nullptr) {
            if (v.node_count == 0) {
                return -1;
            }
            const Vec3 inv{Real(1.0f / d.x), Real(1.0f / d.y), Real(1.0f / d.z)};
            int hit = -1;
            int local_stack[128];
            int* stack = storage ? storage : local_stack;
            int top = 0;
            stack[top++] = 0;
            while (top > 0) {
                const AnswerTables::Node& n = v.nodes[stack[--top]];
                if (box_entry(o, inv, n.lo, n.hi) > *t) {
                    continue;
                }
                if (n.count == 0) {
                    if (top + 2 > 128) {
                        return -2;
                    }
                    stack[top++] = n.first;
                    stack[top++] = n.second;
                    continue;
                }
                for (int k = n.first; k < n.first + n.count; ++k) {
                    int i;
                    const auto& pc = [&]() -> const auto& {
                        if constexpr (Packed) {
                            i = leaves[k].piece;
                            return leaves[k];
                        } else {
                            i = v.members[k];
                            return v.pieces[i];
                        }
                    }();
                    if (pc.plane == skip_a || pc.plane == skip_b) {
                        continue;
                    }
                    Real ti;
                    if (ray_triangle(o, d, pc, ti) && ti > t_lo && (ti < *t || (ti == *t && i < hit))) {
                        *t = ti;
                        hit = i;
                    }
                }
            }
            return hit;
        }

        BOLT_HD inline Meeting absorbed(Real distance) {
            Meeting m;
            m.kind = Meeting::ABSORBED;
            m.distance = distance;
            return m;
        }
        BOLT_HD inline Meeting host() {
            Meeting m;
            m.kind = Meeting::HOST;
            return m;
        }

        // Test in original face-list order. Only the winning candidate supplies the piece and flags.
        template <bool Packed = false>
        BOLT_HD inline bool face_candidate(const View& v, const FaceCandidate* faces, int k, Vec2 st, bool back,
                                           int& piece, std::uint32_t& flags) {
            int id;
            const auto& pc = [&]() -> const auto& {
                if constexpr (Packed)
                    return faces[k];
                else {
                    id = v.in_face[k];
                    return v.pieces[id];
                }
            }();
            if ((back && (pc.flags & AnswerTables::BACK_ACROSS)) || !point_in_triangle_2d(st, pc.st.data()))
                return false;
            if constexpr (Packed)
                piece = pc.piece;
            else
                piece = id;
            flags = pc.flags;
            return true;
        }

        // RegionContent::march with every piece wholly there (a partly covered piece met: HOST).
        template <bool Packed = false>
        BOLT_HD inline Meeting march(const View& v, Vec3 o, Vec3 d, int skip_plane, int* storage = nullptr,
                                     const LeafCandidate* leaves = nullptr, const FaceCandidate* faces = nullptr) {
            Real ex_distance = 0.0;
            int ex_face = -1;
            Vec2 ex_st{};
            Vec3 ex_point{};
            if (!ray_exit(v, o, d, &ex_distance, &ex_face, &ex_st, &ex_point)) {
                return absorbed(0.0);
            }
            const Real to_exit = max_real(Real(0.0), ex_distance);
            Real best = to_exit, past = 0.0;
            const int hit = nearest<Packed>(v, o, d, skip_plane, -1, &best, past, storage, leaves);
            if (hit == -2) {
                return host();
            }
            if (hit >= 0) {
                const AnswerTables::Piece& pc = v.pieces[hit];
                if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                    return host();
                }
                const bool back = k_dot(d, pc.frame.m) > 0.0;
                if (back && (pc.flags & AnswerTables::TWO_SIDED) == 0) {
                    return absorbed(best);
                }
                Meeting m;
                m.kind = Meeting::SURFACE;
                m.distance = best;
                m.piece = hit;
                m.back = back;
                m.point = k_add(o, k_mul(best, d));
                return m;
            }
            for (int k = v.in_face_first[ex_face]; k < v.in_face_first[ex_face + 1]; ++k) {
                int i;
                std::uint32_t flags;
                if (face_candidate<Packed>(v, faces, k, ex_st, true, i, flags)) {
                    if ((flags & AnswerTables::HOST_MEETING) != 0) {
                        return host();
                    }
                    if ((flags & AnswerTables::TWO_SIDED) == 0) {
                        return absorbed(to_exit);
                    }
                    Meeting m;
                    m.kind = Meeting::SURFACE;
                    m.distance = to_exit;
                    m.piece = i;
                    m.back = true;
                    m.face = ex_face;
                    m.st = ex_st;
                    m.point = ex_point;
                    return m;
                }
            }
            Meeting m;
            m.kind = Meeting::EXIT;
            m.distance = to_exit;
            m.face = ex_face;
            m.st = ex_st;
            m.point = ex_point;
            return m;
        }

        // EntryLocator::find.
        // The candidate pieces of a locate at st in grid cell (iu, iv): the cell's,
        // or its sub-cell's when it has sub-cells.
        struct Candidates {
            int begin, end;
            bool sub;
            BOLT_HD void at(const View& v, int k, int* pid, int* q0, int* nq) const {
                if (sub) {
                    const LocatePiece& p = v.sub_pieces[k];
                    *pid = p.piece;
                    *q0 = p.first;
                    *nq = p.count;
                } else {
                    *pid = v.cell_pieces[k];
                    *q0 = v.entry_poly_first[*pid];
                    *nq = v.entry_poly_first[*pid + 1] - *q0;
                }
            }
            BOLT_HD int polygon(const View& v, int f) const { return sub ? v.sub_polys[f] : f; }
        };
        BOLT_HD inline Candidates candidates_of(const View& v, const AnswerTables::Face& fc, int cell, int iu, int iv,
                                                Vec2 st) {
            const int side = v.sub_side ? v.sub_side[cell] : 0;
            if (side == 0) {
                return {v.cell_first[cell], v.cell_first[cell + 1], false};
            }
            const Real tu = (st.x - fc.lo.x) / (fc.hi.x - fc.lo.x) * fc.nu - iu;
            const Real tv = (st.y - fc.lo.y) / (fc.hi.y - fc.lo.y) * fc.nv - iv;
            const int sub = v.sub_first[cell] + interval_of(tu, side) + side * interval_of(tv, side);
            return {v.sub_cell_first[sub], v.sub_cell_first[sub + 1], true};
        }

        template <bool StrictInterior = false>
        BOLT_HD inline int locate(const View& v, int face, Vec2 st, Vec3 w, bool* out) {
            const AnswerTables::Face& fc = v.faces[face];
            const Real wn = k_dot(w, fc.frame.m);
            if (wn == 0.0 || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y)) {
                return -1;
            }
            const bool leaving = wn > 0.0;
            *out = leaving;
            const int nu = fc.nu, nv = fc.nv;
            const int iu = interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
            const int iv = interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
            const int cell = fc.cells_first + iu + nu * iv;
            const Candidates c = candidates_of(v, fc, cell, iu, iv, st);
            int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
            Real best = -infinity();
            for (int k = c.begin; k < c.end; ++k) {
                int pid, q0, nq;
                c.at(v, k, &pid, &q0, &nq);
                Real margin = -infinity();
                bool half = false;
                for (int f = q0; f < q0 + nq; ++f) {
                    const int q = c.polygon(v, f);
                    const Vec2* poly = v.vertices + v.poly_vertex_first[q];
                    const int count = v.poly_vertex_first[q + 1] - v.poly_vertex_first[q];
                    margin = max_real(
                        margin, v.edge_lengths ? inside_margin(poly, v.edge_lengths + v.poly_vertex_first[q], count, st)
                                               : inside_margin(poly, count, st));
                    // A strict interior hit resolves the owner in a partition. Boundary
                    // points still need the ordered half-open and settle decisions.
                    if constexpr (StrictInterior) {
                        if (margin > 0) {
                            const int square = face_square_of(fc.frame, w, v.K);
                            return (leaving ? v.out_group_first[pid] : v.in_group_first[pid]) + square;
                        }
                    }
                    half = half || holds_half_open(poly, count, st);
                }
                if (margin >= 0.0) {
                    closed += 1;
                    found = pid;
                }
                if (half) {
                    open += 1;
                    open_piece = pid;
                }
                if (margin > best) {
                    best = margin;
                    best_piece = pid;
                }
            }
            int piece = -1;
            const int larger = nu < nv ? nv : nu;
            if (closed == 1) {
                piece = found;
            } else if (closed > 1 && open == 1) {
                piece = open_piece;
            } else if (best_piece >= 0 && best >= -v.entry_settle / larger) {
                piece = best_piece;
            }
            if (piece < 0) {
                return -1;
            }
            const int square = face_square_of(fc.frame, w, v.K);
            return (leaving ? v.out_group_first[piece] : v.in_group_first[piece]) + square;
        }

        struct PatchScan {
            enum Branch { None, AllFragments, EntryList, Signs };
            Branch branch = None;
            int candidates = 0;
        };
        // PatchSet::find.
        BOLT_HD inline int find_patch(const View& v, int piece, int side, Vec3 point, int entry_piece,
                                      PatchScan* scan = nullptr) {
            const AnswerTables::Piece& pc = v.pieces[piece];
            int fragment = -1;
            const int* mine = v.piece_fragments + pc.fragments_first;
            if (pc.face >= 0) {
                const AnswerTables::EntryList* list = nullptr;
                const int end = pc.entries_first + pc.entries_count;
                if (v.entry_lists_sorted) {
                    int lo = pc.entries_first, hi = end;
                    while (lo < hi) {
                        const int mid = lo + (hi - lo) / 2;
                        if (v.entry_lists[mid].entry < entry_piece)
                            lo = mid + 1;
                        else
                            hi = mid;
                    }
                    if (lo < end && v.entry_lists[lo].entry == entry_piece)
                        list = &v.entry_lists[lo];
                } else {
                    for (int k = pc.entries_first; k < end; ++k) {
                        if (v.entry_lists[k].entry == entry_piece) {
                            list = &v.entry_lists[k];
                            break;
                        }
                    }
                }
                if (list == nullptr || list->count == 0) {
                    if (scan)
                        *scan = {PatchScan::AllFragments, pc.fragments_count};
                    const Vec2 st = face_coords(v.faces[pc.face], point);
                    for (int k = 0; k < pc.fragments_count; ++k) {
                        const AnswerTables::Fragment& f = v.fragments[mine[k]];
                        if (holds_half_open(v.vertices + f.st_first, f.st_count, st)) {
                            fragment = mine[k];
                            break;
                        }
                    }
                    if (fragment < 0) {
                        Real best = infinity();
                        for (int k = 0; k < pc.fragments_count; ++k) {
                            const Real d = k_length(k_sub(v.fragments[mine[k]].centroid, point));
                            if (d < best) {
                                best = d;
                                fragment = mine[k];
                            }
                        }
                    }
                    if (fragment < 0) {
                        return -1;
                    }
                } else {
                    if (scan)
                        *scan = {PatchScan::EntryList, list->count};
                    const int* l = v.entry_fragments + list->first;
                    fragment = l[0];
                    // The first member is also the miss result.
                    if (!v.entry_lists_sorted || list->count > 1) {
                        const Vec2 st = face_coords(v.faces[pc.face], point);
                        for (int k = 0; k < list->count; ++k) {
                            const AnswerTables::Fragment& f = v.fragments[l[k]];
                            if (holds_half_open(v.vertices + f.st_first, f.st_count, st)) {
                                fragment = l[k];
                                break;
                            }
                        }
                    }
                }
            } else {
                if (scan)
                    *scan = {PatchScan::Signs, pc.signs_count};
                // The signs of the point over the piece's crossing planes, then the fragment with these signs.
                const int nc = pc.crossing_count;
                for (int e = pc.signs_first; e < pc.signs_first + pc.signs_count && fragment < 0; ++e) {
                    const signed char* s = v.signs + v.sign_entries[e].signs_first;
                    bool same = true;
                    for (int k = 0; k < nc && same; ++k) {
                        const AnswerTables::Plane& pl = v.planes[v.crossing[pc.crossing_first + k]];
                        const signed char here = k_dot(pl.n, point) - pl.d >= 0.0 ? 1 : -1;
                        same = here == s[k];
                    }
                    if (same) {
                        fragment = v.sign_entries[e].fragment;
                    }
                }
                if (fragment < 0) {
                    int best_planes = 0x7fffffff;
                    Real best_distance = infinity();
                    for (int k = 0; k < pc.fragments_count; ++k) {
                        const AnswerTables::Fragment& f = v.fragments[mine[k]];
                        int differ = 0;
                        for (int c = 0; c < nc; ++c) {
                            const AnswerTables::Plane& pl = v.planes[v.crossing[pc.crossing_first + c]];
                            const signed char here = k_dot(pl.n, point) - pl.d >= 0.0 ? 1 : -1;
                            differ += v.signs[f.signs_first + c] != here ? 1 : 0;
                        }
                        const Real distance = k_length(k_sub(f.centroid, point));
                        if (differ < best_planes || (differ == best_planes && distance < best_distance)) {
                            fragment = mine[k];
                            best_planes = differ;
                            best_distance = distance;
                        }
                    }
                    if (fragment < 0) {
                        return -1;
                    }
                }
            }
            return v.fragments[fragment].patch[side > 0 ? 0 : 1];
        }

        View host_view(const AnswerTables& tables);
        template <bool split_only = false>
        BOLT_HD inline bool answer_law(const View& v, const In& in, const Out& o, int i, int p, const Meeting& m,
                                       const std::uint64_t* w, Vec3 d, Colour carried);

        BOLT_HD inline void finish_event(const Out& o, int i, const Meeting& m, const std::uint64_t* w,
                                         int handle_lines, int lines, int items, Vec3 side_m, int side) {
            o.kind[i] = static_cast<std::uint8_t>(Answer::Kind::EVENT);
            o.point_x[i] = m.point.x;
            o.point_y[i] = m.point.y;
            o.point_z[i] = m.point.z;
            o.word0[i] = w[0];
            o.word1[i] = w[1];
            o.word2[i] = w[2];
            o.word3[i] = w[3];
            o.handle_lines[i] = handle_lines;
            o.lines[i] = lines;
            o.normal_x[i] = side_m.x;
            o.normal_y[i] = side_m.y;
            o.normal_z[i] = side_m.z;
            o.side[i] = side;
            o.key[i] = m.piece;
            o.items[i] = static_cast<std::uint8_t>(items);
            o.status[i] = static_cast<std::uint8_t>(AnswerStatus::DONE);
        }

        BOLT_HD inline void put_item(const Out& o, int i, int k, AnswerItem call, int set_kind, int set_index,
                                     int index, Colour w) {
            const std::size_t s = static_cast<std::size_t>(i) * o.row_items + k;
            o.item_call[s] = static_cast<std::uint8_t>(call);
            o.item_set_kind[s] = static_cast<std::uint8_t>(set_kind);
            o.item_set_index[s] = set_index;
            o.item_index[s] = index;
            o.item_x[s] = w.x;
            o.item_y[s] = w.y;
            o.item_z[s] = w.z;
        }

    }  // namespace answer_kernel
}  // namespace bolt

#include "bolt/unified/answer_surface_kernel.hpp"

namespace bolt {
    namespace answer_kernel {

        template <bool split_only = false>
        BOLT_HD inline void surface_answer(const View& v, const In& in, const Out& o, int i, const Meeting& m, Vec3 d,
                                           bool radiance);

        // The answer to line i: the triangle base's meeting and event, then the formula's row on a uniform patch.
        template <bool split_only = false>
        BOLT_HD inline void answer_one(const View& v, const In& in, const Out& o, int i, int* storage = nullptr) {
            constexpr int ENTER = 0, LEAVE = 2;  // Line::Start; INSIDE = 1
            constexpr int PASS = 0, ENDED = 3;
            o.status[i] = static_cast<std::uint8_t>(AnswerStatus::HOST);
            o.items[i] = 0;
            o.flight[i] = {};
            if (!v.covered || in.collision[i] != 0) {
                o.kind[i] = static_cast<std::uint8_t>(AnswerHost::CELL);
                return;
            }
            const int start = in.start[i];
            const Vec3 d{in.dir_x[i], in.dir_y[i], in.dir_z[i]};
            const Vec3 origin{in.origin_x[i], in.origin_y[i], in.origin_z[i]};
            const bool radiance = in.carries[i] == 1;
            Meeting m;
            if (start == ENTER) {
                const int face = in.face[i];
                const Vec2 st{in.st_x[i], in.st_y[i]};
                const Vec3 q = face_point(v.faces[face], st);
                bool met = false;
                for (int k = v.in_face_first[face]; k < v.in_face_first[face + 1] && !met; ++k) {
                    const int p = v.in_face[k];
                    if (point_in_triangle_2d(st, v.pieces[p].st.data())) {
                        if ((v.pieces[p].flags & AnswerTables::HOST_MEETING) != 0) {
                            o.kind[i] = static_cast<std::uint8_t>(AnswerHost::PIECE);
                            return;
                        }
                        m.kind = Meeting::SURFACE;
                        m.distance = 0.0;
                        m.piece = p;
                        m.back = false;
                        m.face = face;
                        m.st = st;
                        m.point = q;
                        met = true;
                    }
                }
                if (!met) {
                    m = march(v, q, d, -1, storage);
                }
            } else if (start == LEAVE) {
                const std::uint64_t w0 = in.word0[i];
                if ((w0 >> 63) != 0) {
                    o.kind[i] = static_cast<std::uint8_t>(AnswerHost::MEDIUM);
                    return;  // a scatter in a medium
                }
                const int piece = (w0 & (std::uint64_t(1) << 34)) != 0
                                      ? static_cast<int>(w0 & ((std::uint64_t(1) << 24) - 1))
                                      : static_cast<int>(static_cast<std::uint32_t>(w0));
                const AnswerTables::Piece& pc = v.pieces[piece];
                if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                    o.kind[i] = static_cast<std::uint8_t>(AnswerHost::PIECE);
                    return;  // a transmitting or partly covered surface: the body and the chain are the host's
                }
                if (pc.face >= 0) {
                    const AnswerTables::Face& fg = v.faces[pc.face];
                    if (k_dot(d, fg.normal) > 0.0) {
                        m.kind = Meeting::EXIT;
                        m.distance = 0.0;
                        m.face = pc.face;
                        m.st = face_coords(fg, origin);
                        m.point = origin;
                    } else {
                        m = (pc.flags & AnswerTables::TWO_SIDED) != 0 ? march(v, origin, d, pc.plane, storage)
                                                                      : absorbed(0.0);
                    }
                } else {
                    m = march(v, origin, d, pc.plane, storage);
                }
            } else {
                if (in.face[i] >= 0) {
                    o.kind[i] = static_cast<std::uint8_t>(AnswerHost::ON_FACE);
                    return;  // start_on_face: the host's
                }
                m = march(v, origin, d, -1, storage);
            }
            if (m.kind == Meeting::HOST) {
                o.kind[i] = static_cast<std::uint8_t>(AnswerHost::PIECE);
                return;
            }
            o.distance[i] = m.distance;
            o.handle_lines[i] = -1;
            o.lines[i] = 0;
            if (m.kind == Meeting::ABSORBED) {
                o.kind[i] = ENDED;
                o.status[i] = static_cast<std::uint8_t>(AnswerStatus::DONE);
                return;
            }
            if (m.kind == Meeting::EXIT) {
                o.kind[i] = PASS;
                o.face[i] = m.face;
                o.st_x[i] = m.st.x;
                o.st_y[i] = m.st.y;
                o.point_x[i] = m.point.x;
                o.point_y[i] = m.point.y;
                o.point_z[i] = m.point.z;
                o.dir_x[i] = d.x;
                o.dir_y[i] = d.y;
                o.dir_z[i] = d.z;
                o.weight_x[i] = in.weight_x[i];
                o.weight_y[i] = in.weight_y[i];
                o.weight_z[i] = in.weight_z[i];
                o.status[i] = static_cast<std::uint8_t>(AnswerStatus::DONE);
                return;
            }
            surface_answer<split_only>(v, in, o, i, m, d, radiance);
        }

        template <bool split_only>
        BOLT_HD inline void surface_answer(const View& v, const In& in, const Out& o, int i, const Meeting& m, Vec3 d,
                                           bool radiance) {
            constexpr int PRIVATE = 2, PRODUCT = 3;
            // SURFACE: the triangle kind's event.
            const AnswerTables::Piece& pc = v.pieces[m.piece];
            if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                o.kind[i] = static_cast<std::uint8_t>(AnswerHost::PIECE);
                return;
            }
            std::uint64_t w[4];
            pack_surface(pc, m.piece, m.back, m.point, d, radiance, m.distance, w);
            const Vec3 side_m = m.back ? k_mul(-1.0f, pc.frame.m) : pc.frame.m;
            const int side = m.back ? -1 : 1;
            int lines = pc.lines;
            int handle_lines = -1;
            int items = 0;
            if (v.formula) {
                const Colour carried = Colour{in.weight_x[i], in.weight_y[i], in.weight_z[i]};
                int entry_piece = -1;
                if (pc.face >= 0) {
                    bool leaves = false;
                    const int e = locate(v, pc.face, face_coords(v.faces[pc.face], m.point), d, &leaves);
                    entry_piece = e < 0 ? -1 : leaves ? v.out_ref_piece[e] : v.in_ref_piece[e];
                }
                const int p = find_patch(v, m.piece, side, m.point, entry_piece);
                if (p >= 0 && !v.patches[p].uniform && !v.patches[p].box && v.laws.numbers &&
                    answer_law<split_only>(v, in, o, i, p, m, w, d, carried)) {
                    return;
                }
                if (p >= 0) {
                    const AnswerTables::Patch& patch = v.patches[p];
                    if (!patch.uniform || patch.box) {
                        if (!patch.box && o.surface.stride != 0) {
                            store_surface(o, i, p, m, w, pc.lines, surface_inputs(v, m.piece, w));
                        }
                        o.kind[i] = static_cast<std::uint8_t>(AnswerHost::LAW);
                        return;  // unsupported law or a medium box
                    }
                    handle_lines = lines;
                    lines = 0;
                    if constexpr (split_only) {
                        finish_event(o, i, m, w, handle_lines, lines, 0, side_m, side);
                        return;
                    }
                    const Colour rho = surface_colour(v, m.piece, m.point);
                    if (!radiance) {
                        if (in.beam[i] != 0 && !v.deposit_hit) {
                            o.kind[i] = static_cast<std::uint8_t>(AnswerHost::BEAM);
                            return;  // the footprint's shares: the host's
                        }
                        const Real share = 1.0f;
                        put_item(o, i, items++, AnswerItem::ADD, PRIVATE, 0, patch.leaving_first,
                                 k_mul(share, hadamard(rho, carried)));
                        put_item(o, i, items++, AnswerItem::INCIDENT, PRIVATE, 0, patch.leaving_first,
                                 k_mul(share, carried));
                    } else {
                        const Real PI_ = static_cast<Real>(3.14159265358979323846);
                        const Real phi = 1.0f;
                        o.flight[i] = {patch.chart, true, false};
                        const Vec3 off = k_sub(m.point, patch.centroid);
                        const Real dx = k_dot(off, patch.t1);
                        const Real dy = k_dot(off, patch.t2);
                        const Colour weight = k_mul(phi / PI_, hadamard(rho, carried));
                        put_item(o, i, items++, AnswerItem::ADD, PRODUCT, v.product_field, patch.arriving_first,
                                 weight);
                        if (v.order > 0 && (dx != 0.0 || dy != 0.0)) {
                            put_item(o, i, items++, AnswerItem::ADD, PRODUCT, v.product_slopes,
                                     2 * patch.arriving_first, k_mul(dx, weight));
                            put_item(o, i, items++, AnswerItem::ADD, PRODUCT, v.product_slopes,
                                     2 * patch.arriving_first + 1, k_mul(dy, weight));
                        }
                    }
                }
            }
            finish_event(o, i, m, w, handle_lines, lines, items, side_m, side);
        }

    }  // namespace answer_kernel
}  // namespace bolt

#include "bolt/unified/answer_law_rows.hpp"
