// The walk of an in-entry on the device (private to frontend/triangles/optix), run by the OptiX programs
// (walk_programs.cu), whose trace gives the search for the nearest piece (march's `find`, PieceTree::nearest on
// the host): build_field.cpp's walk over triangle_region.cpp's answer (region_content.cpp's enter, leave and march with
// partly covered surfaces, region_medium.cpp's flight and scattering), the entry locator (unified/locate.cpp) and the
// lines of every surface the kind builds: a Lambert surface, a mirror, a smooth and a frosted dielectric, the
// metallic-roughness law, with a clear coat, a coverage, a base colour texture and the shading normal of vertex normals
// or a normal map (surface_event.cpp, material/), each written in the same operations in the
// same order, so that a line gives the same numbers as on the host. The literals keep their type: an expression the
// host evaluates in double precision (a Real against a double literal) is evaluated in double precision here, and
// rounded where the host rounds. The exceptions: the cosine and sine of an angle (the direction maps, the GGX visible
// normal's and the law's draws' azimuths, the phase function's azimuth) are the device's own (real_trig.cuh), which
// differ from the host's C library's by rounding; the arc tangent of the direction maps and the exponential of a
// body's volume are evaluated in double precision and rounded, the host's are its C library's single-precision
// functions. The logarithm of a flight is double precision on both.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "real_trig.cuh"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr Real PI_REAL = 3.14159265358979323846f;
        constexpr Real REAL_EPSILON = std::numeric_limits<Real>::epsilon();
        constexpr Real REAL_INFINITY = std::numeric_limits<Real>::infinity();
        // The fixed point of a two-sided surface's barycentric coordinates (surface_event.cpp).
        constexpr Real FIXED_ONE = 2147483648.0f;
        constexpr std::uint64_t PURPOSE_DIRECTION_U = 4, PURPOSE_DIRECTION_V = 5, PURPOSE_FLIGHT = 6, PURPOSE_LOBE = 7,
                                PURPOSE_ONE_LINE = 15;

        // --- core/vec.hpp ---
        __device__ __forceinline__ V3 add(V3 a, V3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        __device__ __forceinline__ V3 sub(V3 a, V3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        __device__ __forceinline__ V3 mul(Real s, V3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }
        __device__ __forceinline__ V3 times(V3 a, V3 b) {
            return {a.x * b.x, a.y * b.y, a.z * b.z};
        }
        __device__ __forceinline__ Real dot(V3 a, V3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        __device__ __forceinline__ V3 cross(V3 a, V3 b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        __device__ __forceinline__ Real length(V3 a) {
            return sqrtf(dot(a, a));
        }
        __device__ __forceinline__ Real component(V3 a, int i) {
            return i == 0 ? a.x : i == 1 ? a.y : a.z;
        }
        __device__ __forceinline__ V2 add(V2 a, V2 b) {
            return {a.x + b.x, a.y + b.y};
        }
        __device__ __forceinline__ V2 sub(V2 a, V2 b) {
            return {a.x - b.x, a.y - b.y};
        }
        __device__ __forceinline__ V2 mul(Real s, V2 a) {
            return {s * a.x, s * a.y};
        }
        __device__ __forceinline__ Real dot(V2 a, V2 b) {
            return a.x * b.x + a.y * b.y;
        }
        __device__ __forceinline__ Real cross(V2 a, V2 b) {
            return a.x * b.y - a.y * b.x;
        }
        // std::max and std::min of two Reals (the same operand on a tie and on a NaN).
        __device__ __forceinline__ Real real_max(Real a, Real b) {
            return a < b ? b : a;
        }
        __device__ __forceinline__ Real real_min(Real a, Real b) {
            return b < a ? b : a;
        }
        // build_field.cpp's largest: std::max of the three channels.
        __device__ __forceinline__ Real largest(V3 c) {
            return real_max(real_max(c.x, c.y), c.z);
        }

        // --- core/keyed.hpp ---
        __device__ __forceinline__ std::uint64_t mix64(std::uint64_t z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }
        __device__ __forceinline__ Real keyed_uniform(std::uint64_t stream, std::uint64_t sample, std::uint64_t event,
                                                      std::uint64_t purpose) {
            std::uint64_t h = mix64(stream);
            h = mix64(h ^ sample);
            h = mix64(h ^ event);
            h = mix64(h ^ purpose);
            constexpr int bits = std::numeric_limits<Real>::digits;
            constexpr Real scale = Real(1) / static_cast<Real>(std::uint64_t(1) << bits);
            return static_cast<Real>(h >> (64 - bits)) * scale;
        }

        // The direction maps' functions (see the head of the file).
        __device__ __forceinline__ Real real_atan2(Real y, Real x) {
            return atan2f(y, x);
        }
        __device__ __forceinline__ Real real_exp(Real x) {
            return expf(x);
        }

        // --- core/squares.hpp ---
        __device__ V2 square_to_disc(V2 s) {
            const Real a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
            if (a == 0.0f && b == 0.0f) {
                return {0.0f, 0.0f};
            }
            Real r, phi;
            if (fabsf(a) > fabsf(b)) {
                r = a;
                phi = (PI_REAL / 4.0f) * (b / a);
            } else {
                r = b;
                phi = PI_REAL / 2.0f - (PI_REAL / 4.0f) * (a / b);
            }
            return {r * real_cos(phi), r * real_sin(phi)};
        }

        __device__ V2 disc_to_square(V2 d) {
            const Real r = sqrtf(d.x * d.x + d.y * d.y);
            if (r == 0.0f) {
                return {0.5f, 0.5f};
            }
            Real phi = real_atan2(d.y, d.x);
            if (phi < -PI_REAL / 4.0f) {
                phi += 2.0f * PI_REAL;
            }
            Real a, b;
            if (phi < PI_REAL / 4.0f) {
                a = r;
                b = phi * a / (PI_REAL / 4.0f);
            } else if (phi < 3.0f * PI_REAL / 4.0f) {
                b = r;
                a = -(phi - PI_REAL / 2.0f) * b / (PI_REAL / 4.0f);
            } else if (phi < 5.0f * PI_REAL / 4.0f) {
                a = -r;
                b = (phi - PI_REAL) * a / (PI_REAL / 4.0f);
            } else {
                b = -r;
                a = -(phi - 3.0f * PI_REAL / 2.0f) * b / (PI_REAL / 4.0f);
            }
            return {Real(0.5f * (a + 1.0f)), Real(0.5f * (b + 1.0f))};
        }

        // square_direction about the frame (t1, t2, m).
        __device__ V3 square_direction(V3 t1, V3 t2, V3 m, V2 s) {
            const V2 d = square_to_disc(s);
            const Real z = sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - d.x * d.x - d.y * d.y)));
            return add(add(mul(d.x, t1), mul(d.y, t2)), mul(z, m));
        }

        __device__ __forceinline__ int interval_of(Real t, int n) {
            const int i = static_cast<int>(floorf(t * n));
            return i < 0 ? 0 : (n - 1 < i ? n - 1 : i);
        }

        __device__ int face_square_of(const Face& f, V3 w, int K) {
            const V2 s = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
            return interval_of(s.x, K) + K * interval_of(s.y, K);
        }

        // --- geometry/polygon.cpp ---
        __device__ __forceinline__ Real orient(V2 a, V2 b, V2 p) {
            const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
            if (forward) {
                return cross(sub(b, a), sub(p, a));
            }
            return -cross(sub(a, b), sub(p, b));
        }

        __device__ bool holds_half_open(const V2* v, int n, V2 p) {
            if (n < 3) {
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const V2 a = v[i], b = v[(i + 1) % n];
                const V2 e = sub(b, a);
                if (e.x == 0.0f && e.y == 0.0f) {
                    continue;
                }
                const Real o = orient(a, b, p);
                if (o > 0.0f) {
                    continue;
                }
                if (o < 0.0f) {
                    return false;
                }
                if (!(e.y < 0.0f || (e.y == 0.0f && e.x > 0.0f))) {
                    return false;
                }
            }
            return true;
        }

        __device__ Real inside_margin(const V2* v, int n, V2 p) {
            Real m = REAL_INFINITY;
            for (int i = 0; i < n; ++i) {
                const V2 a = v[i], b = v[(i + 1) % n];
                const V2 e = sub(b, a);
                const Real len = sqrtf(dot(e, e));
                if (len == 0.0f) {
                    continue;
                }
                m = real_min(m, orient(a, b, p) / len);
            }
            return m;
        }

        // --- unified/locate.cpp: EntryLocator::find ---
        __device__ int locate(const Cell& S, Real entry_settle, int face, V2 st, V3 w) {
            const Face& fc = S.faces[face];
            const Real wn = dot(w, fc.m);
            if (wn == 0.0f || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y)) {
                return -1;
            }
            const bool leaving = wn > 0.0f;
            const int nu = fc.nu, nv = fc.nv;
            const int iu = interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
            const int iv = interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
            const int cell = fc.cell_first + iu + nu * iv;
            int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
            Real best = -REAL_INFINITY;
            for (int k = S.cell_start[cell]; k < S.cell_start[cell + 1]; ++k) {
                const int pid = S.cell_pieces[k];
                const EntryPiece& ep = S.entry_pieces[pid];
                Real margin = -REAL_INFINITY;
                bool half = false;
                for (int q = ep.polygon_first; q < ep.polygon_first + ep.polygon_count; ++q) {
                    const V2* v = S.vertices + S.polygon_start[q];
                    const int n = S.polygon_start[q + 1] - S.polygon_start[q];
                    margin = real_max(margin, inside_margin(v, n, st));
                    half = half || holds_half_open(v, n, st);
                }
                if (margin >= 0.0f) {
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
            if (closed == 1) {
                piece = found;
            } else if (closed > 1 && open == 1) {
                piece = open_piece;
            } else if (best_piece >= 0 && best >= -entry_settle / (nu < nv ? nv : nu)) {
                piece = best_piece;
            }
            if (piece < 0) {
                return -1;
            }
            const int square = face_square_of(fc, w, S.K);
            const EntryPiece& ep = S.entry_pieces[piece];
            return (leaving ? ep.out_first : ep.in_first) + square;
        }

        // --- unified/geometry: FaceGeometry and ray_exit ---
        __device__ __forceinline__ V3 face_point(const Face& f, V2 st) {
            return add(add(f.origin, mul(st.x, f.eu)), mul(st.y, f.ev));
        }
        __device__ __forceinline__ V2 face_coords(const Face& f, V3 x) {
            const V3 r = sub(x, f.origin);
            return {dot(r, f.eu) / dot(f.eu, f.eu), dot(r, f.ev) / dot(f.ev, f.ev)};
        }

        struct RayExit {
            Real distance;
            int face;
            V2 st;
            V3 point;
        };

        __device__ bool ray_exit(const Cell& S, V3 o, V3 d, RayExit& out) {
            bool found = false;
            Real best = REAL_INFINITY;
            for (int f = 0; f < S.face_count; ++f) {
                const Face& face = S.faces[f];
                const V3 m = face.normal;
                const Real dn = dot(d, m);
                if (!(dn > 0.0f)) {
                    continue;
                }
                const Real t = dot(sub(face.origin, o), m) / dn;
                if (t < best) {
                    best = t;
                    out.distance = t;
                    out.face = f;
                    found = true;
                }
            }
            if (found) {
                const Face& face = S.faces[out.face];
                out.point = add(o, mul(out.distance, d));
                out.st = face_coords(face, out.point);
            }
            return found;
        }

        __device__ bool point_in_triangle_2d(V2 q, V2 c0, V2 c1, V2 c2) {
            const Real area = cross(sub(c1, c0), sub(c2, c0));
            const Real sign = area > 0.0f ? 1.0f : -1.0f;
            const V2 c[3] = {c0, c1, c2};
            for (int k = 0; k < 3; ++k) {
                const V2 a = c[k], b = c[(k + 1) % 3];
                if (sign * cross(sub(b, a), sub(q, a)) < 0.0f) {
                    return false;
                }
            }
            return area != 0.0f;
        }

        // --- frontend/common/triangle_barycentric.hpp ---
        __device__ V2 triangle_barycentric(V3 p0, V3 p1, V3 p2, V3 x) {
            const V3 e1 = sub(p1, p0), e2 = sub(p2, p0), r = sub(x, p0);
            const V3 n = cross(e1, e2);
            const Real nn = dot(n, n), d11 = dot(e1, e1), d22 = dot(e2, e2);
            const Real eps = REAL_EPSILON;
            if (nn > 36.0f * eps * eps * d11 * d22) {
                return {dot(cross(r, e2), n) / nn, dot(cross(e1, r), n) / nn};
            }
            if (d11 >= d22) {
                if (!(d11 > 0.0f)) {
                    return {0.0f, 0.0f};
                }
                const Real t = dot(r, e1) / d11, lambda = dot(e2, e1) / d11, s = 1.0f / (1.0f + lambda * lambda);
                return {t * s, lambda * t * s};
            }
            const Real t = dot(r, e2) / d22, lambda = dot(e1, e2) / d22, s = 1.0f / (1.0f + lambda * lambda);
            return {lambda * t * s, t * s};
        }

        // --- scene/texture.cpp, frontend/triangles/texture_channel.cpp ---
        __device__ __forceinline__ long wrapped(long i, long n, int mode) {
            switch (mode) {
                case WRAP_CLAMP:
                    return i < 0 ? 0 : i >= n ? n - 1 : i;
                case WRAP_MIRROR: {
                    const long m = ((i % (2 * n)) + 2 * n) % (2 * n);
                    return m < n ? m : 2 * n - 1 - m;
                }
                default:
                    return ((i % n) + n) % n;
            }
        }
        __device__ __forceinline__ unsigned char texel_byte(const Run& R, const Texture& t, long i, long j, int c) {
            const int x = static_cast<int>(wrapped(i, t.width, t.wrap_u));
            const int y = static_cast<int>(wrapped(j, t.height, t.wrap_v));
            return R.texels[t.first + (static_cast<long long>(y) * t.width + x) * t.channels + c];
        }
        // The channels a surface reads of a texture as numbers (texture_channel.hpp, Channel).
        constexpr int RED = 0, GREEN = 1, BLUE = 2, ALPHA = 3;
        // texture_channel: the channel's bytes as they are, filtered and wrapped as the texture says.
        __device__ Real texture_channel(const Run& R, const Texture& t, V2 uv, int channel) {
            const int c = channel == RED     ? 0
                          : channel == GREEN ? (t.channels >= 3 ? 1 : 0)
                          : channel == BLUE  ? (t.channels >= 3 ? 2 : 0)
                                             : (t.channels == 4   ? 3
                                                : t.channels == 2 ? 1
                                                                  : -1);
            if (c < 0) {
                return 1.0f;
            }
            const auto texel = [&](long i, long j) {
                return static_cast<Real>(static_cast<Real>(texel_byte(R, t, i, j, c)) / 255.0f);
            };
            const Real x = uv.x * static_cast<Real>(t.width), y = uv.y * static_cast<Real>(t.height);
            if (t.nearest) {
                return texel(static_cast<long>(floorf(x)), static_cast<long>(floorf(y)));
            }
            const Real fx = x - 0.5f, fy = y - 0.5f;
            const long i = static_cast<long>(floorf(fx)), j = static_cast<long>(floorf(fy));
            const Real ax = fx - static_cast<Real>(i), ay = fy - static_cast<Real>(j);
            return (1.0f - ay) * ((1.0f - ax) * texel(i, j) + ax * texel(i + 1, j)) +
                   ay * ((1.0f - ax) * texel(i, j + 1) + ax * texel(i + 1, j + 1));
        }
        // texture_colour: the texels' sRGB codes decoded to linear before the filter.
        __device__ V3 texture_colour(const Run& R, const Texture& t, V2 uv) {
            const auto texel = [&](long i, long j) {
                const Real r = R.srgb[texel_byte(R, t, i, j, 0)];
                return t.channels < 3 ? V3{r, r, r}
                                      : V3{r, R.srgb[texel_byte(R, t, i, j, 1)], R.srgb[texel_byte(R, t, i, j, 2)]};
            };
            const Real x = uv.x * static_cast<Real>(t.width), y = uv.y * static_cast<Real>(t.height);
            if (t.nearest) {
                return texel(static_cast<long>(floorf(x)), static_cast<long>(floorf(y)));
            }
            const Real fx = x - 0.5f, fy = y - 0.5f;
            const long i = static_cast<long>(floorf(fx)), j = static_cast<long>(floorf(fy));
            const Real ax = fx - static_cast<Real>(i), ay = fy - static_cast<Real>(j);
            const V3 a = texel(i, j), b = texel(i + 1, j), c = texel(i, j + 1), d = texel(i + 1, j + 1);
            return add(add(add(mul((1.0f - ay) * (1.0f - ax), a), mul((1.0f - ay) * ax, b)), mul(ay * (1.0f - ax), c)),
                       mul(ay * ax, d));
        }

        // --- frontend/triangles/region_content.cpp ---
        enum class Kind { SURFACE, EXIT, ABSORBED };

        struct Meeting {
            Kind kind;
            Real distance;
            int piece;
            bool back;
            int face;
            V2 st;
            V3 point;
            // Fine content (Answer::Fine): the alpha-tested surfaces the line looked past, whether the one met is one.
            int holes;
            bool board;
        };

        __device__ __forceinline__ Meeting absorbed(Real distance) {
            Meeting m{};
            m.kind = Kind::ABSORBED;
            m.distance = distance;
            m.piece = -1;
            m.face = -1;
            return m;
        }

        // The texture coordinates of a point of the cell's frame on the piece's triangle (surface_event.cpp, uv_at).
        __device__ V2 uv_at(const Cell& S, const Parent& t, V3 point) {
            const V2 b = triangle_barycentric(t.p0, t.p1, t.p2, add(point, S.origin));
            const Real w0 = 1.0f - b.x - b.y;
            return add(add(mul(w0, t.uv0), mul(b.x, t.uv1)), mul(b.y, t.uv2));
        }

        // coverage_at (13.5): 1 for an opaque surface; the coverage of the factor times the texture's alpha.
        __device__ Real coverage_at(const Run& R, const Cell& S, const Piece& pc, V3 point) {
            const Material& m = S.materials[pc.material];
            if (m.alpha_mode == ALPHA_OPAQUE) {
                return 1.0f;
            }
            Real alpha = m.alpha_factor;
            if (m.alpha_texture >= 0) {
                alpha = m.alpha_factor *
                        texture_channel(R, R.textures[m.alpha_texture], uv_at(S, S.parents[pc.parent], point), ALPHA);
            }
            if (m.alpha_mode == ALPHA_MASK) {
                return alpha >= m.alpha_cutoff ? 1.0f : 0.0f;
            }
            return alpha < Real(0.0f) ? Real(0.0f) : (Real(1.0f) < alpha ? Real(1.0f) : alpha);
        }

        // The piece is there at the point: not a partly covered one of coverage 0.
        __device__ __forceinline__ bool there(const Run& R, const Cell& S, int piece, V3 point) {
            const Piece& pc = S.pieces[piece];
            return !(pc.flags & PARTIAL) || coverage_at(R, S, pc, point) > 0.0f;
        }
        __device__ __forceinline__ int fine(const Cell& S, int piece) {
            return (S.pieces[piece].flags & FINE) ? 1 : 0;
        }

        // The positions k of the face's in_face list that a point's pieces lie among, in the list's order
        // (in_face_grid.hpp): those of the point's cell of the face's grid, or the whole list for a point far off it.
        struct InFaceRun {
            const int* at;
            int first, last;
        };
        __device__ __forceinline__ int grid_cell(Real x, Real lo, Real scale, int n) {
            const Real c = floorf((x - lo) * scale);
            if (!(c > Real(0))) {
                return 0;
            }
            return c > static_cast<Real>(n - 1) ? n - 1 : static_cast<int>(c);
        }
        __device__ InFaceRun in_face_run(const Cell& S, int face, V2 q) {
            const InGrid& g = S.in_grids[face];
            if (!(q.x >= g.near_lo.x && q.x <= g.near_hi.x && q.y >= g.near_lo.y && q.y <= g.near_hi.y)) {
                return {nullptr, S.in_face_start[face], S.in_face_start[face + 1]};
            }
            const int c =
                g.first + grid_cell(q.x, g.lo.x, g.scale.x, g.nu) + g.nu * grid_cell(q.y, g.lo.y, g.scale.y, g.nv);
            return {S.in_grid, S.in_grid_start[c], S.in_grid_start[c + 1]};
        }

        // region_content.cpp's enter, leave and march, split at their one search for the nearest piece, so that the
        // walk (walk_lines) holds one trace. `ask` is what a line decides before the search: SEARCH, with the exit's
        // distance `to_exit` (the search's bound), or a meeting found without it: an entering line's in-face piece
        // `piece` (MET_IN_FACE), the face a line leaving a face's piece goes out by (LEFT_BY_FACE), an absorption at
        // distance 0 (ABSORBED_AT_ONCE). `holes` counts the alpha-tested surfaces looked past.
        constexpr int SEARCH = 0, MET_IN_FACE = 1, LEFT_BY_FACE = 2, ABSORBED_AT_ONCE = 3;

        // The line's origin of the search: the entering point on its face, or where it leaves from.
        __device__ __forceinline__ V3 search_origin(const Cell& S, const Pending& p) {
            return p.enter ? face_point(S.faces[p.face], p.st) : p.origin;
        }
        // The plane the search skips: the one of the piece a line leaves (none for an entering or a scattered line).
        __device__ __forceinline__ int search_skip(const Cell& S, const Pending& p) {
            return p.enter || p.scatter ? -1 : S.pieces[p.piece].plane;
        }

        __device__ int ask(const Run& R, const Cell& S, const Pending& p, int* piece, int* holes, Real* to_exit) {
            const V3 o = search_origin(S, p);
            if (p.enter) {
                const InFaceRun run = in_face_run(S, p.face, p.st);
                for (int j = run.first; j < run.last; ++j) {
                    const int i = S.in_face[run.at ? run.at[j] : j];
                    const Piece& pc = S.pieces[i];
                    if (point_in_triangle_2d(p.st, pc.s0, pc.s1, pc.s2)) {
                        if (!there(R, S, i, o)) {
                            *holes += fine(S, i);
                            continue;
                        }
                        *piece = i;
                        return MET_IN_FACE;
                    }
                }
            } else if (!p.scatter) {
                const Piece& pc = S.pieces[p.piece];
                if (pc.face >= 0) {
                    if (dot(p.direction, S.faces[pc.face].normal) > 0.0f) {
                        return LEFT_BY_FACE;
                    }
                    if (!(pc.flags & TWO_SIDED)) {
                        return ABSORBED_AT_ONCE;
                    }
                }
            }
            RayExit ex;
            if (!ray_exit(S, o, p.direction, ex)) {
                return ABSORBED_AT_ONCE;
            }
            *to_exit = real_max(Real(0.0f), ex.distance);
            return SEARCH;
        }

        // The meeting `ask` found without the search.
        __device__ Meeting met_at_once(const Cell& S, const Pending& p, int outcome, int piece, int holes) {
            if (outcome == MET_IN_FACE) {
                Meeting m{};
                m.kind = Kind::SURFACE;
                m.distance = 0.0f;
                m.piece = piece;
                m.back = false;
                m.face = p.face;
                m.st = p.st;
                m.point = face_point(S.faces[p.face], p.st);
                m.holes = holes;
                m.board = fine(S, piece) != 0;
                return m;
            }
            if (outcome == LEFT_BY_FACE) {
                const int face = S.pieces[p.piece].face;
                Meeting m{};
                m.kind = Kind::EXIT;
                m.distance = 0.0f;
                m.piece = -1;
                m.face = face;
                m.st = face_coords(S.faces[face], p.origin);
                m.point = p.origin;
                return m;
            }
            Meeting m = absorbed(0.0f);
            m.holes = holes;
            return m;
        }

        // The meeting of the search's answer: the piece `hit` at `best` (one that is there), or at the exit (`hit`
        // -1) a surface lying in the exit's face met from behind, or the exit. `asked` the holes `ask` counted,
        // `holes` those the search looked past (an absorption keeps only the former, as enter's march does).
        __device__ Meeting met_by_search(const Run& R, const Cell& S, V3 o, V3 d, int hit, Real best, int asked,
                                         int holes) {
            const auto absorbed_with = [&](Real distance) {
                Meeting m = absorbed(distance);
                m.holes = asked;
                return m;
            };
            if (hit >= 0) {
                const Piece& pc = S.pieces[hit];
                const bool back = dot(d, pc.m) > 0.0f;
                if (back && !(pc.flags & TWO_SIDED)) {
                    return absorbed_with(best);
                }
                Meeting m{};
                m.kind = Kind::SURFACE;
                m.distance = best;
                m.piece = hit;
                m.back = back;
                m.face = -1;
                m.point = add(o, mul(best, d));
                m.holes = holes + asked;
                m.board = fine(S, hit) != 0;
                return m;
            }
            // The exit again (ask found it: the same numbers).
            RayExit ex;
            ray_exit(S, o, d, ex);
            const Real to_exit = real_max(Real(0.0f), ex.distance);
            const InFaceRun run = in_face_run(S, ex.face, ex.st);
            for (int j = run.first; j < run.last; ++j) {
                const int i = S.in_face[run.at ? run.at[j] : j];
                const Piece& pc = S.pieces[i];
                if (pc.flags & BACK_ACROSS) {
                    continue;
                }
                if (point_in_triangle_2d(ex.st, pc.s0, pc.s1, pc.s2)) {
                    if (!there(R, S, i, ex.point)) {
                        holes += fine(S, i);
                        continue;
                    }
                    if (!(pc.flags & TWO_SIDED)) {
                        return absorbed_with(to_exit);
                    }
                    Meeting m{};
                    m.kind = Kind::SURFACE;
                    m.distance = to_exit;
                    m.piece = i;
                    m.back = true;
                    m.face = ex.face;
                    m.st = ex.st;
                    m.point = ex.point;
                    m.holes = holes + asked;
                    m.board = fine(S, i) != 0;
                    return m;
                }
            }
            Meeting m{};
            m.kind = Kind::EXIT;
            m.distance = to_exit;
            m.piece = -1;
            m.face = ex.face;
            m.st = ex.st;
            m.point = ex.point;
            m.holes = holes + asked;
            return m;
        }

        // --- core/vec.hpp, core/frame.hpp, material/shading.cpp ---
        struct Frame {
            V3 t1, t2, m;
        };
        __device__ __forceinline__ V3 normalize(V3 a) {
            return mul(1.0f / length(a), a);
        }
        __device__ __forceinline__ V3 square_direction(const Frame& f, V2 s) {
            return square_direction(f.t1, f.t2, f.m, s);
        }
        // gltf.hpp: side_frame.
        __device__ __forceinline__ Frame side_frame(const Frame& front, bool back) {
            return back ? Frame{front.t1, mul(-1.0f, front.t2), mul(-1.0f, front.m)} : front;
        }
        __device__ Frame frame_about_normal(V3 n) {
            const V3 helper = fabsf(n.x) < 0.5f ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f};
            const V3 t1 = normalize(cross(helper, n));
            return {t1, cross(n, t1), n};
        }
        __device__ V3 raised_normal(const Run& R, V3 n_g, V3 n, V3 wo) {
            const Real iz = dot(wo, n_g);
            const Real t = real_min(R.raise_fraction * iz, R.raise_height);
            const V3 r = sub(mul(2.0f * dot(n, wo), n), wo);
            if (dot(r, n_g) >= t) {
                return n;
            }
            const V3 across = sub(n, mul(dot(n, n_g), n_g));
            const Real len = length(across);
            if (!(len > 0.0f)) {
                return n;
            }
            const V3 x = mul(1.0f / len, across);
            const Real ix = dot(wo, x);
            const Real a = ix * ix + iz * iz, b = 2.0f * (a + iz * t), c = (iz + t) * (iz + t);
            const Real root = sqrtf(real_max(Real(0.0f), static_cast<Real>(b * b - 4.0f * a * c)));
            const Real nz2 = ix >= 0.0f ? (b - root) / (4.0f * a) : (b + root) / (4.0f * a);
            const Real nz = sqrtf(real_max(Real(0.0f), nz2));
            const Real nx = sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - nz2)));
            return normalize(add(mul(nx, x), mul(nz, n_g)));
        }
        // shading_normals: `diffuse` (glossy = false) or `glossy`.
        __device__ V3 shading_normal(const Run& R, V3 n_g, V3 n_s, V3 wo, bool glossy) {
            V3 n = dot(n_s, n_g) < 0.0f ? mul(-1.0f, n_s) : n_s;
            const Real bend = R.bend_cosine;
            const Real cos_o = dot(wo, n);
            if (cos_o < 0.0f) {
                const V3 q = normalize(sub(n, mul(cos_o, wo)));
                n = normalize(add(mul(bend, wo), mul(sqrtf(1.0f - bend * bend), q)));
            }
            return glossy ? raised_normal(R, n_g, n, wo) : n;
        }
        __device__ __forceinline__ bool same_side(V3 n_g, V3 n_lobe, V3 w) {
            return (dot(w, n_g) > 0.0f) == (dot(w, n_lobe) > 0.0f);
        }

        // --- material/dielectric.cpp ---
        __device__ Real fresnel_dielectric(Real cos_i, Real n_i, Real n_t) {
            const Real sin_t2 = (1.0f - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
            if (sin_t2 > 1.0f) {
                return 1.0f;
            }
            const Real cos_t = sqrtf(1.0f - sin_t2);
            const Real rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
            const Real rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
            return 0.5f * (rs * rs + rp * rp);
        }
        struct Interface {
            Real fresnel;
            bool total;
            V3 reflected, refracted;
        };
        __device__ Interface dielectric_interface(V3 d, V3 n, Real n_i, Real n_t) {
            Interface out{1.0f, false, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
            const Real cos_i = -dot(d, n);
            out.reflected = add(d, mul(2.0f * cos_i, n));
            const Real eta = n_t / n_i;
            const Real sin_t2 = (1.0f - cos_i * cos_i) / (eta * eta);
            if (sin_t2 > 1.0f) {
                out.total = true;
                out.fresnel = 1.0f;
                return out;
            }
            const Real cos_t = sqrtf(1.0f - sin_t2);
            out.fresnel = fresnel_dielectric(cos_i, n_i, n_t);
            out.refracted = normalize(add(mul(1.0f / eta, d), mul(cos_i / eta - cos_t, n)));
            return out;
        }
        // Beer-Lambert's expf(-sigma l) a channel (see the head of the file for exp).
        __device__ V3 volume_factor(const Material& m, Real length) {
            return {real_exp(-m.attenuation.x * length), real_exp(-m.attenuation.y * length),
                    real_exp(-m.attenuation.z * length)};
        }
        // refraction_weight for a line that carries flux (the builder's lines carry light, never radiance).
        __device__ V3 refraction_weight(V3 rho) {
            const Real k = 1.0f;
            return {k * sqrtf(rho.x), k * sqrtf(rho.y), k * sqrtf(rho.z)};
        }

        // --- material/normal_map.cpp ---
        struct TangentFrame {
            V3 t, b, n;
            bool valid;
        };
        __device__ TangentFrame tangent_frame(V3 n, V3 tangent, Real sign, const Parent& tri) {
            TangentFrame f{};
            f.n = n;
            V3 t;
            Real handed = 1.0f;
            if (dot(tangent, tangent) > 0.0f) {
                t = tangent;
                handed = sign < 0.0f ? -1.0f : 1.0f;
            } else {
                const V3 e1 = sub(tri.p1, tri.p0), e2 = sub(tri.p2, tri.p0);
                const V2 d1 = sub(tri.uv1, tri.uv0), d2 = sub(tri.uv2, tri.uv0);
                const Real det = d1.x * d2.y - d2.x * d1.y;
                if (det == 0.0f) {
                    return f;
                }
                t = mul(1.0f / det, sub(mul(d2.y, e1), mul(d1.y, e2)));
                const V3 up = mul(-1.0f / det, add(mul(-d2.x, e1), mul(d1.x, e2)));
                const V3 across = cross(n, sub(t, mul(dot(n, t), n)));
                handed = dot(across, up) < 0.0f ? -1.0f : 1.0f;
            }
            const V3 along = sub(t, mul(dot(n, t), n));
            const Real l2 = dot(along, along);
            if (!(l2 > 0.0f)) {
                return f;
            }
            f.t = mul(1.0f / sqrtf(l2), along);
            f.b = mul(handed, cross(n, f.t));
            f.valid = true;
            return f;
        }
        __device__ V3 mapped_normal(const TangentFrame& frame, V3 texel, Real scale) {
            if (!frame.valid) {
                return frame.n;
            }
            const Real x = (2.0f * texel.x - 1.0f) * scale, y = (2.0f * texel.y - 1.0f) * scale,
                       z = 2.0f * texel.z - 1.0f;
            if (x == 0.0f && y == 0.0f) {
                return z > 0.0f ? frame.n : z < 0.0f ? V3{-frame.n.x, -frame.n.y, -frame.n.z} : frame.n;
            }
            const V3 v = add(add(mul(x, frame.t), mul(y, frame.b)), mul(z, frame.n));
            const Real l2 = dot(v, v);
            return l2 > 0.0f ? mul(1.0f / sqrtf(l2), v) : frame.n;
        }

        // --- material/ggx.hpp ---
        __device__ __forceinline__ Real alpha_of(const Run& R, Real roughness) {
            const Real a = roughness * roughness;
            return a < R.alpha_min ? R.alpha_min : a;
        }
        __device__ __forceinline__ Real ggx_d(V3 n, V3 h, Real a2) {
            const Real c = real_max(Real(0.0f), dot(n, h));
            const V3 p = sub(h, mul(c, n));
            const Real q = a2 * c * c + dot(p, p);
            return a2 / (PI_REAL * q * q);
        }
        __device__ __forceinline__ Real smith_g1(Real c, Real a2) {
            return 2.0f * c / (c + sqrtf(a2 + (1.0f - a2) * c * c));
        }
        __device__ __forceinline__ Real smith_v(Real co, Real ci, Real a2) {
            const Real a = ci * sqrtf(co * co * (1.0f - a2) + a2);
            const Real b = co * sqrtf(ci * ci * (1.0f - a2) + a2);
            return 0.5f / (a + b);
        }
        __device__ __forceinline__ V3 to_world(const Frame& f, V3 v) {
            return add(add(mul(v.x, f.t1), mul(v.y, f.t2)), mul(v.z, f.m));
        }
        __device__ __forceinline__ V3 to_local(const Frame& f, V3 v) {
            return {dot(v, f.t1), dot(v, f.t2), dot(v, f.m)};
        }
        // Heitz's visible normal (see the head of the file for the cosine and sine).
        __device__ V3 visible_normal(Real alpha, V3 v, V2 u) {
            const V3 vh = normalize(V3{alpha * v.x, alpha * v.y, v.z});
            const Real len2 = vh.x * vh.x + vh.y * vh.y;
            const V3 a = len2 > 0.0f ? mul(1.0f / sqrtf(len2), V3{-vh.y, vh.x, 0.0f}) : V3{1.0f, 0.0f, 0.0f};
            const V3 b = cross(vh, a);
            const Real r = sqrtf(u.x), phi = 2.0f * PI_REAL * u.y;
            const Real t1 = r * real_cos(phi);
            const Real s = 0.5f * (1.0f + vh.z);
            const Real t2 =
                (1.0f - s) * sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - t1 * t1))) + s * r * real_sin(phi);
            const V3 nh = add(add(mul(t1, a), mul(t2, b)),
                              mul(sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - t1 * t1 - t2 * t2))), vh));
            return normalize(V3{alpha * nh.x, alpha * nh.y, real_max(Real(0.0f), nh.z)});
        }

        // --- material/gltf.cpp: the tables' look-ups ---
        constexpr int NODES = 48;
        __device__ __forceinline__ Real axis(Real value) {
            return (NODES - 1) * sqrtf(real_min(Real(1.0f), real_max(Real(0.0f), value)));
        }
        __device__ __forceinline__ Real bilinear(const Real* t, Real x, Real y) {
            const int i = min(NODES - 2, static_cast<int>(x));
            const int j = min(NODES - 2, static_cast<int>(y));
            const Real fx = x - i, fy = y - j;
            const auto at = [&](int a, int b) { return t[b * NODES + a]; };
            return (1.0f - fy) * ((1.0f - fx) * at(i, j) + fx * at(i + 1, j)) +
                   fy * ((1.0f - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
        }
        __device__ __forceinline__ Real linear(const Real* t, Real y) {
            const int j = min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            return (1.0f - fy) * t[j] + fy * t[j + 1];
        }
        struct LayerAlbedo {
            Real a1, a5;
        };
        __device__ __forceinline__ LayerAlbedo layer_albedo(const Run& R, Real cos_o, Real roughness) {
            const Real x = axis(cos_o), y = axis(roughness);
            return {bilinear(R.a1, x, y), bilinear(R.a5, x, y)};
        }
        __device__ __forceinline__ LayerAlbedo layer_mean(const Run& R, Real roughness) {
            const Real y = axis(roughness);
            return {linear(R.mean1, y), linear(R.mean5, y)};
        }
        __device__ __forceinline__ Real mean3(V3 c) {
            return (c.x + c.y + c.z) / 3.0f;
        }
        __device__ __forceinline__ V3 schlick(V3 f0, Real c) {
            const Real x = real_max(Real(0.0f), static_cast<Real>(1.0f - c));
            const Real x5 = x * x * x * x * x;
            return add(f0, mul(x5, sub(V3{1.0f, 1.0f, 1.0f}, f0)));
        }
        __device__ __forceinline__ V3 multiple_scattering_weight(V3 f, Real e1_avg) {
            const auto one = [&](Real v) -> Real { return v * v * e1_avg / (1.0f - v * (1.0f - e1_avg)); };
            return {one(f.x), one(f.y), one(f.z)};
        }
        struct Layers {
            Real metallic;
            V3 base, f0_dielectric;
            Real roughness, a2;
            LayerAlbedo mean;
            V3 fms_metal, fms_dielectric;
        };
        // layers_of with the base colour at the point.
        __device__ Layers layers_of(const Run& R, const Material& m, V3 rho) {
            Layers l;
            l.metallic = m.metallic;
            l.base = rho;
            const Real d = 0.04f;
            l.f0_dielectric = {d, d, d};
            l.roughness = m.roughness;
            const Real alpha = alpha_of(R, m.roughness);
            l.a2 = alpha * alpha;
            l.mean = layer_mean(R, m.roughness);
            const V3 one{1.0f, 1.0f, 1.0f};
            l.fms_metal = multiple_scattering_weight(add(rho, mul(1.0f / 21.0f, sub(one, rho))), l.mean.a1);
            l.fms_dielectric = multiple_scattering_weight(
                add(l.f0_dielectric, mul(1.0f / 21.0f, sub(one, l.f0_dielectric))), l.mean.a1);
            return l;
        }
        __device__ __forceinline__ V3 layer_e(const Layers& l, LayerAlbedo a) {
            return add(add(mul(a.a1 - a.a5, l.f0_dielectric), V3{a.a5, a.a5, a.a5}),
                       mul(1.0f - a.a1, l.fms_dielectric));
        }
        __device__ __forceinline__ Real scatter_density(Real total, Real a1, Real ci) {
            if (!(total > 0.0f)) {
                return 0.0f;
            }
            return real_max(Real(0.0f), static_cast<Real>(1.0f - a1)) * ci / (PI_REAL * total);
        }
        __device__ Real scatter_cosine(const Run& R, Real roughness, Real u) {
            const Real y = axis(roughness);
            const int j = min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            const auto blend = [&](const Real* a, int i) {
                return (1.0f - fy) * a[j * NODES + i] + fy * a[(j + 1) * NODES + i];
            };
            const Real target = u * blend(R.cumulative, NODES - 1);
            int lo = 0, hi = NODES - 1;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (blend(R.cumulative, mid) <= target ? lo : hi) = mid;
            }
            const Real s0 = static_cast<Real>(lo) / (NODES - 1), s1 = static_cast<Real>(lo + 1) / (NODES - 1);
            const Real g0 = 1.0f - blend(R.a1, lo), g1 = 1.0f - blend(R.a1, lo + 1);
            const Real q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
            const Real rest = target - blend(R.cumulative, lo);
            const Real s04 = s0 * s0 * s0 * s0, s05 = s04 * s0;
            const auto cumulative = [&](Real s) {
                const Real s2 = s * s, s4 = s2 * s2;
                return p * (s4 - s04) + 0.8f * q * (s4 * s - s05) - rest;
            };
            Real a = s0, b = s1, s = 0.5f * (s0 + s1);
            for (int it = 0; it < 64; ++it) {
                const Real f = cumulative(s);
                (f > 0.0f ? b : a) = s;
                const Real df = 4.0f * real_max(Real(0.0f), p + q * s) * s * s * s;
                Real next = df > 0.0f ? s - f / df : 0.5f * (a + b);
                if (!(next > a && next < b)) {
                    next = 0.5f * (a + b);
                }
                if (next == s || next == a || next == b) {
                    s = next;
                    break;
                }
                s = next;
            }
            return s * s;
        }
        // RoughPrepared: the law prepared for one (material, side, viewer).
        struct Rough {
            bool above;
            Real co;
            V3 wo_local;
            Layers l;
            Real alpha, total;
            LayerAlbedo ao;
            V3 eo, e_mean;
            Real one_minus_ao;
            Real pi_denominator;
            bool has_k;
            V3 ms_colour;
            Real diffuse_prefix[3];
            Real diffuse_denominator[3];
            bool has_diffuse[3];
            Real share_specular, share_scatter, share_diffuse;
            Real specular_g1;
            Real four_co;
        };
        __device__ Rough rough_prepare(const Run& R, const Material& m, V3 rho, const Frame& side, V3 wo) {
            Rough p;
            const Real cos_o = dot(side.m, wo);
            p.co = cos_o;
            p.above = false;
            if (!(cos_o > 0.0f)) {
                return p;
            }
            p.above = true;
            p.l = layers_of(R, m, rho);
            const Layers& l = p.l;
            p.alpha = alpha_of(R, m.roughness);
            p.total = linear(R.total, axis(l.roughness));
            p.ao = layer_albedo(R, cos_o, l.roughness);
            p.eo = layer_e(l, p.ao);
            p.e_mean = layer_e(l, l.mean);
            p.one_minus_ao = 1.0f - p.ao.a1;
            const Real denominator = 1.0f - l.mean.a1;
            p.has_k = denominator > 0.0f;
            p.pi_denominator = PI_REAL * denominator;
            p.ms_colour = add(mul(l.metallic, l.fms_metal), mul(1.0f - l.metallic, l.fms_dielectric));
            const Real base[3] = {l.base.x, l.base.y, l.base.z}, eo[3] = {p.eo.x, p.eo.y, p.eo.z},
                       em[3] = {p.e_mean.x, p.e_mean.y, p.e_mean.z};
            for (int c = 0; c < 3; ++c) {
                const Real d = 1.0f - em[c];
                p.has_diffuse[c] = d > 0.0f;
                p.diffuse_prefix[c] = (1.0f - l.metallic) * base[c] * (1.0f - eo[c]);
                p.diffuse_denominator[c] = PI_REAL * d;
            }
            // shares_from: the terms' albedos at the viewer, their channels' means.
            {
                const LayerAlbedo a = p.ao;
                const V3 e = layer_e(l, a);
                const V3 metal_ss = add(mul(a.a1 - a.a5, l.base), V3{a.a5, a.a5, a.a5});
                const V3 dielectric_ss = add(mul(a.a1 - a.a5, l.f0_dielectric), V3{a.a5, a.a5, a.a5});
                const V3 one{1.0f, 1.0f, 1.0f};
                const V3 specular = add(mul(l.metallic, metal_ss), mul(1.0f - l.metallic, dielectric_ss));
                const V3 scatter =
                    mul(1.0f - a.a1, add(mul(l.metallic, l.fms_metal), mul(1.0f - l.metallic, l.fms_dielectric)));
                const V3 diffuse = mul(1.0f - l.metallic, times(l.base, sub(one, e)));
                const bool scatters = l.mean.a1 < 1.0f && p.total > 0.0f;
                const Real s = mean3(specular), sm = scatters ? mean3(scatter) : Real(0.0f), sd = mean3(diffuse);
                p.share_specular = 1.0f;
                p.share_scatter = 0.0f;
                p.share_diffuse = 0.0f;
                if (s + sm + sd > 0.0f) {
                    p.share_specular = s / (s + sm + sd);
                    p.share_scatter = sm / (s + sm + sd);
                    p.share_diffuse = sd / (s + sm + sd);
                }
            }
            p.specular_g1 = p.share_specular * smith_g1(cos_o, l.a2);
            p.four_co = 4.0f * cos_o;
            p.wo_local = to_local(side, wo);
            return p;
        }
        struct LawResponse {
            V3 f, reflected, diffuse;
            Real pdf;
        };
        __device__ LawResponse rough_response(const Run& R, const Rough& p, const Frame& side, V3 wo, V3 wi) {
            LawResponse r{};
            const Real ci = dot(side.m, wi);
            if (!p.above || !(ci > 0.0f)) {
                return r;
            }
            const Layers& l = p.l;
            const Real co = p.co;
            const V3 h = normalize(add(wo, wi));
            const Real oh = dot(wo, h);
            const Real D = ggx_d(side.m, h, l.a2), V = smith_v(co, ci, l.a2);
            const V3 fresnel =
                add(mul(l.metallic, schlick(l.base, oh)), mul(1.0f - l.metallic, schlick(l.f0_dielectric, oh)));
            const LayerAlbedo ai = layer_albedo(R, ci, l.roughness);
            const Real k = p.has_k ? p.one_minus_ao * (1.0f - ai.a1) / p.pi_denominator : 0.0f;
            const V3 ms = mul(k, p.ms_colour);
            const V3 ei = layer_e(l, ai);
            const auto base_of = [&](int c, Real i) -> Real {
                return p.has_diffuse[c] ? p.diffuse_prefix[c] * (1.0f - i) / p.diffuse_denominator[c] : Real(0.0f);
            };
            const V3 diffuse{base_of(0, ei.x), base_of(1, ei.y), base_of(2, ei.z)};
            r.reflected = add(mul(D * V, fresnel), ms);
            r.diffuse = diffuse;
            r.f = add(r.reflected, r.diffuse);
            r.pdf = p.specular_g1 * D / p.four_co + p.share_scatter * scatter_density(p.total, ai.a1, ci) +
                    p.share_diffuse * ci / PI_REAL;
            return r;
        }
        struct LawSample {
            V3 direction, weight;
            Real pdf;
        };
        // rough_sample; `response` its response at the direction drawn.
        __device__ LawSample rough_sample(const Run& R, const Rough& p, const Frame& side, V3 wo, Real u_lobe, V2 u,
                                          LawResponse* response) {
            LawSample out{};
            *response = LawResponse{};
            if (!p.above) {
                return out;
            }
            V3 wi;
            if (u_lobe < p.share_specular) {
                const V3 h = to_world(side, visible_normal(p.alpha, p.wo_local, u));
                wi = sub(mul(2.0f * dot(wo, h), h), wo);
            } else {
                const bool scatter = u_lobe < p.share_specular + p.share_scatter;
                const Real z = scatter ? scatter_cosine(R, p.l.roughness, u.x)
                                       : sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - u.x)));
                const Real r = sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - z * z))), phi = 2.0f * PI_REAL * u.y;
                wi = to_world(side, V3{r * real_cos(phi), r * real_sin(phi), z});
            }
            out.direction = wi;
            *response = rough_response(R, p, side, wo, wi);
            out.pdf = response->pdf;
            if (response->pdf > 0.0f) {
                out.weight = mul(dot(side.m, wi) / response->pdf, response->f);
            }
            return out;
        }

        // --- material/dielectric.cpp: the frosted dielectric (13.3) ---
        __device__ LawResponse rough_dielectric_response(const Run& R, const Material& m, V3 rho, const Frame& side,
                                                         bool inside, V3 wo, V3 wi) {
            LawResponse out{};
            const Real co = dot(side.m, wo), signed_ci = dot(side.m, wi);
            if (!(co > 0.0f) || signed_ci == 0.0f) {
                return out;
            }
            const Real eta_o = inside ? m.ior : Real(1.0f), eta_t = inside ? Real(1.0f) : m.ior;
            const Real alpha = alpha_of(R, m.roughness), a2 = alpha * alpha;
            const Real ci = fabsf(signed_ci);
            if (signed_ci > 0.0f) {
                const V3 h = normalize(add(wo, wi));
                const Real oh = dot(wo, h);
                const Real F = fresnel_dielectric(oh, eta_o, eta_t);
                const Real D = ggx_d(side.m, h, a2);
                const Real fr = F * D * smith_v(co, ci, a2);
                out.f = {fr, fr, fr};
                out.pdf = F * smith_g1(co, a2) * D / (4.0f * co);
                return out;
            }
            const V3 v = add(mul(eta_o, wo), mul(eta_t, wi));
            const Real len2 = dot(v, v);
            if (!(len2 > 0.0f)) {
                return out;
            }
            V3 h = mul(1.0f / sqrtf(len2), v);
            if (dot(h, side.m) < 0.0f) {
                h = mul(-1.0f, h);
            }
            const Real oh = dot(wo, h), ih = dot(wi, h);
            if (!(oh > 0.0f && ih < 0.0f)) {
                return out;
            }
            const Real F = fresnel_dielectric(oh, eta_o, eta_t);
            if (!(F < 1.0f)) {
                return out;
            }
            const Real D = ggx_d(side.m, h, a2);
            const Real g2 = 4.0f * co * ci * smith_v(co, ci, a2);
            // A line of the builder carries light (flux), never radiance.
            const Real k = eta_t * eta_t;
            const Real ft = fabsf(ih) * oh / (co * ci) * (1.0f - F) * D * g2 * k / len2;
            out.f = {ft * sqrtf(rho.x), ft * sqrtf(rho.y), ft * sqrtf(rho.z)};
            out.pdf = (1.0f - F) * smith_g1(co, a2) * oh * D / co * eta_t * eta_t * fabsf(ih) / len2;
            return out;
        }
        __device__ LawSample rough_dielectric_sample(const Run& R, const Material& m, V3 rho, const Frame& side,
                                                     bool inside, V3 wo, Real u_branch, V2 u) {
            LawSample out{};
            const Real co = dot(side.m, wo);
            if (!(co > 0.0f)) {
                return out;
            }
            const Real eta_o = inside ? m.ior : Real(1.0f), eta_t = inside ? Real(1.0f) : m.ior;
            const V3 h = to_world(side, visible_normal(alpha_of(R, m.roughness), to_local(side, wo), u));
            const Real oh = dot(wo, h);
            const Real F = fresnel_dielectric(oh, eta_o, eta_t);
            const bool reflect = u_branch < F;
            if (reflect) {
                out.direction = sub(mul(2.0f * oh, h), wo);
            } else {
                out.direction = dielectric_interface(mul(-1.0f, wo), h, eta_o, eta_t).refracted;
            }
            if ((dot(side.m, out.direction) > 0.0f) != reflect) {
                return out;
            }
            const LawResponse r = rough_dielectric_response(R, m, rho, side, inside, wo, out.direction);
            out.pdf = r.pdf;
            if (r.pdf > 0.0f) {
                const Real c = fabsf(dot(side.m, out.direction)) / r.pdf;
                out.weight = mul(c, r.f);
            }
            return out;
        }

        // --- material/clearcoat.cpp ---
        __device__ __forceinline__ Real coat_fresnel(Real x) {
            const Real m = 1.0f - (x < Real(0.0f) ? Real(0.0f) : (Real(1.0f) < x ? Real(1.0f) : x));
            const Real m2 = m * m;
            return 0.04f + 0.96f * m2 * m2 * m;
        }
        __device__ __forceinline__ Real coat_lobe_albedo(const Run& R, Real roughness, Real mu) {
            const LayerAlbedo a = layer_albedo(R, mu, roughness);
            return 0.04f * a.a1 + 0.96f * a.a5;
        }
        __device__ __forceinline__ Real coat_attenuation(const Run& R, Real factor, Real roughness, Real cos_o,
                                                         Real cos_i) {
            return 1.0f -
                   factor * real_max(coat_lobe_albedo(R, roughness, cos_o), coat_lobe_albedo(R, roughness, cos_i));
        }
        __device__ LawSample coat_lobe_sample(const Run& R, Real factor, Real roughness, const Frame& side, V3 wo,
                                              V2 u) {
            LawSample out{};
            const Real co = dot(side.m, wo);
            if (!(co > 0.0f) || !(factor > 0.0f)) {
                return out;
            }
            const Real alpha = alpha_of(R, roughness);
            const V3 h = to_world(side, visible_normal(alpha, to_local(side, wo), u));
            const V3 wi = sub(mul(2.0f * dot(wo, h), h), wo);
            out.direction = wi;
            // coat_lobe
            const Real ci = dot(side.m, wi);
            if (!(ci > 0.0f)) {
                return out;
            }
            const Real a2 = alpha * alpha;
            const V3 hh = normalize(add(wo, wi));
            const Real oh = dot(wo, hh);
            const Real D = ggx_d(side.m, hh, a2);
            const Real f = factor * coat_fresnel(oh) * D * smith_v(co, ci, a2);
            const Real pdf = smith_g1(co, a2) * D / (4.0f * co);
            out.pdf = pdf;
            if (pdf > 0.0f) {
                out.weight = mul(dot(side.m, wi) / pdf, V3{f, f, f});
            }
            return out;
        }

        // --- material/medium.cpp, frontend/triangles/region_medium.cpp ---
        __device__ __forceinline__ Real sign_of(Real v) {
            return v >= 0.0f ? 1.0f : -1.0f;
        }
        // The arrival a scattering's handle keeps: its octahedral map on 31 bits a coordinate, and back.
        __device__ V3 scatter_along(V3 along) {
            constexpr Real SCALE = 2147483647.0f;
            const Real l1 = fabsf(along.x) + fabsf(along.y) + fabsf(along.z);
            Real u = along.x / l1, v = along.y / l1;
            if (along.z < 0.0f) {
                const Real ou = u;
                u = (1.0f - fabsf(v)) * sign_of(ou);
                v = (1.0f - fabsf(ou)) * sign_of(v);
            }
            // The handle's word (pack_scatter), read back as along_of reads it.
            const auto quantise = [](Real x) {
                return static_cast<std::uint64_t>(llroundf((x * 0.5f + 0.5f) * SCALE));
            };
            const auto dequantise = [](std::uint64_t q) -> Real {
                return (static_cast<Real>(q) / SCALE - 0.5f) * 2.0f;
            };
            constexpr std::uint64_t MASK31 = 0x7fffffffULL;
            const std::uint64_t word = (quantise(v) << 31) | quantise(u);
            u = dequantise(word & MASK31);
            v = dequantise((word >> 31) & MASK31);
            const Real z = 1.0f - fabsf(u) - fabsf(v);
            if (z < 0.0f) {
                const Real ou = u;
                u = (1.0f - fabsf(v)) * sign_of(ou);
                v = (1.0f - fabsf(ou)) * sign_of(v);
            }
            return normalize(V3{u, v, z});
        }
        __device__ __forceinline__ std::uint64_t bits(Real r) {
            return static_cast<std::uint64_t>(__float_as_uint(r));
        }
        // The distance the line flies before it scatters (flight_of; see the head of the file for the logarithm).
        __device__ Real flight_of(const Cell& S, std::uint64_t key, V3 origin, V3 direction) {
            if (!(S.sigma > 0.0f)) {
                return REAL_INFINITY;
            }
            std::uint64_t h = mix64(key);
            h = mix64(h ^ bits(origin.x));
            h = mix64(h ^ bits(origin.y));
            h = mix64(h ^ bits(origin.z));
            h = mix64(h ^ bits(direction.x));
            h = mix64(h ^ bits(direction.y));
            h = mix64(h ^ bits(direction.z));
            const Real u = keyed_uniform(h, 0, 0, PURPOSE_FLIGHT);
            const Real depth = -logf(1.0f - u);
            return depth / S.sigma;
        }
        __device__ V3 phase_direction(V3 along, Real g, V2 u) {
            const Real c = 2.0f * u.x - 1.0f;
            const Real a = 1.0f + g * c;
            const Real raw = (c + 0.5f * g * (c * c + 3.0f) + g * g * c + 0.5f * g * g * g * (c * c - 1.0f)) / (a * a);
            const Real cos = real_min(Real(1.0f), real_max(Real(-1.0f), raw));
            const Real sin = sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - cos * cos)));
            const Real phi = 2.0f * PI_REAL * u.y;
            const V3 x = fabsf(along.x) < 0.5f ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f};
            const V3 t1 = normalize(sub(x, mul(dot(x, along), along)));
            const V3 t2 = cross(along, t1);
            return normalize(add(add(mul(sin * real_cos(phi), t1), mul(sin * real_sin(phi), t2)), mul(cos, along)));
        }

        // --- frontend/triangles/surface_event.cpp: the handle, met_surface, own_line, surface_line ---
        __device__ __forceinline__ Real quantised_barycentric(Real b) {
            const Real clamped = b < Real(-1.0f) ? Real(-1.0f) : (Real(2.0f) < b ? Real(2.0f) : b);
            const std::uint64_t q = static_cast<std::uint64_t>(llroundf((clamped + 1.0f) / 3.0f * FIXED_ONE));
            return static_cast<Real>(q) / FIXED_ONE * 3.0f - 1.0f;
        }
        // A component of the arrival on 32 bits and back (quantise, dequantise).
        __device__ __forceinline__ Real quantised_component(Real x) {
            const Real clamped = x < Real(-1.0f) ? Real(-1.0f) : (Real(1.0f) < x ? Real(1.0f) : x);
            const std::uint64_t q = static_cast<std::uint64_t>(llroundf((clamped + 1.0f) * 0.5f * FIXED_ONE));
            return static_cast<Real>(q) / FIXED_ONE * 2.0f - 1.0f;
        }
        // The handle that keeps the arrival whole (a partly covered surface): its barycentric coordinates on 18 bits.
        constexpr Real BARY_LOW = -0.0625f, BARY_SPAN = 1.125f;
        constexpr std::uint64_t BARY_STEPS = (std::uint64_t(1) << 18) - 1,
                                EXACT_PIECE_MASK = (std::uint64_t(1) << 24) - 1;
        constexpr std::uint64_t EXACT_ARRIVAL = std::uint64_t(1) << 34, CHAIN_MASK = (std::uint64_t(1) << 23) - 1;
        constexpr int CHAIN_SHIFT = 40;
        __device__ __forceinline__ std::uint64_t quantise_bary18(Real b) {
            const Real high = BARY_LOW + BARY_SPAN;
            const Real clamped = b < BARY_LOW ? BARY_LOW : (high < b ? high : b);
            return static_cast<std::uint64_t>(
                llroundf((clamped - BARY_LOW) / BARY_SPAN * static_cast<Real>(BARY_STEPS)));
        }
        __device__ __forceinline__ Real dequantise_bary18(std::uint64_t q) {
            return BARY_LOW + static_cast<Real>(q) / static_cast<Real>(BARY_STEPS) * BARY_SPAN;
        }
        __device__ __forceinline__ bool transmits(int kind) {
            return kind == GLASS || kind == FROSTED;
        }

        // shading_normal_at: the interpolated vertex normal of a smooth triangle, carried through the material's
        // normal map where it has one; false where the point has none (or it is the front normal itself).
        __device__ bool shading_normal_at(const Run& R, const Cell& S, const Piece& pc, const Material& m, V3 point,
                                          V3 front, V3* out) {
            if (pc.parent < 0) {
                return false;
            }
            const Parent& t = S.parents[pc.parent];
            if (!t.smooth && m.normal_texture < 0) {
                return false;
            }
            const V2 b = triangle_barycentric(t.p0, t.p1, t.p2, add(point, S.origin));
            const Real w0 = 1.0f - b.x - b.y;
            V3 n = front;
            if (t.smooth) {
                n = normalize(add(add(mul(w0, t.n0), mul(b.x, t.n1)), mul(b.y, t.n2)));
            }
            if (m.normal_texture >= 0) {
                const V2 uv = add(add(mul(w0, t.uv0), mul(b.x, t.uv1)), mul(b.y, t.uv2));
                const V3 tangent = add(add(mul(w0, t.tangent0), mul(b.x, t.tangent1)), mul(b.y, t.tangent2));
                const Real sign = w0 * t.sign0 + b.x * t.sign1 + b.y * t.sign2;
                const Texture& tex = R.textures[m.normal_texture];
                const V3 texel{texture_channel(R, tex, uv, RED), texture_channel(R, tex, uv, GREEN),
                               texture_channel(R, tex, uv, BLUE)};
                n = mapped_normal(tangent_frame(n, tangent, sign, t), texel, m.normal_scale);
            }
            *out = n;
            return n.x != front.x || n.y != front.y || n.z != front.z;
        }

        // The surface an event met (MetSurface) as the device reads it: the material and its base colour at the
        // point, the point, the arrival, the frames, the coverage and the pass, the body's inside length, the coat
        // at the point, and the handle's first word (what keys the law's choice of a lobe).
        struct Met {
            const Material* material;
            V3 rho;
            int kind;
            V3 point, along;
            Frame front, side, law;
            Real cover, pass, inside_length;
            Real coat_factor, coat_roughness;
            std::uint64_t word0;
            bool back, shaded;
        };

        // met_surface of the handle pack_surface makes of a meeting at `point` of `piece` on side `back`, the line
        // having arrived along `along` after `distance`, with `chain` body events.
        __device__ Met met_surface(const Run& R, const Cell& S, int piece, bool back, V3 point, V3 along, Real distance,
                                   int chain) {
            const Piece& pc = S.pieces[piece];
            Met s;
            s.material = &S.materials[pc.material];
            const Material& m = *s.material;
            s.kind = m.kind;
            s.back = back;
            V2 b = triangle_barycentric(pc.p0, pc.p1, pc.p2, point);
            s.inside_length = 0.0f;
            if (m.straight_index >= 0 && chain <= 0 && static_cast<std::uint64_t>(piece) <= EXACT_PIECE_MASK) {
                // A surface that lets a line pass straight keeps the arrival whole and the point on 18 bits.
                const std::uint64_t qx = quantise_bary18(b.x), qy = quantise_bary18(b.y);
                s.word0 = (static_cast<std::uint64_t>(piece) & EXACT_PIECE_MASK) | ((qx & 0xffu) << 24) |
                          (back ? (std::uint64_t(1) << 32) : 0) | EXACT_ARRIVAL | ((qx >> 8) << 35) | (qy << 45);
                b = {dequantise_bary18(qx), dequantise_bary18(qy)};
                s.along = along;
            } else {
                s.word0 = static_cast<std::uint64_t>(static_cast<std::uint32_t>(piece)) |
                          (back ? (std::uint64_t(1) << 32) : 0) |
                          ((static_cast<std::uint64_t>(chain < 0 ? 0 : chain) & CHAIN_MASK) << CHAIN_SHIFT);
                if (pc.flags & TWO_SIDED) {
                    b = {quantised_barycentric(b.x), quantised_barycentric(b.y)};
                    s.inside_length = distance;
                }
                // The arrival, read back from its two quantised components in the triangle's plane.
                const Real a = quantised_component(dot(along, pc.t1)), c = quantised_component(dot(along, pc.t2));
                const Real z = sqrtf(real_max(Real(0.0f), static_cast<Real>(1.0f - a * a - c * c)));
                s.along = add(add(mul(a, pc.t1), mul(c, pc.t2)), mul(back ? z : -z, pc.m));
            }
            s.point = add(add(pc.p0, mul(b.x, sub(pc.p1, pc.p0))), mul(b.y, sub(pc.p2, pc.p0)));
            s.front = {pc.t1, pc.t2, pc.m};
            s.side = side_frame(s.front, back);
            // The base colour at the point (base_of, base_colour).
            s.rho = m.rho;
            if (m.base_texture >= 0) {
                const Parent& t = S.parents[pc.parent];
                const V2 bt = triangle_barycentric(t.p0, t.p1, t.p2, add(s.point, S.origin));
                const V3 w{Real(1.0f - bt.x - bt.y), bt.x, bt.y};
                const V2 uv = add(add(mul(w.x, t.uv0), mul(w.y, t.uv1)), mul(w.z, t.uv2));
                s.rho = times(m.rho, texture_colour(R, R.textures[m.base_texture], uv));
            }
            const Real cover = coverage_at(R, S, pc, s.point);
            const bool dead = back && !(pc.flags & TRIANGLE_TWO_SIDED) && !transmits(m.kind);
            s.cover = dead ? 0.0f : cover;
            s.pass = m.straight_index >= 0 ? 1.0f - cover : 0.0f;
            // The coat at the point: its factor and roughness, each times its texture's channel there.
            s.coat_factor = m.coat_factor;
            s.coat_roughness = m.coat_roughness;
            if (m.coat_index >= 0 && (m.coat_factor_texture >= 0 || m.coat_roughness_texture >= 0)) {
                const V2 uv = uv_at(S, S.parents[pc.parent], s.point);
                if (m.coat_factor_texture >= 0) {
                    s.coat_factor *= texture_channel(R, R.textures[m.coat_factor_texture], uv, RED);
                }
                if (m.coat_roughness_texture >= 0) {
                    s.coat_roughness *= texture_channel(R, R.textures[m.coat_roughness_texture], uv, GREEN);
                }
            }
            // The law's frame: the diffuse normal's for a Lambert surface with no coat, the glossy one's for the rest.
            s.law = s.side;
            s.shaded = false;
            V3 shading;
            if (shading_normal_at(R, S, pc, m, s.point, pc.m, &shading)) {
                s.shaded = true;
                const bool glossy = !(m.kind == LAMBERT && m.coat_index < 0);
                s.law = frame_about_normal(shading_normal(R, s.side.m, shading, mul(-1.0f, s.along), glossy));
            }
            return s;
        }

        struct Draw {
            V3 origin, direction, weight;
        };

        // The surface's own line (own_line) by the square point u: `line` < the base's ray lines a ray line, else
        // the field-law line. A line of weight 0 keeps the direction 0 (it is not followed).
        __device__ Draw own_line(const Run& R, const Met& s, const Rough& rough, int line, V2 u) {
            Draw d;
            d.origin = s.point;
            d.direction = {0.0f, 0.0f, 0.0f};
            d.weight = {0.0f, 0.0f, 0.0f};
            const Material& m = *s.material;
            const V3 n = s.law.m;
            const V3 wo = mul(-1.0f, s.along);
            const auto cosine_draw = [&] {
                return s.shaded ? square_direction(s.law, u) : square_direction(s.side, u);
            };
            switch (s.kind) {
                case LAMBERT:
                    d.direction = cosine_draw();
                    d.weight = s.rho;
                    return d;
                case MIRROR:
                    if (line == 0) {
                        d.direction = sub(s.along, mul(2.0f * dot(s.along, n), n));
                        d.weight = s.rho;
                    }
                    return d;
                case GLASS: {
                    if (line > 1) {
                        return d;
                    }
                    const bool inside = s.back;
                    const Real ior = m.ior;
                    const Interface di = dielectric_interface(s.along, n, inside ? ior : 1.0f, inside ? 1.0f : ior);
                    const V3 volume = inside ? volume_factor(m, s.inside_length) : V3{1.0f, 1.0f, 1.0f};
                    if (line == 0) {
                        d.direction = di.reflected;
                        d.weight = mul(di.fresnel, volume);
                    } else {
                        d.direction = di.total ? di.reflected : di.refracted;
                        if (!di.total) {
                            d.weight = times(mul(1.0f - di.fresnel, refraction_weight(s.rho)), volume);
                        }
                    }
                    return d;
                }
                case FROSTED: {
                    if (line != 0) {
                        return d;
                    }
                    const Real branch = keyed_uniform(s.word0, bits(u.x), bits(u.y), PURPOSE_LOBE);
                    const LawSample draw = rough_dielectric_sample(R, m, s.rho, s.law, s.back, wo, branch, u);
                    d.direction = draw.direction;
                    d.weight = times(draw.weight, s.back ? volume_factor(m, s.inside_length) : V3{1.0f, 1.0f, 1.0f});
                    return d;
                }
                default: {
                    if (line == 0) {
                        const Real lobe = keyed_uniform(s.word0, bits(u.x), bits(u.y), PURPOSE_LOBE);
                        LawResponse response;
                        const LawSample draw = rough_sample(R, rough, s.law, wo, lobe, u, &response);
                        d.direction = draw.direction;
                        if (draw.pdf > 0.0f) {
                            // The ray line carries the law's reflected part (the response at the direction drawn).
                            const Real cosine = dot(draw.direction, n);
                            d.weight = mul(cosine / draw.pdf, response.reflected);
                        }
                        return d;
                    }
                    d.direction = cosine_draw();
                    if (dot(d.direction, n) > 0.0f) {
                        d.weight = mul(PI_REAL, rough_response(R, rough, s.law, wo, d.direction).diffuse);
                    }
                    return d;
                }
            }
        }

        // The event's line i (surface_line): the straight line of a partly covered surface, the coat's lobe, or the
        // surface's own line scaled by the coverage, the coat's attenuation and the shading normal's rule.
        __device__ Draw surface_line(const Run& R, const Met& s, const Rough& rough, int i, V2 u) {
            const Material& m = *s.material;
            if (i == m.straight_index) {
                Draw d;
                d.origin = s.point;
                d.direction = s.along;
                d.weight = {s.pass, s.pass, s.pass};
                return d;
            }
            const V3 wo = mul(-1.0f, s.along);
            if (i == m.coat_index) {
                Draw d;
                d.origin = s.point;
                const LawSample draw = coat_lobe_sample(R, s.coat_factor, s.coat_roughness, s.law, wo, u);
                d.direction = draw.direction;
                d.weight = mul(s.cover, draw.weight);
                if (s.shaded && !same_side(s.side.m, s.law.m, d.direction)) {
                    d.weight = {0.0f, 0.0f, 0.0f};
                }
                return d;
            }
            Draw d = own_line(R, s, rough, i == m.lines ? m.base : i, u);
            Real scale = s.cover;
            if (m.coat_index >= 0 && dot(d.direction, s.law.m) > 0.0f) {
                scale *=
                    coat_attenuation(R, s.coat_factor, s.coat_roughness, dot(wo, s.law.m), dot(d.direction, s.law.m));
            }
            if (s.shaded && !same_side(s.side.m, s.law.m, d.direction)) {
                scale = 0.0f;
            }
            d.weight = mul(scale, d.weight);
            return d;
        }

        // --- the queues of lines (walk_lines) ---
#if 0
       // The full rooms' recovery (walk_arrays.hpp).
       // A value other threads write, read from the device's memory as it stands (acquire: OptiX's programs saw a
       // plain or a relaxed load's stale value).
        __device__ __forceinline__ int seen32(const int& v) {
            int x;
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(x) : "l"(&v) : "memory");
            return x;
        }
#endif
        // Puts `it` in the queue of the next launch; 0 when the queue is full (the launch full).
        __device__ int queue_put(const Run& R, const Item& it) {
            WalkState& W = *R.state;
            const unsigned long long slot = atomicAdd(&W.queued, 1ULL);
            if (slot >= R.queue_capacity) {
                atomicOr(&W.full, FULL_QUEUE);
                return 0;
            }
            R.queue_out[slot] = it;
            return 1;
        }
#if 0
       // The full rooms' recovery (walk_arrays.hpp).
       // A line (`fresh` -1), or `fresh` starting lines not begun, kept for the next launch.
        __device__ void park(const Run& R, const Pending& p, int entry, int start, int fresh) {
            const unsigned int at = atomicAdd(&R.state->parked, 1U);
            if (at < R.park_capacity) {
                R.parked[at] = Item{p, entry, start, fresh, 0};
            }
        }
#endif
        // Hands the thread's walk on to the next launch as it stands (Handed); 0 when its room is full.
        __device__ int hand_on(const Run& R, const Pending* stack, int top, int entry, int line, int next_line,
                               int line_end, const Ledger& L) {
            WalkState& W = *R.state;
            unsigned int first = 0;
            if (top > 0) {
                first = atomicAdd(&W.handed_lines, static_cast<unsigned int>(top));
                if (first + static_cast<unsigned int>(top) > R.handed_lines_capacity) {
                    return 0;
                }
            }
            const unsigned int slot = atomicAdd(&W.handed, 1U);
            if (slot >= R.handed_capacity) {
                return 0;
            }
            for (int k = 0; k < top; ++k) {
                R.handed_lines_out[first + k] = stack[k];
            }
            Handed& h = R.handed_out[slot];
            h.absorbed = L.absorbed;
            h.cut = L.cut;
            h.lost = L.lost;
            h.unresolved = L.unresolved;
            h.entry = entry;
            h.line = line;
            h.next_line = next_line;
            h.line_end = line_end;
            h.top = top;
            h.first = static_cast<int>(first);
            return 1;
        }
        __device__ __forceinline__ void add_real(Real* to, Real v) {
            if (v != 0.0f) {
                atomicAdd(to, v);
            }
        }
        __device__ __forceinline__ void add_v3(V3* to, V3 v) {
            add_real(&to->x, v.x);
            add_real(&to->y, v.y);
            add_real(&to->z, v.z);
        }
        __device__ __forceinline__ void add_count(long long* to, long long v) {
            if (v != 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(v));
            }
        }
        __device__ __forceinline__ void add_int(int* to, int v) {
            if (v != 0) {
                atomicAdd(to, v);
            }
        }

        // --- unified/build_field.cpp: walk ---
        // The walk of the launch's work `index` of `width` (past the launch's works: none): the run's in-entry `index`
        // (R.queue_in null), or a walk handed on or a queued item, by its own stack; an event's line that finds the
        // stack full goes to the next launch's queue, and a walk not handed on before that is still going after
        // HAND_ON_TURNS turns is handed on to the next launch. A line that finds no room in the queue or the exits is
        // lost and the launch marked full (walk_arrays.hpp: the host throws). The thread adds its starting lines'
        // counts and its in-entry's ledger's counts to the run's, and the ledger's weights when it ends the walk.
        // `find` the search for the nearest piece (march's), called at one place of the loop: the walk holds one trace.
        template <class Find>
        __device__ __forceinline__ void walk_lines(const Run& R, int index, int width, const Find& find) {
            WalkState& W = *R.state;
            // The launch's works and, first among them, the walks handed on.
            int works = R.works, handed_in = R.handed;
            if (R.before != nullptr) {
                const WalkState& B = *R.before;
#if 0
                // The full rooms' recovery (walk_arrays.hpp).
                if (B.full != 0 || B.stopped != 0) {
                    // A launch before full: this one stopped, the host to go on from that one.
                    if (index == 0) {
                        W.stopped = 1;
                    }
                    return;
                }
#endif
                handed_in = static_cast<int>(min(B.handed, R.handed_capacity));
                works = handed_in + static_cast<int>(min(B.queued, R.queue_capacity));
                // The works' warps spread evenly over the launch's (and so over the SMs): a warp of 32 indices in
                // `stride` walks 32 works.
                const int need = (works + 31) / 32, stride = max(1, width / 32 / max(need, 1));
                const int warp = index / 32;
                if (warp % stride != 0) {
                    return;
                }
                index = warp / stride * 32 + index % 32;
            }
            if (index >= works) {
                return;
            }
#if 0
            // The full rooms' recovery (walk_arrays.hpp).
            if (seen32(W.full) != 0) {
                // The launch full before the thread began: its work kept as it was.
                const unsigned int at = atomicAdd(&W.skipped, 1U);
                R.skipped[at] = index;
                return;
            }
#endif
            Pending stack[LOCAL_PENDING];
            Pending children[MAX_CHILDREN];
            int top = 0;
            // The thread's in-entry, the starting line whose counts it adds up (-1: none), the in-entry's starting
            // lines not begun (next_line .. line_end - 1).
            int entry = 0, line = -1, next_line = 0, line_end = 0;
            // The ledger's weights and its counts (a thread's counts are ints). Of the starting line only its number
            // lives across the trace: its origin and weight are read again where they are used.
            Ledger L{};
            int answers = 0, events = 0, draws = 0;
            int exits = 0, passes = 0, blocks = 0;
#if 0
       // The full rooms' recovery (walk_arrays.hpp).
       // No bool lives across the trace: OptiX's compiler restored such values wrongly across a trace (Pending's
       // flags are ints for the same reason).
            int full = 0;
#endif
            const auto end_line = [&]() {
                if (line >= 0) {
                    add_int(R.exits_after + line, exits);
                    add_int(R.passes_after + line, passes);
                    add_int(R.blocks_after + line, blocks);
                }
                exits = 0;
                passes = 0;
                blocks = 0;
                line = -1;
            };
            const auto begin_line = [&](int li) {
                if (li != line) {
                    end_line();
                    line = li;
                }
            };
            if (R.queue_in == nullptr) {
                entry = index;
                next_line = R.line_start[index];
                line_end = R.line_start[index + 1];
            } else if (index < handed_in) {
                // A walk handed on: its starting line's counts begin again from 0 (they are sums of ints).
                const Handed& h = R.handed_in[index];
                entry = h.entry;
                line = h.line;
                next_line = h.next_line;
                line_end = h.line_end;
                top = h.top;
                for (int k = 0; k < top; ++k) {
                    stack[k] = R.handed_lines_in[h.first + k];
                }
                L.absorbed = h.absorbed;
                L.cut = h.cut;
                L.lost = h.lost;
                L.unresolved = h.unresolved;
            } else {
                const Item it = R.queue_in[index - handed_in];
                entry = it.entry;
                if (it.fresh >= 0) {
                    next_line = it.start;
                    line_end = it.start + it.fresh;
                } else {
                    begin_line(it.start);
                    stack[top++] = it.line;
                }
            }
            // The line in hand (`cur`) and its search: whether it is open (`asking`), what `ask` decided (`outcome`,
            // `piece`), the holes it counted (`asked`), those the search looked past and the t past which it looks
            // again (a hole), and the exit's distance.
            Pending cur;
            int asking = 0, outcome = SEARCH, piece = -1, asked = 0, holes = 0;
            Real past = 0.0f, to_exit = 0.0f;
            // The loop's turns so far, whether the thread may still hand its walk on, and whether it did.
            int turns = 0, may_hand = R.queue_in == nullptr || index >= handed_in, handed = 0;
            // An iteration: a line taken (when none is in hand) and asked, the walk's one trace for a line that
            // searches, and the meeting's events; a hole met keeps the line in hand to search past it.
            for (;;) {
                const Cell& S = R.cells[R.cell_of_entry[entry]];
                ++turns;
                if (!asking) {
                    if (may_hand && turns > HAND_ON_TURNS && (top > 0 || next_line < line_end)) {
                        // The walk handed on, to be packed with the other long ones in the next launch.
                        if (hand_on(R, stack, top, entry, line, next_line, line_end, L)) {
                            handed = 1;
                            break;
                        }
                        may_hand = 0;
                    }
#if 0
                    // The full rooms' recovery (walk_arrays.hpp).
                    if (full) {
                        // The launch full: what the thread holds parked.
                        for (int k = 0; k < top; ++k) {
                            park(R, stack[k], entry, line, -1);
                        }
                        if (next_line < line_end) {
                            park(R, Pending{}, entry, next_line, line_end - next_line);
                        }
                        break;
                    }
#endif
                    if (top > 0) {
                        cur = stack[--top];
                    } else if (next_line < line_end) {
                        begin_line(next_line++);
                        const StartLine start = R.lines[line];
                        cur = Pending{};
                        cur.origin = start.origin;
                        cur.direction = start.direction;
                        cur.weight = V3{start.weight, start.weight, start.weight};
                        cur.st = start.st;
                        cur.key = start.key;
                        cur.face = start.face;
                        cur.piece = -1;
                        cur.events = 0;
                        cur.chain = 0;
                        cur.enter = 1;
                    } else {
                        break;
                    }
                    asked = 0;
                    holes = 0;
                    past = 0.0f;
                    outcome = ask(R, S, cur, &piece, &asked, &to_exit);
                    asking = 1;
                }
                int hit = -1;
                Real best = to_exit;
                if (outcome == SEARCH) {
                    hit = find(S, search_origin(S, cur), cur.direction, search_skip(S, cur), -1, &best, past);
                    // A partly covered surface of coverage 0 at the point is not there: look past it.
                    if (hit >= 0 && !there(R, S, hit, add(search_origin(S, cur), mul(best, cur.direction)))) {
                        holes += fine(S, hit);
                        past = best;
                        continue;
                    }
                }
                asking = 0;
                const Meeting m = outcome == SEARCH ? met_by_search(R, S, search_origin(S, cur), cur.direction, hit,
                                                                    best, asked, holes)
                                                    : met_at_once(S, cur, outcome, piece, asked);
                ++answers;
                // The medium cuts the line where its flight ends before its first meeting: a scattering.
                V3 from{0.0f, 0.0f, 0.0f};
                Real flight = REAL_INFINITY;
                if (S.medium) {
                    from = search_origin(S, cur);
                    flight = flight_of(S, cur.key, from, cur.direction);
                }
                const bool scattered = S.medium && flight < m.distance;
                int chain = 0;
                if (!scattered) {
                    passes += m.holes;
                    blocks += m.board ? 1 : 0;
                    if (m.kind == Kind::EXIT) {
                        // PASS: the weight the line carries leaves by the face, a line inside a transmitting
                        // body (one that left its surface toward the back) taking the body's volume on its way.
                        V3 weight = cur.weight;
                        if (!cur.enter && !cur.scatter) {
                            const Piece& left = S.pieces[cur.piece];
                            const Material& body = S.materials[left.material];
                            if (transmits(body.kind) && dot(cur.direction, left.m) < 0.0f) {
                                weight = times(weight, volume_factor(body, m.distance));
                            }
                        }
                        const int out = locate(S, R.entry_settle, m.face, m.st, cur.direction);
                        if (out < 0) {
                            L.lost = add(L.lost, weight);
                        } else {
                            const unsigned long long slot = atomicAdd(R.exit_count, 1ULL);
                            if (slot >= R.exit_capacity) {
#if 0
       // The full rooms' recovery (walk_arrays.hpp).
       // No room: the line unmet, parked as it was, and the launch full.
                                --answers;
                                passes -= m.holes;
                                blocks -= m.board ? 1 : 0;
                                atomicOr(&W.full, FULL_EXITS);
                                park(R, cur, entry, line, -1);
                                full = 1;
                                continue;
#else
                                atomicOr(&W.full, FULL_EXITS);
                                continue;
#endif
                            }
                            Exit x;
                            x.direction = cur.direction;
                            x.weight = weight;
                            x.st = m.st;
                            x.start = R.lines[line].weight;
                            x.reach = length(sub(m.point, R.lines[line].origin));
                            x.key = cur.key;
                            x.entry = entry;
                            x.seq = 0;
                            x.out = out;
                            x.face = m.face;
                            x.field_law = cur.mixed ? 1 : 0;
                            x.line = line;
                            R.exits[slot] = x;
                            ++exits;
                        }
                        L.absorbed = add(L.absorbed, sub(cur.weight, weight));
                        continue;
                    }
                    if (m.kind == Kind::ABSORBED) {
                        L.absorbed = add(L.absorbed, cur.weight);
                        continue;
                    }
                    // The chain of a transmitting body's consecutive events: past its budget the line ends, its
                    // weight unresolved.
                    const int kind = S.materials[S.pieces[m.piece].material].kind;
                    if (transmits(kind)) {
                        const int before = cur.enter || cur.scatter ? 0 : cur.chain;
                        if (before >= R.chain_budget) {
                            const V3 unresolved = cur.weight;
                            if (unresolved.x > 0.0f || unresolved.y > 0.0f || unresolved.z > 0.0f) {
                                L.unresolved = add(L.unresolved, unresolved);
                                L.absorbed = add(L.absorbed, sub(cur.weight, unresolved));
                            } else {
                                L.absorbed = add(L.absorbed, cur.weight);
                            }
                            continue;
                        }
                        chain = before + 1;
                    }
                }
                // EVENT: the surface's (or the scattering's) ray lines and its field-law line (i = lines).
                ++events;
                Met s;
                Rough rough;
                V3 at{0.0f, 0.0f, 0.0f}, along{0.0f, 0.0f, 0.0f};
                int lines;
                if (scattered) {
                    at = add(from, mul(flight, cur.direction));
                    along = scatter_along(cur.direction);
                    lines = S.sharp ? 1 : 0;
                } else {
                    s = met_surface(R, S, m.piece, m.back, m.point, cur.direction, m.distance, chain);
                    if (s.kind == ROUGH) {
                        rough = rough_prepare(R, *s.material, s.rho, s.law, mul(-1.0f, s.along));
                    }
                    lines = s.material->lines;
                }
                int count = 0;
                const std::uint64_t ev = static_cast<std::uint64_t>(cur.events);
                for (int i = 0; i <= lines; ++i) {
                    const std::uint64_t key = mix64(cur.key ^ (ev << 20) ^ static_cast<std::uint64_t>(i));
                    ++draws;
                    const V2 u{keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_U),
                               keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_V)};
                    Draw d;
                    if (scattered) {
                        // scatter_line: a sharp lobe's field-law line has weight 0, else the phase function's draw.
                        d.origin = at;
                        d.direction = {0.0f, 0.0f, 0.0f};
                        d.weight = {0.0f, 0.0f, 0.0f};
                        if (!(S.sharp && i == 1)) {
                            d.direction = phase_direction(along, S.g, u);
                            d.weight = S.albedo;
                        }
                    } else {
                        d = surface_line(R, s, rough, i, u);
                    }
                    const V3 w = times(cur.weight, d.weight);
                    if (!(largest(w) > 0.0f)) {
                        continue;
                    }
                    Pending next{};
                    next.origin = d.origin;
                    next.direction = d.direction;
                    next.weight = w;
                    next.key = key;
                    next.face = -1;
                    next.piece = scattered ? -1 : m.piece;
                    next.back = !scattered && m.back;
                    next.scatter = scattered;
                    next.enter = false;
                    next.events = cur.events + 1;
                    next.chain = chain;
                    next.mixed = cur.mixed || i == lines;
                    children[count++] = next;
                }

                if (count > 1) {
                    if (cur.one_line) {
                        Real sum = 0.0f;
                        for (int k = 0; k < count; ++k) {
                            sum += largest(children[k].weight);
                        }
                        Real u = sum * keyed_uniform(mix64(cur.key ^ (ev << 20)), 0, 0, PURPOSE_ONE_LINE);
                        int k = 0;
                        for (; k + 1 < count; ++k) {
                            if (u < largest(children[k].weight)) {
                                break;
                            }
                            u -= largest(children[k].weight);
                        }
                        Pending one = children[k];
                        one.weight = mul(sum / largest(one.weight), one.weight);
                        one.one_line = true;
                        children[0] = one;
                        count = 1;
                    } else {
                        int heaviest = 0;
                        for (int k = 1; k < count; ++k) {
                            if (largest(children[k].weight) > largest(children[heaviest].weight)) {
                                heaviest = k;
                            }
                        }
                        for (int k = 0; k < count; ++k) {
                            children[k].one_line = k != heaviest;
                        }
                    }
                }
                V3 carried{0.0f, 0.0f, 0.0f};
                for (int k = 0; k < count; ++k) {
                    const Pending& c = children[k];
                    carried = add(carried, c.weight);
                    if (largest(c.weight) <= R.cut_weight * R.lines[line].weight || c.events >= R.max_events) {
                        L.cut = add(L.cut, c.weight);
                        continue;
                    }
                    if (top < LOCAL_PENDING) {
                        stack[top++] = c;
#if 0
                    // The full rooms' recovery (walk_arrays.hpp).
                    } else if (full || !queue_put(R, Item{c, entry, line, -1, 0})) {
                        // The queue full: the line parked.
                        full = 1;
                        park(R, c, entry, line, -1);
                    }
#else
                    } else {
                        queue_put(R, Item{c, entry, line, -1, 0});
                    }
#endif
                }
                L.absorbed = add(L.absorbed, sub(cur.weight, carried));
            }
            // The counts added to the run's; the ledger's weights by the thread that ends the walk.
            end_line();
            Ledger& G = R.ledgers[entry];
            if (!handed) {
                add_v3(&G.absorbed, L.absorbed);
                add_v3(&G.cut, L.cut);
                add_v3(&G.lost, L.lost);
                add_v3(&G.unresolved, L.unresolved);
            }
            add_count(&G.answers, answers);
            add_count(&G.events, events);
            add_count(&G.draws, draws);
        }

    }  // namespace

}  // namespace bolt::device_walk
