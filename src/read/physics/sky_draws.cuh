// The sky's broad part sampled at the receiver (backend/read/connect.cpp Connector::broad, SourceItems toward_broad): an event of the read takes a rank
// lattice of draws of the environments' light, a draw a direction (the map's by its luminance, a constant sky's uniform) and the radiance and density that go
// with it, and asks whether the sky is seen along it. Compiles for the host and the device; the visibility is the program's (programs/sky.cuh).
#pragma once
#include "src/read/physics/read.cuh"
#include "src/read/physics/sky_launch.cuh"

namespace bcu {

    // The point i of the rank lattice of n points with the shift: u_i = (frac((i + 0.5) / n + shift.x), frac(((i stride) mod n + 0.5) / n + shift.y)).
    BCU_FN float2 sky_lattice_point(int i, int n, int stride, float2 shift) {
        const float a = (static_cast<float>(i) + 0.5f) / static_cast<float>(n) + shift.x;
        const float b = (static_cast<float>((static_cast<long long>(i) * stride) % n) + 0.5f) / static_cast<float>(n) + shift.y;
        return make2(a - floorf(a), b - floorf(b));
    }

    // The cosine and sine of pi a (the argument reduced by itself: no slow path of the library's cosf and sinf, which holds a wider arithmetic than single).
    BCU_FN void sky_cos_sin_pi(float a, float* c, float* s) { cos_sin_pi(a, c, s); }

    // One draw: the direction the light comes from, its radiance and the density of the draw in the solid angle (0: no draw).
    struct SkyDraw {
        float3 direction, radiance;
        float density;
    };

    // The size of the guide table of a cdf of n intervals: the least power of two of at least 2 n (a power of two, so that t * size and g / size are exact).
    BCU_FN int sky_guide_size(int n) {
        int size = 1;
        while (size < 2 * n) {
            size *= 2;
        }
        return size;
    }

    // The index in the cumulative cdf[0..n] of the interval that holds t, none of no width (EnvironmentMap's pick); *rest is the place of t inside it. The first index in [lo, hi) whose cdf is
    // above t is searched (hi where there is none); the whole range [0, n + 1) gives the pick, and a range the guide table names (below) gives the same index.
    BCU_FN int sky_pick_range(const float* cdf, int n, float t, int lo, int hi, float* rest) {
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (cdf[mid] > t) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        int k = min(max(lo - 1, 0), n - 1);
        while (k > 0 && !(cdf[k + 1] > cdf[k])) {
            --k;
        }
        const float width = cdf[k + 1] - cdf[k];
        *rest = width > 0.0f ? fminf(fmaxf((t - cdf[k]) / width, 0.0f), 1.0f) : 0.0f;
        return k;
    }

    BCU_FN int sky_pick(const float* cdf, int n, float t, float* rest) { return sky_pick_range(cdf, n, t, 0, n + 1, rest); }

    // The same pick with the guide table of the cdf (guide[g] = the first index in [0, n + 1] whose cdf is above g / size, size = sky_guide_size(n)): for t in [g / size, (g + 1) / size) the first index
    // whose cdf is above t lies in [guide[g], guide[g + 1]] (the index is monotone in t), so the search over that range finds the index the search over [0, n + 1) finds, and nothing else changes.
    BCU_FN int sky_pick_guided(const float* cdf, const int* guide, int n, float t, float* rest) {
        const int size = sky_guide_size(n);
        const int g = min(max(static_cast<int>(t * static_cast<float>(size)), 0), size - 1);
        return sky_pick_range(cdf, n, t, guide[g], guide[g + 1], rest);
    }

    // The k-th environment (a constant sky or a map) of the empty space's items.
    BCU_FN int sky_environment(const SceneView& s, int k) {
        for (int i = 0; i < s.empty_items; ++i) {
            const int kind = s.empty_item_i[3 * i];
            if ((kind == 3 || kind == 4) && k-- == 0) {
                return i;
            }
        }
        return 0;
    }

    // toward_broad of the empty space at the square point u: the environment u.x picks (the number of environments is s.sky_envs), the draw of that one at the
    // rescaled point, the density divided by the number of environments.
    BCU_FN SkyDraw sky_draw(const SceneView& s, float2 u, bool guided = true) {
        SkyDraw out{make3(0.0f, 0.0f, 0.0f), make3(0.0f, 0.0f, 0.0f), 0.0f};
#ifdef BCU_SKY_UNGUIDED
        guided = false;  // (the verifying builds: the searches over the whole cdfs, as before the guide tables)
#endif
        const int n = s.sky_envs;
        const float scaled = u.x * static_cast<float>(n);
        const int pick = min(n - 1, static_cast<int>(scaled));
        const float2 v = make2(scaled - static_cast<float>(pick), u.y);
        const int item = sky_environment(s, pick);
        const float* f = s.empty_item_f + 16 * item;
        if (s.empty_item_i[3 * item] == 3) {
            const float z = 1.0f - 2.0f * v.x;
            const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            float c, sn;
            sky_cos_sin_pi(2.0f * v.y, &c, &sn);
            out.direction = make3(r * c, r * sn, z);
            out.radiance = make3(f[6], f[7], f[8]);
            out.density = 1.0f / (4.0f * PI);
        } else {
            const int width = s.empty_item_i[3 * item + 1], height = s.empty_item_i[3 * item + 2];
            if (!(f[15] > 0.0f)) {
                return out;
            }
            float r1 = 0.0f, r2 = 0.0f;
            const float* row_cdf = s.empty_row_cdf + s.empty_row_cdf_first[item];
            int j, i;
            if (guided && s.empty_guide_row != nullptr) {
                j = sky_pick_guided(row_cdf, s.empty_guide_row + s.empty_guide_first[2 * item], height, v.x, &r1);
                i = sky_pick_guided(s.empty_column_cdf + s.empty_column_cdf_first[item] + static_cast<long long>(j) * (width + 1),
                                    s.empty_guide_column + s.empty_guide_first[2 * item + 1] + static_cast<long long>(j) * (sky_guide_size(width) + 1), width, v.y, &r2);
            } else {
                j = sky_pick(row_cdf, height, v.x, &r1);
                i = sky_pick(s.empty_column_cdf + s.empty_column_cdf_first[item] + static_cast<long long>(j) * (width + 1), width, v.y, &r2);
            }
            float top, bottom, unused, c, sn;
            sky_cos_sin_pi(static_cast<float>(j) / static_cast<float>(height), &top, &unused);
            sky_cos_sin_pi(static_cast<float>(j + 1) / static_cast<float>(height), &bottom, &unused);
            const float cos_theta = top - r1 * (top - bottom);
            const float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
            sky_cos_sin_pi(2.0f * (static_cast<float>(i) + r2) / static_cast<float>(width), &c, &sn);
            out.direction = make3(sin_theta * c, cos_theta, sin_theta * sn);
            const float* px = s.empty_rgb + s.empty_rgb_first[item] + 3 * (static_cast<long long>(j) * width + i);
            out.radiance = make3(px[0], px[1], px[2]);
            out.density = (0.2126f * px[0] + 0.7152f * px[1] + 0.0722f * px[2]) / f[15];
        }
        out.density /= static_cast<float>(n);
        return out;
    }

    // A point beyond the scene's sphere from x in the direction d (items.cpp beyond): no region is beyond it.
    BCU_FN float3 sky_point(const SceneView& s, float3 x, float3 d) {
        const float3 centre = make3(s.empty_sphere[0], s.empty_sphere[1], s.empty_sphere[2]);
        const float3 c = x - centre;
        return x + (2.0f * s.empty_sphere[3] + sqrtf(dot(c, c))) * d;
    }

}  // namespace bcu
