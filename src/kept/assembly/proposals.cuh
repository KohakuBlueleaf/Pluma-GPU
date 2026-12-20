// Device proposals discover the sparse set of angular subdivisions. Exact
// verification uses the same host angles as final projection. A proposed
// branch is never trusted for a tested decision until it has been checked.
#pragma once
#include "decision.cuh"

namespace bolt::assembly2 {
    struct Tile {
        Real x0, x1, y0, y1, lo, hi;
        int px, py, pd, square;
    };
#ifdef __CUDACC__
    struct Polar {
        Real ax, bx, ay, by, sx, sy;
        __device__ Polar(Tile t) {
            float a = 2 * t.x0 - 1, b = 2 * t.x1 - 1, c = 2 * t.y0 - 1, d = 2 * t.y1 - 1;
            sx = a + b < 0 ? -1 : 1;
            sy = c + d < 0 ? -1 : 1;
            ax = fminf(fabsf(a), fabsf(b));
            bx = fmaxf(fabsf(a), fabsf(b));
            ay = fminf(fabsf(c), fabsf(d));
            by = fmaxf(fabsf(c), fabsf(d));
        }
        __device__ float amount(float r, float a, float b) const { return fminf(fmaxf(r - a, 0), b - a); }
        __device__ float area(float r) const { return amount(r, ax, bx) * amount(r, ay, by); }
        __device__ float rho(float t) const { return sqrtf(fmaxf(0, 1 - t * t)); }
        __device__ Vec2 integral(float x) const {
            float t = fmaxf(0, 1 - x * x), d = sqrtf(t);
            return {.5f * (x * d + asinf(fminf(1, x))), -t * d / 3};
        }
        __device__ float mean(Tile t) const {
            float cuts[6] = {t.lo, t.hi, ax, bx, ay, by};
            for (int i = 2; i < 6; ++i) {
                float x = fminf(t.hi, fmaxf(t.lo, cuts[i]));
                int k = i;
                while (k && cuts[k - 1] > x) {
                    cuts[k] = cuts[k - 1];
                    --k;
                }
                cuts[k] = x;
            }
            float sum = 0;
            Vec2 last = integral(t.lo);
            for (int i = 1; i < 6; ++i) {
                if (!(cuts[i] > cuts[i - 1]))
                    continue;
                float m = .5f * (cuts[i] + cuts[i - 1]);
                float fa = (m > ax && m < bx), fb = (m > ay && m < by);
                float alpha = fa * (m <= ay   ? 0
                                    : m >= by ? by - ay
                                              : -ay) +
                              fb * (m <= ax   ? 0
                                    : m >= bx ? bx - ax
                                              : -ax);
                Vec2 cur = integral(cuts[i]), delta = cur - last;
                sum += alpha * delta.x + 2 * fa * fb * delta.y;
                last = cur;
            }
            return sum / (area(t.hi) - area(t.lo));
        }
        __device__ Vec3 disc(Vec2 p) const {
            float a = 2 * p.x - 1, b = 2 * p.y - 1;
            if (a == 0 && b == 0)
                return {0, 0, 1};
            bool x = fabsf(a) > fabsf(b);
            float r = x ? a : b;
            constexpr float q = 0.7853981633974483f;
            float phi = x ? q * (b / a) : 2 * q - q * (a / b);
            float u = r * cosf(phi), v = r * sinf(phi);
            return {u, v, sqrtf(fmaxf(0, 1 - u * u - v * v))};
        }
        __device__ Vec2 point(Vec3 p, float r, Vec2 c) const {
            float len = sqrtf(p.x * p.x + p.y * p.y);
            if (!len)
                return c;
            float x = (r / len) * p.x, y = (r / len) * p.y;
            r = sqrtf(x * x + y * y);
            if (!r)
                return {.5f, .5f};
            constexpr float q = 0.7853981633974483f;
            float phi = atan2f(y, x);
            if (phi < -q)
                phi += 8 * q;
            float a, b;
            if (phi < q) {
                a = r;
                b = phi * a / q;
            } else if (phi < 3 * q) {
                b = r;
                a = -(phi - 2 * q) * b / q;
            } else if (phi < 5 * q) {
                a = -r;
                b = (phi - 4 * q) * a / q;
            } else {
                b = -r;
                a = -(phi - 6 * q) * b / q;
            }
            return {.5f * (a + 1), .5f * (b + 1)};
        }
        __device__ bool patch(Tile t, Patch& p, bool& radial, Vec2& lo, Vec2& hi) const {
            float m = area(t.hi) - area(t.lo);
            if (!(m > 0))
                return false;
            float x1 = ax + amount(t.lo, ax, bx), x2 = ax + amount(t.hi, ax, bx);
            float y1 = ay + amount(t.lo, ay, by), y2 = ay + amount(t.hi, ay, by);
            Vec2 c{};
            lo = {INFINITY, INFINITY};
            hi = {-INFINITY, -INFINITY};
            for (int i = 0; i < 2; ++i) {
                float ar = i ? (x1 - ax) * (y2 - y1) : (x2 - x1) * (y2 - ay);
                if (!(ar > 0))
                    continue;
                float a = .5f * (sx * (i ? ax : x1) + 1), b = .5f * (sx * (i ? x1 : x2) + 1);
                float e = .5f * (sy * (i ? y1 : ay) + 1), f = .5f * (sy * y2 + 1);
                c = c + (ar / m) * Vec2{.5f * (a + b), .5f * (e + f)};
                lo = {fminf(lo.x, fminf(a, b)), fminf(lo.y, fminf(e, f))};
                hi = {fmaxf(hi.x, fmaxf(a, b)), fmaxf(hi.y, fmaxf(e, f))};
            }
            radial = fabsf(2 * c.x - 1) >= fabsf(2 * c.y - 1);
            Vec3 d = disc(c);
            Vec2 mid = point(d, rho(mean(t)), c);
            p.local[0] = disc(mid);
            p.local[1] = disc(point(d, fmaxf(t.lo, fmaxf(ax, ay)), c));
            p.local[2] = disc(point(d, fminf(t.hi, fmaxf(bx, by)), c));
            p.local[3] = disc(radial ? Vec2{mid.x, lo.y} : Vec2{lo.x, mid.y});
            p.local[4] = disc(radial ? Vec2{mid.x, hi.y} : Vec2{hi.x, mid.y});
            p.radial = 16 / t.pd;
            p.tangent = 16 / (radial ? t.py : t.px);
            p.slot = 0;
            return true;
        }
        // The slice boundaries involve only ordinary FP32 operations and
        // sqrt. They are independent of all proposed trigonometric values.
        __device__ Tile child(Tile t, bool radial, Vec2 lo, Vec2 hi, int tr, int tt, int idx) const {
            int j = idx / tr, k = idx % tr;
            if (tt > 1) {
                float a = radial ? lo.y : lo.x, b = radial ? hi.y : hi.x;
                float l = j ? a + (b - a) * (float(j) / tt) : a;
                float h = j + 1 == tt ? b : a + (b - a) * (float(j + 1) / tt);
                if (radial) {
                    t.y0 = l;
                    t.y1 = h;
                    t.py *= tt;
                } else {
                    t.x0 = l;
                    t.x1 = h;
                    t.px *= tt;
                }
            }
            if (tr > 1) {
                Polar own(t);
                float low = fmaxf(t.lo, fmaxf(own.ax, own.ay)), high = fminf(t.hi, fmaxf(own.bx, own.by));
                if (high > low) {
                    float a = rho(high), b = rho(low);
                    t.pd *= tr;
                    t.hi = k ? rho(a + (b - a) * k / tr) : high;
                    t.lo = k + 1 == tr ? low : rho(a + (b - a) * (k + 1) / tr);
                } else if (k)
                    t.lo = t.hi;
            }
            return t;
        }
    };
#endif
}  // namespace bolt::assembly2
