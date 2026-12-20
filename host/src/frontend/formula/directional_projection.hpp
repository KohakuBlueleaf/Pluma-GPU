#pragma once
// A cell-owned directional observation of two disjoint, immutable products.
// Project patch means to shared P1 nodes once. At a hit, contract the law
// against the angular basis once, then apply the same row to <=4 nodes.
#include <map>
#include <memory>
#include "surface_cubature.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/core/sum.hpp"

namespace bolt::detail {
    namespace observation {
        using Index = std::array<int, 3>;
        template <class Visit> void simplex(Vec3 x, Visit visit) {
            Index q{}, order{0, 1, 2};
            Real f[3];
            for (int j = 0; j < 3; ++j) {
                if (!std::isfinite(x[j]) || std::abs(x[j]) >= Real(std::numeric_limits<int>::max() / 2))
                    throw std::range_error("directional chart: coordinate outside lattice");
                q[j] = int(std::floor(x[j]));
                f[j] = x[j] - q[j];
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) { return f[a] > f[b]; });
            Real last = 1;
            for (int j : order) {
                if (last > f[j])
                    visit(q, last - f[j]);
                last = f[j];
                ++q[j];
            }
            if (last > 0)
                visit(q, last);
        }

        // Flat sheets keep the native projected-solid-angle bins. Curved sheets
        // need a single cell-frame angular basis: equal indices on two patches
        // generally refer to different physical directions. Use an octahedron with
        // 4n^2+2 vertices (at least K^2 per hemisphere); adjacent faces share edges.
        struct Directions {
            int k = 0, n = 0;
            Frame frame{};
            std::vector<Vec3> axes;
            std::vector<int> index;
            int key(int i, int j, int z) const { return ((i + n) * (2 * n + 1) + j + n) * 2 + int(z < 0); }
            void prepare(const PatchSet& set, const SurfaceChart& chart) {
                k = int(std::sqrt(static_cast<Real>(set.square_count())));
                frame = set.patch(chart.id).frame;
                const bool flat = std::all_of(chart.points.begin(), chart.points.end(), [&](const auto& a) {
                    return dot(frame.m, set.patch(a.support_key).frame.m) >=
                           1 - std::numeric_limits<Real>::epsilon() * 4;
                });
                if (flat) {
                    for (int j = 0; j < k; ++j)
                        for (int i = 0; i < k; ++i)
                            axes.push_back(square_direction(frame, {(i + Real(.5)) / k, (j + Real(.5)) / k}));
                    return;
                }
                n = std::max(1, int(std::ceil(std::sqrt(static_cast<Real>(set.square_count() - 1) * Real(.5)))));
                index.assign(2 * (2 * n + 1) * (2 * n + 1), -1);
                for (int i = -n; i <= n; ++i)
                    for (int j = std::abs(i) - n; j <= n - std::abs(i); ++j) {
                        const int z = n - std::abs(i) - std::abs(j);
                        for (int h : {z, -z}) {
                            int& slot = index[key(i, j, h)];
                            if (slot >= 0)
                                continue;
                            slot = int(axes.size());
                            axes.push_back(normalize(Vec3{Real(i), Real(j), Real(h)}));
                        }
                    }
            }
            template <class F> void interpolate(Vec3 w, F add) const {
                if (!n) {
                    if (!(dot(w, frame.m) > 0))
                        return;
                    const Vec2 t = disc_to_square({dot(w, frame.t1), dot(w, frame.t2)});
                    const Real u = std::clamp(t.x * k - Real(.5), Real(0), Real(k - 1));
                    const Real v = std::clamp(t.y * k - Real(.5), Real(0), Real(k - 1));
                    const int i = int(u), j = int(v);
                    const Real a = u - i, b = v - j;
                    // Piecewise linear tents on the two triangles of a square.
                    // Matched edges, nonnegative and reproduce constant/linear data.
                    add(i + k * j, 1 - std::max(a, b));
                    if (a > b)
                        add(i + 1 + k * j, a - b);
                    if (b > a)
                        add(i + k * (j + 1), b - a);
                    if (std::min(a, b) > 0)
                        add(i + 1 + k * (j + 1), std::min(a, b));
                    return;
                }
                const Real l = std::abs(w.x) + std::abs(w.y) + std::abs(w.z);
                if (!(l > 0))
                    return;
                const Real u = std::min(Real(n), n * std::abs(w.x) / l);
                const Real v = std::min(Real(n) - u, n * std::abs(w.y) / l);
                const int i = int(u), j = int(v);
                const Real a = u - i, b = v - j;
                const auto at = [&](int x, int y, Real weight) {
                    if (!(weight > 0))
                        return;
                    const int z = n - x - y;
                    if (z < 0)
                        return;  // round-off on the equator
                    add(index[key(w.x < 0 ? -x : x, w.y < 0 ? -y : y, w.z < 0 ? -z : z)], weight);
                };
                if (a + b <= 1 || i + j + 1 >= n) {
                    at(i, j, 1 - a - b);
                    at(i + 1, j, a);
                    at(i, j + 1, b);
                } else {
                    at(i + 1, j + 1, a + b - 1);
                    at(i + 1, j, 1 - b);
                    at(i, j + 1, 1 - a);
                }
            }
        };
        struct Bin {
            Colour in{}, out{};
            Real mass = 0;
        };
        struct Chart {
            SurfaceMetric metric;
            Real pitch = 0;
            Directions directions;
            std::map<Index, std::vector<Bin>> nodes;
            int normal_axis = -1;
            Vec3 offset{};
            Vec3 coordinates(Vec3 x) const { return lattice_coordinates(x) - offset; }
            Vec3 lattice_coordinates(Vec3 x) const {
                if (!directions.n && normal_axis < 0)
                    return {dot(x, directions.frame.t1) / pitch, dot(x, directions.frame.t2) / pitch, 0};
                Vec3 q = metric.lattice(x, pitch);
                if (normal_axis == 0)
                    q.x = 0;
                else if (normal_axis == 1)
                    q.y = 0;
                else if (normal_axis == 2)
                    q.z = 0;
                return q;
            }
            void build(const SurfaceChart& chart, const PatchSet& set, std::span<const Colour> in,
                       std::span<const Colour> out, DirectionalProjection& cost) {
                metric = chart.metric;
                pitch = chart.pitch;
                directions.prepare(set, chart);
                if (!directions.n && set.patch(chart.id).face >= 0) {
                    normal_axis = 0;
                    for (int j = 1; j < 3; ++j)
                        if (std::abs(directions.frame.m[j]) > std::abs(directions.frame.m[normal_axis]))
                            normal_axis = j;
                }
                // Rebase both construction and queries by whole lattice cells, preserving basis phase.
                if (!(pitch > 0) || !std::isfinite(pitch))
                    throw std::range_error("invalid chart pitch");
                const auto origin = lattice_coordinates(chart.points.front().position);
                offset = {std::floor(origin.x), std::floor(origin.y), std::floor(origin.z)};
                const auto count = directions.axes.size();
                // Integrate each patch's basis once, independent of K and the camera.
                std::map<std::pair<int, Index>, CompensatedSum> areas;
                for (const auto& pt : chart.points)
                    simplex(coordinates(pt.position),
                            [&](Index q, Real w) { areas[{pt.support_key, q}] += pt.area * w; });
                std::vector<std::pair<int, Real>> tent;
                std::vector<Bin> bins(count);
                int previous = -1;
                for (const auto& [source, area_sum] : areas) {
                    const auto& [p, q] = source;
                    if (p != previous) {
                        previous = p;
                        const int first = set.arriving_first(p), exit = set.leaving_first(p);
                        const auto& frame = set.patch(p).frame;
                        const bool native = !directions.n && dot(frame.t1, directions.frame.t1) >=
                                                                 1 - 4 * std::numeric_limits<Real>::epsilon();
                        for (size_t i = 0; i < count; ++i) {
                            auto& b = bins[i];
                            b = {};
                            const Vec3 w = directions.axes[i];
                            b.mass = std::max(Real(0), dot(frame.m, w));
                            if (!(b.mass > 0))
                                continue;
                            if (native) {
                                b.in = in[first + i];
                                b.out = out[exit + i];
                                continue;
                            }
                            set.tent(p, w, false, &tent);
                            for (auto [s, t] : tent) {
                                b.in = b.in + t * in[s];
                                b.out = b.out + t * out[exit + s - first];
                                cost.products += 2;
                            }
                        }
                    }
                    auto& node = nodes.try_emplace(q, count).first->second;
                    for (size_t i = 0; i < count; ++i) {
                        const Real w = area_sum.value() * bins[i].mass;
                        if (!(w > 0))
                            continue;
                        node[i].mass += w;
                        node[i].in = node[i].in + w * bins[i].in;
                        node[i].out = node[i].out + w * bins[i].out;
                        cost.products += 2;
                    }
                }
                const Real unit = Real(set.square_count()) / PI;
                for (auto& [q, node] : nodes)
                    for (auto& b : node)
                        if (b.mass > 0) {
                            b.in = (unit / b.mass) * b.in;
                            b.out = (Real(1) / b.mass) * b.out;
                        }
                cost.nodes += nodes.size();
                cost.bytes +=
                    nodes.size() * count * sizeof(Bin) + count * sizeof(Vec3) + directions.index.size() * sizeof(int);
            }
            bool query(Vec3 x, Vec3 away, std::span<const WideTerm> law, ProjectedRead& r) const {
                struct Corner {
                    const Bin* bins;
                    Real w;
                };
                std::array<Corner, 4> corners{};
                int used = 0;
                simplex(coordinates(x), [&](Index key, Real w) {
                    auto i = nodes.find(key);
                    if (i != nodes.end())
                        corners[used++] = {i->second.data(), w};
                });
                if (!used)
                    return false;
                // Factor response assembly and spatial interpolation. No projection of
                // the same physical direction into a list of neighbouring patches.
                thread_local std::vector<Colour> coeff;
                coeff.assign(directions.axes.size(), Colour{});
                for (const auto& t : law)
                    directions.interpolate(t.direction, [&](int bin, Real v) {
                        coeff[bin] = coeff[bin] + v * t.weight;
                        ++r.response_terms;
                    });
                const auto blend = [&](int k, bool leaving, Colour& value) {
                    Real mass = 0;
                    for (int i = 0; i < used; ++i) {
                        const Bin& b = corners[i].bins[k];
                        if (!(b.mass > 0))
                            continue;
                        const Real w = corners[i].w;
                        mass += w;
                        const Colour v = leaving ? b.out : b.in;
                        if (v.x != 0 || v.y != 0 || v.z != 0) {
                            value = value + w * v;
                            ++r.products;
                        }
                    }
                    return mass;
                };
                Real total = 0;
                directions.interpolate(away, [&](int k, Real w) {
                    Colour f{};
                    const Real mass = blend(k, true, f);
                    if (mass > 0) {
                        r.leaving = r.leaving + (w / mass) * f;
                        total += w;
                        ++r.products;
                    }
                });
                if (!(total > 0))
                    return false;
                r.leaving = (Real(1) / total) * r.leaving;
                bool any = false;
                for (size_t k = 0; k < coeff.size(); ++k) {
                    const auto a = coeff[k];
                    if (a.x == 0 && a.y == 0 && a.z == 0)
                        continue;
                    Colour f{};
                    const Real mass = blend(int(k), false, f);
                    if (mass > 0) {
                        r.arriving = r.arriving + ((Real(1) / mass) * a) * f;
                        ++r.products;
                        any = true;
                    }
                }
                return any;
            }
        };
    }  // namespace observation
    inline DirectionalProjection project_directions(const PatchSet& set, std::span<const Colour> in,
                                                    std::span<const Colour> out) {
        if (in.size() != size_t(set.arriving_count()) || out.size() != size_t(set.leaving_count()))
            throw std::logic_error("directional projection: inconsistent state count");
        auto charts = std::make_shared<std::map<int, observation::Chart>>();
        DirectionalProjection product;
        for (const auto& chart : surface_cubature(set, {}, {}, {}, true)) {
            if (!chart.points.empty())
                (*charts)[chart.id].build(chart, set, in, out, product);
        }
        product.data = charts;
        product.query = [charts](int id, Vec3 x, Vec3 away, std::span<const WideTerm> law, ProjectedRead& r) {
            const auto it = charts->find(id);
            return it != charts->end() && it->second.query(x, away, law, r);
        };
        return product;
    }
}  // namespace bolt::detail
