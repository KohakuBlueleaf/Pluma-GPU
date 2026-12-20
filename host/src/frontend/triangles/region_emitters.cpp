#include "region_emitters.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "surface_event.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/primitive.hpp"

namespace bolt {

    namespace detail {

        namespace {

            Real channel_sum(Colour c) {
                return c.x + c.y + c.z;
            }

        }  // namespace

        EmitterSet::EmitterSet(const Scene& scene, const RegionContent& content) {
            Real running = 0.0;
            content.each_read([&](int place, const Piece& piece) {
                const Material& m = scene.materials[static_cast<std::size_t>(piece.material)];
                if (!(channel_sum(m.emitted) > 0.0) || surface_kind(m) != SurfaceKind::LAMBERT) {
                    return;
                }
                Emitter e;
                e.piece = place;
                if (m.opacity.partial()) {
                    e.cover = [fn = content.cover_function(), pc = piece](Vec3 p) { return fn(pc, p); };
                }
                e.pc = piece;
                e.radiance = m.emitted;
                e.area = piece.area;
                e.p = piece.p;
                e.normal = piece.frame.m;
                list_.push_back(e);
                running += PI * e.area * channel_sum(e.radiance);
                cumulative_.push_back(running);
                // A two-sided triangle emits from both sides. A surface in a face looks out of its region on one
                // side only and the other side is the cell across's, which meets it at the face; where the face has
                // no cell across (the other side is met from behind here, a partly covered piece) the back is this
                // cell's emitter too.
                const bool both = piece.triangle >= 0 &&
                                  scene.triangles[static_cast<std::size_t>(piece.triangle)].two_sided &&
                                  (piece.face < 0 || (piece.two_sided && !piece.back_across));
                if (both) {
                    Emitter b = e;
                    b.back = true;
                    b.p = {e.pc.p[0], e.pc.p[2], e.pc.p[1]};
                    b.normal = -1.0 * e.pc.frame.m;
                    list_.push_back(b);
                    running += PI * b.area * channel_sum(b.radiance);
                    cumulative_.push_back(running);
                }
            });
            total_ = running;
            for (Real& c : cumulative_) {
                c /= total_;
            }
            for (std::size_t k = 0; k < list_.size(); ++k) {
                share_.push_back(k == 0 ? cumulative_[0] : cumulative_[k] - cumulative_[k - 1]);
            }
            if (list_.size() > kExactMax) {
                order_.resize(list_.size());
                for (std::size_t k = 0; k < order_.size(); ++k) {
                    order_[k] = static_cast<int>(k);
                }
                build_node(0, static_cast<int>(list_.size()));
            }
        }

        int EmitterSet::build_node(int first, int count) {
            const int self = static_cast<int>(nodes_.size());
            nodes_.emplace_back();
            const Real inf = std::numeric_limits<Real>::infinity();
            Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            Real share_min = inf, per_area_min = inf;
            for (int t = first; t < first + count; ++t) {
                const std::size_t k = static_cast<std::size_t>(order_[static_cast<std::size_t>(t)]);
                share_min = std::min(share_min, share_[k]);
                per_area_min = std::min(per_area_min, share_[k] / list_[k].area);
                for (const Vec3& p : list_[k].p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            nodes_[static_cast<std::size_t>(self)].lo = lo;
            nodes_[static_cast<std::size_t>(self)].hi = hi;
            nodes_[static_cast<std::size_t>(self)].share_min = share_min;
            nodes_[static_cast<std::size_t>(self)].per_area_min = per_area_min;
            nodes_[static_cast<std::size_t>(self)].first = first;
            nodes_[static_cast<std::size_t>(self)].count = count;
            if (count <= 4) {
                return self;
            }
            // Split at the median of the emitters' first corners along the box's longest axis.
            const Vec3 e = hi - lo;
            const int axis = e.x >= e.y && e.x >= e.z ? 0 : (e.y >= e.z ? 1 : 2);
            auto coordinate = [&](int k) {
                const Vec3& p = list_[static_cast<std::size_t>(k)].p[0];
                return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
            };
            const int half = count / 2;
            std::nth_element(order_.begin() + first, order_.begin() + first + half, order_.begin() + first + count,
                             [&](int a, int b) { return coordinate(a) < coordinate(b); });
            const int left = build_node(first, half);
            const int right = build_node(first + half, count - half);
            nodes_[static_cast<std::size_t>(self)].left = left;
            nodes_[static_cast<std::size_t>(self)].right = right;
            return self;
        }

        Real EmitterSet::density_lower(Vec3 x) const {
            const Real eps = std::numeric_limits<Real>::epsilon();
            const Real inf = std::numeric_limits<Real>::infinity();
            if (list_.empty() || !std::isfinite(x.x) || !std::isfinite(x.y) || !std::isfinite(x.z)) {
                return 0.0;
            }
            // Lowers *least to emitter k's reported density; false when x is in front of it and it has no draw (not
            // proved).
            auto exact = [&](std::size_t k, Real* least) {
                const Emitter& e = list_[k];
                Vec3 point{};
                Real omega = 0.0;
                if (triangle_point_seen(e.p, x, {0.5, 0.5}, &point, &omega)) {
                    *least = std::min(*least, share_[k] / omega);
                } else if (dot(cross(e.p[1] - e.p[0], e.p[2] - e.p[0]), x - e.p[0]) > 0.0) {
                    return false;
                }
                return true;
            };
            const Real keep = 1.0 - 64.0 * eps;
            if (list_.size() <= kExactMax) {
                Real least = inf;
                for (std::size_t k = 0; k < list_.size(); ++k) {
                    if (!exact(k, &least)) {
                        return 0.0;
                    }
                }
                return std::isfinite(least) ? keep * least : Real(0.0);
            }
            // The reported solid angle is within relative 8 eps of the true one plus an absolute eps / 100
            // (triangle_point_seen takes the triple product from h: the largest error measured is 1.1 eps relative
            // and 8e-4 eps absolute).
            const Real rel = 1.0 + 8.0 * eps, absolute = 0.01 * eps;
            auto node_bound = [&](const Node& n) {
                const Real dx = std::max({n.lo.x - x.x, x.x - n.hi.x, Real(0.0)});
                const Real dy = std::max({n.lo.y - x.y, x.y - n.hi.y, Real(0.0)});
                const Real dz = std::max({n.lo.z - x.z, x.z - n.hi.z, Real(0.0)});
                Real b = n.share_min / (2.0 * PI * rel + absolute);
                const Real near = n.per_area_min * (dx * dx + dy * dy + dz * dz);
                if (near > 0.0) {
                    b = std::max<Real>(b, 1.0 / (rel / near + absolute / n.share_min));
                }
                return b;
            };
            struct Item {
                Real value;
                int node;  // -1: an emitters' exact value
            };
            std::vector<Item> heap;
            auto later = [](const Item& a, const Item& b) { return a.value > b.value; };
            auto push = [&](Item it) {
                heap.push_back(it);
                std::push_heap(heap.begin(), heap.end(), later);
            };
            push({node_bound(nodes_[0]), 0});
            for (int step = 0; step < kRefine; ++step) {
                std::pop_heap(heap.begin(), heap.end(), later);
                const Item top = heap.back();
                heap.pop_back();
                if (top.node < 0) {
                    return std::isfinite(top.value) ? keep * top.value : Real(0.0);
                }
                const Node& n = nodes_[static_cast<std::size_t>(top.node)];
                if (n.left < 0) {
                    Real least = inf;
                    for (int t = n.first; t < n.first + n.count; ++t) {
                        if (!exact(static_cast<std::size_t>(order_[static_cast<std::size_t>(t)]), &least)) {
                            return 0.0;
                        }
                    }
                    push({least, -1});
                } else {
                    push({node_bound(nodes_[static_cast<std::size_t>(n.left)]), n.left});
                    push({node_bound(nodes_[static_cast<std::size_t>(n.right)]), n.right});
                }
            }
            std::pop_heap(heap.begin(), heap.end(), later);
            const Real value = heap.back().value;
            return std::isfinite(value) ? keep * value : Real(0.0);
        }

        std::string toward_gap_of(const Scene& scene, const RegionContent& content, const EmitterSet& emitters,
                                  bool medium_emits) {
            if (medium_emits) {
                return "the region's medium emits: a collision carries the emission in EVENT.value, which toward does "
                       "not draw (it is volume emission, not the surface's)";
            }
            const std::vector<Emitter>& list = emitters.list();
            // What the list draws, by piece: its emitters, one after another in the pieces' order.
            std::size_t at = 0;
            bool any_emission = false;
            const auto reason_of = [&](int i, const Piece& pc) -> std::string {
                const std::size_t begin = at;
                int front = 0, back = 0;
                for (; at < list.size() && list[at].piece == i; ++at) {
                    (list[at].back ? back : front) += 1;
                }
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                const bool event_emits = m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0;
                const bool listed = channel_sum(m.emitted) > 0.0;
                if (!event_emits && !listed) {
                    if (front != 0 || back != 0) {
                        return "piece " + std::to_string(i) + " is drawn by toward and its material emits nothing";
                    }
                    return "";
                }
                any_emission = true;
                if (m.emitted.x < 0.0 || m.emitted.y < 0.0 || m.emitted.z < 0.0) {
                    return "piece " + std::to_string(i) +
                           ": a negative channel of the emission (the event's and the "
                           "list's tests of 'emits' differ)";
                }
                const SurfaceKind kind = surface_kind(m);
                if (kind != SurfaceKind::LAMBERT) {
                    static const char* const names[] = {"Lambert", "mirror", "rough (metallic-roughness)", "glass",
                                                        "frosted glass"};
                    return "piece " + std::to_string(i) + " emits and is a " + names[static_cast<int>(kind)] +
                           " surface: a line meets its emission in EVENT.value, toward draws Lambert emitters only";
                }
                // The sides. The event of a line that meets the piece from behind carries emission iff the piece
                // is met from behind (the cell's piece is two-sided) and surface_cover is not dead there (the
                // parent triangle is two-sided: `dead = back && !parent.two_sided && !transmits`).
                const bool parent_two_sided = scene.triangles[static_cast<std::size_t>(pc.triangle)].two_sided;
                const bool back_events = pc.two_sided && parent_two_sided && !pc.back_across;
                if (front != 1) {
                    return "piece " + std::to_string(i) + ": its front is drawn " + std::to_string(front) +
                           " times (the line meets the front once)";
                }
                if (back != (back_events ? 1 : 0)) {
                    return "piece " + std::to_string(i) + ": the line meets its back " +
                           (back_events ? "with emission" : "without emission") + " and toward draws it " +
                           std::to_string(back) + " times" + "";
                }
                // The emitters of the piece: the material's radiance, the piece's area and corners, the coverage.
                for (std::size_t k = begin; k < at; ++k) {
                    const Emitter& e = list[k];
                    const std::array<Vec3, 3> want = e.back ? std::array<Vec3, 3>{pc.p[0], pc.p[2], pc.p[1]} : pc.p;
                    bool same = e.radiance.x == m.emitted.x && e.radiance.y == m.emitted.y &&
                                e.radiance.z == m.emitted.z && e.area == pc.area;
                    for (std::size_t c = 0; c < 3; ++c) {
                        same = same && e.p[c].x == want[c].x && e.p[c].y == want[c].y && e.p[c].z == want[c].z;
                    }
                    if (!same) {
                        return "piece " + std::to_string(i) +
                               ": the emitter's radiance, area or corners are not the piece's";
                    }
                    if (static_cast<bool>(e.cover) != m.opacity.partial()) {
                        return "piece " + std::to_string(i) + ": the coverage of the emitter and of the event differ";
                    }
                }
                return "";
            };
            std::string reason;
            content.each_read([&](int i, const Piece& pc) {
                if (reason.empty()) {
                    reason = reason_of(i, pc);
                }
            });
            if (!reason.empty()) {
                return reason;
            }
            if (!any_emission || list.empty()) {
                return "no piece of the cell emits: there is no source toward";
            }
            return "";
        }


        int EmitterSet::pick(Real x, Real* within) const {
            const std::size_t i = static_cast<std::size_t>(std::min<std::ptrdiff_t>(
                std::upper_bound(cumulative_.begin(), cumulative_.end(), x) - cumulative_.begin(),
                static_cast<std::ptrdiff_t>(list_.size()) - 1));
            const Real lo = i == 0 ? Real(0.0) : cumulative_[i - 1];
            *within = (x - lo) / (cumulative_[i] - lo);
            return static_cast<int>(i);
        }

        void EmitterSet::describe(Abilities* abilities) const {
            for (const Emitter& e : list_) {
                AnalyticEmitter a;
                a.vertices.assign(e.p.begin(), e.p.end());
                a.normal = e.normal;
                a.radiance = e.radiance;
                abilities->emitters.push_back(std::move(a));
            }
        }

        Source EmitterSet::source(std::shared_ptr<const EmitterSet> self) const {
            Source s;
            const Real inf = std::numeric_limits<Real>::infinity();
            Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            Colour power{};
            for (const Emitter& e : list_) {
                for (const Vec3& p : e.p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
                power = power + (PI * e.area) * e.radiance;
            }
            s.bounds.box_lo = lo;
            s.bounds.box_hi = hi;
            s.bounds.cone_axis = {0.0, 0.0, 1.0};
            s.bounds.cone_cosine = -1.0;
            s.bounds.power = power;
            s.analytic_count = static_cast<int>(list_.size());
            s.emit = [self](int, int of, Vec2 u, Vec2 v) {
                Real within = 0.0;
                const int k = self->pick(u.x, &within);
                const Emitter& e = self->list_[static_cast<std::size_t>(k)];
                const Real share = (k == 0 ? self->cumulative_[0]
                                           : self->cumulative_[static_cast<std::size_t>(k)] -
                                                 self->cumulative_[static_cast<std::size_t>(k) - 1]);
                const Real su = std::sqrt(within), b1 = su * (1.0 - u.y), b2 = su * u.y;
                const Vec3 point = (1.0 - su) * e.pc.p[0] + b1 * e.pc.p[1] + b2 * e.pc.p[2];
                Line l;
                l.carries = Line::Carries::LIGHT;
                l.origin = point;
                l.direction = lambert_direction(e.pc.frame, e.back, v);
                l.weight = (PI * e.area / (static_cast<Real>(of) * share)) * e.radiance;
                if (e.cover) {
                    l.weight = e.cover(point) * l.weight;
                }
                if (e.pc.face >= 0) {
                    l.start = Line::Start::INSIDE;
                    l.face = e.pc.face;
                    l.st = (1.0 - su) * e.pc.st[0] + b1 * e.pc.st[1] + b2 * e.pc.st[2];
                } else {
                    l.start = Line::Start::LEAVE;
                    // The line that would arrive at the side it emits from: along the inward
                    // normal of that side.
                    l.handle = pack_surface(e.pc, e.piece, e.back, point, -1.0 * e.normal);
                }
                return l;
            };
            s.toward = [self](Vec3 x, Vec2 u) {
                Real within = 0.0;
                const int k = self->pick(u.x, &within);
                const Emitter& e = self->list_[static_cast<std::size_t>(k)];
                const Real share = (k == 0 ? self->cumulative_[0]
                                           : self->cumulative_[static_cast<std::size_t>(k)] -
                                                 self->cumulative_[static_cast<std::size_t>(k) - 1]);
                SourceToward t;
                t.reachable = true;
                t.measure = DensityMeasure::SOLID_ANGLE;
                Vec3 point{};
                Real omega = 0.0;
                if (!triangle_point_seen(e.p, x, {within, u.y}, &point, &omega)) {
                    return t;
                }
                t.point = point;
                t.normal = e.normal;
                t.radiance = e.cover ? e.cover(point) * e.radiance : e.radiance;
                t.density = share / omega;
                return t;
            };
            return s;
        }

    }  // namespace detail

}  // namespace bolt
