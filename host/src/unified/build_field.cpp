#include "bolt/unified/build_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <unordered_map>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t FIELD_STREAM = 2ULL << 60;
        // What the jitter's numbers decide (event 0 of a ray; a walk's are events >=
        // 1).
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;
        // The draw of the one line an event takes (see walk).
        constexpr std::uint64_t PURPOSE_ONE_LINE = 15;

        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // A thread's accumulator of one column over the cell's out-entries: a flat
        // array and the list of the entries touched.
        struct Column {
            std::vector<Colour> value;
            std::vector<char> seen;
            std::vector<int> touched;
            explicit Column(int out_count)
                : value(static_cast<std::size_t>(out_count)), seen(static_cast<std::size_t>(out_count), 0) {}
            void add(int out, Colour w) {
                const std::size_t o = static_cast<std::size_t>(out);
                if (!seen[o]) {
                    seen[o] = 1;
                    touched.push_back(out);
                }
                value[o] = value[o] + w;
            }
            // The column as (row, value) in increasing row, and the accumulator
            // cleared.
            void take(std::vector<int>& rows, std::vector<Colour>& vals) {
                std::sort(touched.begin(), touched.end());
                for (const int o : touched) {
                    rows.push_back(o);
                    vals.push_back(value[static_cast<std::size_t>(o)]);
                    value[static_cast<std::size_t>(o)] = {};
                    seen[static_cast<std::size_t>(o)] = 0;
                }
                touched.clear();
            }
        };

        struct Fate {
            // The exits of the column's lines, in the order they were made, and the distance from
            // the line's start to each exit point.
            std::vector<BuiltExit> exits;
            std::vector<Real> reach;
            // The sub-cell of each field-law exit in its out-entry (SubCells::of; 0 for the others).
            std::vector<unsigned char> sub_cell;
            // Fine content met by the column's lines (Answer::Fine): holes crossed, boards met.
            long fine_passes = 0, fine_blocks = 0;
            Colour absorbed{}, cut{}, lost{};
            // The weight a work budget ended (Answer::unresolved): its own fate, not absorbed.
            Colour unresolved{};
            // The weight that reached an out-entry (kept and mixed together).
            Colour landed{};
            // The calls the column's lines made of the ray part: answers (the segments:
            // a line's way from one answer to the next), of them the events, and line draws.
            long answers = 0, events = 0, draws = 0;
        };

        // One line of a walk and the events it has had.
        struct Pending {
            Line line;
            int events = 0;
            // The line has gone through a field-law line (i = n of an event) at least
            // once: what it brings to an out-entry is mixed.
            bool mixed = false;
            // The line was not the heaviest of an event of its chain: at its next event it
            // takes ONE of the event's lines.
            bool one_line = false;
        };

        // The walk of one starting line through the cell's ray part: to a pass
        // (deposited at its out-entry), an end, an emitter, or the cut. An event gives
        // the ray part's own n lines and the field part's one line (i = n) drawn by the
        // cell's law with numbers keyed by the line. A line that was the heaviest of its
        // event's lines goes on by all of them (the heaviest as itself, the others as
        // lines that take one at their next event); any other takes ONE of them at its
        // event, drawn in proportion to their weights (the largest channel) and carrying
        // their sum, so that no light is created or cut and a chain stays one line long
        // (the lamp side's follower takes the same rule: docs/implementation.md 6.5). Every
        // exit is handed on (fate.exits): how it is shared between the field and the rays is
        // decided after all the cell's lines are walked (ray_share).
        void walk(const RayPart& rays, const EntryLocator& locator, const Line& start, int max_events, Fate& fate) {
            Discard row;
            const Real floor = numerics().builder_cut_weight * largest(start.weight);
            std::vector<Pending> stack;
            stack.push_back({start, 0});
            std::vector<Pending> children;
            while (!stack.empty()) {
                const Pending cur = stack.back();
                stack.pop_back();
                Line asked = cur.line;
                asked.rows = false;
                const Answer a = rays.answer(asked, row);
                ++fate.answers;
                fate.fine_passes += a.fine.passes;
                fate.fine_blocks += a.fine.blocked ? 1 : 0;
                switch (a.kind) {
                    case Answer::Kind::PASS: {
                        const int out = locator.find(a.face, a.st, a.direction);
                        if (out < 0) {
                            fate.lost = fate.lost + a.weight;
                        } else {
                            BuiltExit x;
                            x.out = out;
                            x.face = a.face;
                            x.st = a.st;
                            x.direction = a.direction;
                            x.weight = a.weight;
                            x.start = largest(start.weight);
                            x.key = cur.line.key;
                            x.field_law = cur.mixed;
                            fate.exits.push_back(x);
                            fate.reach.push_back(length(a.point - start.origin));
                            fate.landed = fate.landed + a.weight;
                        }
                        fate.absorbed = fate.absorbed + (cur.line.weight - a.weight);
                        break;
                    }
                    case Answer::Kind::ENDED:
                        if (a.unresolved.x > 0.0 || a.unresolved.y > 0.0 || a.unresolved.z > 0.0) {
                            // Ended by the cell's work budget (a line trapped in glass): the weight it still
                            // carried is `unresolved`, what the cell took before it is absorbed.
                            fate.unresolved = fate.unresolved + a.unresolved;
                            fate.absorbed = fate.absorbed + (cur.line.weight - a.unresolved);
                            break;
                        }
                        fate.absorbed = fate.absorbed + cur.line.weight;
                        break;
                    case Answer::Kind::EMIT:
                        fate.absorbed = fate.absorbed + cur.line.weight;
                        break;
                    case Answer::Kind::EVENT: {
                        ++fate.events;
                        children.clear();
                        const std::uint64_t e = static_cast<std::uint64_t>(cur.events);
                        for (int i = 0; i <= a.lines; ++i) {
                            const std::uint64_t key = mix64(cur.line.key ^ (e << 20) ^ i);
                            ++fate.draws;
                            const LineDraw d = rays.line(a.handle, i,
                                                         {keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_U),
                                                          keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_V)});
                            const Colour w = cur.line.weight * d.weight;
                            if (!(largest(w) > 0.0)) {
                                continue;
                            }
                            Pending next;
                            next.line.start = Line::Start::LEAVE;
                            next.line.carries = cur.line.carries;
                            next.line.handle = a.handle;
                            next.line.origin = d.origin;
                            next.line.direction = d.direction;
                            next.line.weight = w;
                            next.line.channel = cur.line.channel;
                            next.line.key = key;
                            next.events = cur.events + 1;
                            next.mixed = cur.mixed || i == a.lines;
                            children.push_back(std::move(next));
                        }
                        if (children.size() > 1) {
                            if (cur.one_line) {
                                Real sum = 0.0;
                                for (const Pending& c : children) {
                                    sum += largest(c.line.weight);
                                }
                                Real u = sum * keyed_uniform(mix64(cur.line.key ^ (e << 20)), 0, 0, PURPOSE_ONE_LINE);
                                std::size_t k = 0;
                                for (; k + 1 < children.size(); ++k) {
                                    if (u < largest(children[k].line.weight)) {
                                        break;
                                    }
                                    u -= largest(children[k].line.weight);
                                }
                                Pending one = std::move(children[k]);
                                one.line.weight = (sum / largest(one.line.weight)) * one.line.weight;
                                // It stays a line that takes one: the chain stays one line long.
                                one.one_line = true;
                                children.clear();
                                children.push_back(std::move(one));
                            } else {
                                std::size_t heaviest = 0;
                                for (std::size_t k = 1; k < children.size(); ++k) {
                                    if (largest(children[k].line.weight) > largest(children[heaviest].line.weight)) {
                                        heaviest = k;
                                    }
                                }
                                for (std::size_t k = 0; k < children.size(); ++k) {
                                    children[k].one_line = k != heaviest;
                                }
                            }
                        }
                        Colour carried{};
                        for (Pending& c : children) {
                            carried = carried + c.line.weight;
                            if (largest(c.line.weight) <= floor || c.events >= max_events) {
                                fate.cut = fate.cut + c.line.weight;
                                continue;
                            }
                            stack.push_back(std::move(c));
                        }
                        fate.absorbed = fate.absorbed + (cur.line.weight - carried);
                        break;
                    }
                }
            }
        }

        // The area-preserving map of the unit square onto the triangle (a, b, c).
        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, Real u, Real v) {
            const Real su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

        // One stratum of a piece's positions: a sub-cell (x, y) of k x k of the
        // triangle (a, b, c), with its weight (an area).
        struct Stratum {
            Vec2 a, b, c;
            int x = 0, y = 0, k = 1;
            Real weight = 0.0;
            // A stratum of equal area cut along a piece's fan (k = 0): its number among
            // the `of` strata of the piece.
            int s = 0, of = 0;
        };

        // One fan triangle of a piece, with the area before it along the fan.
        struct FanTriangle {
            Vec2 a, b, c;
            Real before = 0.0, area = 0.0;
        };

        // The area of the grid cell a piece lies in, in the cell's frame.
        Real grid_cell_area(const FaceGeometry& g) {
            Vec2 lo, hi;
            bounds(g.polygon, lo, hi);
            return (hi.x - lo.x) / g.grid.nu * ((hi.y - lo.y) / g.grid.nv) * g.scale();
        }

        // The strata of a piece's positions. The lines of an in-entry are a count of the
        // entry, not of its polygons: a piece of exactly two fan triangles of equal area
        // (a plain rectangle) has the two triangles, triangle t cut into k_t x k_t
        // sub-cells, k_t = max(1, round(l_p sqrt(A_t / A_cell))), each a stratum of weight
        // A_t / k_t^2. Any other piece has the number of strata that a plain rectangle of
        // its area has, N = 2 max(1, round(l_p sqrt(A / (2 A_cell))))^2, each of the area
        // A / N: the cumulative area along the piece's fan triangles, in their order, cut
        // into N equal intervals (a stratum may lie across several triangles; `fan` is
        // filled for stratum_point). A line takes its position by jittering inside its
        // stratum with numbers of its own: no two lines share a position.
        std::vector<Stratum> piece_strata(const FaceGeometry& g, const EntryPiece& pc, int l_p,
                                          std::vector<FanTriangle>& fan) {
            const Real cell = grid_cell_area(g);
            fan.clear();
            Real total = 0.0;
            for (const Polygon& poly : pc.polygons) {
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Vec2 a = poly[0], b = poly[i], c = poly[i + 1];
                    const Real area_t = 0.5 * std::abs(cross(b - a, c - a)) * g.scale();
                    if (area_t == 0.0) {
                        continue;
                    }
                    fan.push_back({a, b, c, total, area_t});
                    total += area_t;
                }
            }
            std::vector<Stratum> out;
            if (fan.size() == 2 && std::abs(fan[0].area - fan[1].area) <= numerics().piece_polygon_sliver * total) {
                for (const FanTriangle& f : fan) {
                    const int k = std::max(1, static_cast<int>(std::lround(l_p * std::sqrt(f.area / cell))));
                    const Real w = f.area / (static_cast<Real>(k) * k);
                    for (int y = 0; y < k; ++y) {
                        for (int x = 0; x < k; ++x) {
                            out.push_back({f.a, f.b, f.c, x, y, k, w, 0, 0});
                        }
                    }
                }
                return out;
            }
            if (fan.empty()) {
                return out;
            }
            const int k = std::max(1, static_cast<int>(std::lround(l_p * std::sqrt(total / (2.0 * cell)))));
            const int n = 2 * k * k;
            for (int s = 0; s < n; ++s) {
                out.push_back({{}, {}, {}, 0, 0, 0, total / n, s, n});
            }
            return out;
        }

        // The point of a stratum jittered by the line's own numbers.
        Vec2 stratum_point(const Stratum& t, const std::vector<FanTriangle>& fan, std::uint64_t stream,
                           std::uint64_t ray) {
            const Real ju = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U);
            const Real jv = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V);
            if (t.k > 0) {
                return triangle_map(t.a, t.b, t.c, (t.x + ju) / t.k, (t.y + jv) / t.k);
            }
            // The area along the fan drawn uniformly inside the stratum's interval; in
            // its triangle the fraction f of the triangle's area (the apex strip) and
            // r = sqrt(v) along the strip: uniform over the stratum.
            const Real total = fan.back().before + fan.back().area;
            const Real at = (t.s + ju) * (total / t.of);
            std::size_t i = 0;
            while (i + 1 < fan.size() && at >= fan[i + 1].before) {
                ++i;
            }
            const FanTriangle& f = fan[i];
            const Real fraction = std::min<Real>(1.0, std::max<Real>(0.0, (at - f.before) / f.area));
            const Vec2 far = f.b + fraction * (f.c - f.b);
            return f.a + std::sqrt(jv) * (far - f.a);
        }

        // The key of a piece's rays: the run's stream, its face, grid cell and rank
        // among the pieces of its grid cell.
        std::uint64_t piece_stream(const CellEntries& entries, std::size_t p, std::uint64_t run, int rank) {
            const EntryPiece& pc = entries.pieces[p];
            std::uint64_t h = mix64(FIELD_STREAM ^ run);
            h = mix64(h ^ static_cast<std::uint64_t>(pc.face));
            h = mix64(h ^ static_cast<std::uint64_t>(pc.iu));
            h = mix64(h ^ static_cast<std::uint64_t>(pc.iv));
            return mix64(h ^ static_cast<std::uint64_t>(rank));
        }

        // The starting lines of the in-entry of square k of a piece (its strata, its stream), in the
        // order walked: by stratum, then the l_d x l_d sub-squares. Every line has its own position and
        // direction (jittered inside its stratum and sub-square by its own numbers): lines and columns
        // sample independently, so the error of a sum over them is the sum of their errors. (A position
        // shared by a column's lines, or by the columns of a piece, puts one position error into all of
        // them: a block's sum then has up to K^2 l_d^2 times the binomial variance where the position
        // decides the landing, as on a thin box.)
        std::vector<Line> entry_lines(const FaceGeometry& face, const Frame& frame, const EntryPiece& pc,
                                      const std::vector<Stratum>& strata, const std::vector<FanTriangle>& fan,
                                      std::uint64_t stream, int k, int K, int l_d) {
            Real total = 0.0;
            for (const Stratum& wp : strata) {
                total += wp.weight;
            }
            std::vector<Line> lines;
            lines.reserve(strata.size() * static_cast<std::size_t>(l_d * l_d));
            std::uint64_t ray = 0;
            for (const Stratum& wp : strata) {
                const Real each = wp.weight / (total * l_d * l_d);
                for (int b = 0; b < l_d; ++b) {
                    for (int a = 0; a < l_d; ++a, ++ray) {
                        const Vec2 s{(k % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) / l_d) / K,
                                     (k / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) / l_d) / K};
                        Line line;
                        line.start = Line::Start::ENTER;
                        line.face = pc.face;
                        line.st = stratum_point(wp, fan, stream, ray);
                        line.origin = face.point(line.st);
                        line.direction = face_square_direction(frame, s, false);
                        line.weight = {each, each, each};
                        line.key = mix64(stream ^ ray);
                        lines.push_back(line);
                    }
                }
            }
            return lines;
        }

        // Every piece's rank among the pieces of its grid cell, in the entries' order.
        std::vector<int> ranks(const CellEntries& entries) {
            std::map<std::array<int, 3>, int> next;
            std::vector<int> out;
            for (const EntryPiece& pc : entries.pieces) {
                out.push_back(next[{pc.face, pc.iu, pc.iv}]++);
            }
            return out;
        }

    }  // namespace

    namespace {

        // build_field_part, its lines walked here (walks null) or given.
        BuiltFieldPart build_part(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts,
                                  bool with_part, const FieldWalks* walks) {
            if (!cell.rays.present()) {
                throw std::invalid_argument("build_field_part: the cell has no ray part");
            }
            if (counts.l_p < 1 || counts.l_d < 1 || counts.max_events < 1) {
                throw std::invalid_argument("build_field_part: the counts must be at least 1");
            }
            const EntryLocator locator(cell.geometry, entries);
            const int n_in = entries.in_count(), n_out = entries.out_count();
            if (walks && (walks->line_start.size() != static_cast<std::size_t>(n_in) + 1 ||
                          walks->exit_start.size() != static_cast<std::size_t>(n_in) + 1 ||
                          walks->absorbed.size() != static_cast<std::size_t>(n_in))) {
                throw std::invalid_argument("build_field_part: the walks given are not the cell's in-entries'");
            }
            const int n_pieces = static_cast<int>(entries.pieces.size());
            const int K = cell.geometry.K;
            const std::vector<int> rank = ranks(entries);
            const SubCells sub(cell.geometry, entries);
            // The outcome classes of a line: no exit (0), an exit with no field-law event (1: a
            // pass or a ray line), and the face it leaves by after a field-law event (2 + face).
            const int classes = 2 + static_cast<int>(cell.geometry.faces.size());
            BuiltFieldPart built;
            built.losses.absorbed.assign(static_cast<std::size_t>(n_in), {});
            built.losses.cut = built.losses.absorbed;
            built.losses.lost = built.losses.absorbed;
            built.losses.unresolved = built.losses.absorbed;
            built.rays.assign(static_cast<std::size_t>(n_in), 0);
            built.answers.assign(static_cast<std::size_t>(n_in), 0);
            built.column_se.assign(static_cast<std::size_t>(n_in), Colour{});
            built.in_spread.assign(static_cast<std::size_t>(n_in), 0.0);
            built.in_spread_noise.assign(static_cast<std::size_t>(n_in), 0.0);
            built.in_side.assign(static_cast<std::size_t>(n_in), 0);
            built.in_fine.assign(static_cast<std::size_t>(n_in), 0.0);
            built.in_fine_noise.assign(static_cast<std::size_t>(n_in), 0.0);
            built.in_holes.assign(static_cast<std::size_t>(n_in), 0.0);
            // By in-entry: the exits of its lines, and what it hands on (out-entry, value).
            std::vector<std::vector<BuiltExit>> exits_of(static_cast<std::size_t>(n_in));
            std::vector<std::vector<std::pair<int, Real>>> hand_of(static_cast<std::size_t>(n_in));
            std::vector<std::vector<unsigned char>> sub_of(static_cast<std::size_t>(n_in));
            long total_rays = 0, total_answers = 0, total_events = 0, total_draws = 0;
#pragma omp parallel reduction(+ : total_rays, total_answers, total_events, total_draws)
            {
#pragma omp for schedule(dynamic, 1)
                for (int p = 0; p < n_pieces; ++p) {
                    const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(p)];
                    const FaceGeometry& face = cell.geometry.faces[static_cast<std::size_t>(pc.face)];
                    const Frame frame = face.frame();
                    const std::uint64_t base = piece_stream(entries, static_cast<std::size_t>(p), counts.stream,
                                                            rank[static_cast<std::size_t>(p)]);
                    std::vector<FanTriangle> fan;
                    const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p, fan);
                    const EntryGroup group = entries.in_group[static_cast<std::size_t>(p)];
                    // The piece's lines by the cell they start in (a grid as fine as the pooled lines
                    // carry: CHI_SQUARE_MIN_EXPECTED lines a cell, each cell cut by the entry's four
                    // direction quarters) and their outcome class.
                    const int grid_cells = grid_side(
                        static_cast<Real>(K) * K * static_cast<Real>(strata.size()) * counts.l_d * counts.l_d, 4);
                    const PieceGrid& start_grid = sub.grid(p, grid_cells);
                    const int table_rows = 4 * grid_cells * grid_cells;
                    std::vector<Real> table(static_cast<std::size_t>(table_rows) * classes, 0.0);
                    // The piece's lines that crossed a hole or met a board of an alpha-tested surface.
                    long pool_lines = 0, pool_fine = 0, pool_crossed = 0, pool_met = 0;
                    for (int k = 0; k < K * K; ++k) {
                        const int e = group.first + k;
                        const std::uint64_t stream = mix64(base ^ static_cast<std::uint64_t>(k));
                        const std::vector<Line> lines =
                            entry_lines(face, frame, pc, strata, fan, stream, k, K, counts.l_d);
                        // The walks made elsewhere (build_field_part's second form), or none: walked here.
                        const std::size_t ce0 = static_cast<std::size_t>(e);
                        const std::size_t l0 = walks ? static_cast<std::size_t>(walks->line_start[ce0]) : 0;
                        Fate fate;
                        if (walks) {
                            const std::size_t x0 = static_cast<std::size_t>(walks->exit_start[ce0]),
                                              x1 = static_cast<std::size_t>(walks->exit_start[ce0 + 1]);
                            if (static_cast<std::size_t>(walks->line_start[ce0 + 1]) - l0 != lines.size() ||
                                (!lines.empty() &&
                                 static_cast<std::size_t>(walks->exits_after[l0 + lines.size() - 1]) != x1 - x0)) {
                                throw std::invalid_argument(
                                    "build_field_part: the walks given are not the entry's lines'");
                            }
                            fate.exits.assign(walks->exits.begin() + static_cast<long>(x0),
                                              walks->exits.begin() + static_cast<long>(x1));
                            fate.reach.assign(walks->reach.begin() + static_cast<long>(x0),
                                              walks->reach.begin() + static_cast<long>(x1));
                        }
                        std::map<int, Real> hand;
                        std::uint64_t ray = 0;
                        // The sums that give the sampling error of the column's total
                        // weight (per channel): each line is an independent draw of the
                        // share its stratum stands for, so the variance of the total is
                        // estimated by sum (x - s y)^2 with y the weighted mean of x / s.
                        Real sxx[3] = {0, 0, 0}, sxs[3] = {0, 0, 0}, sss = 0.0;
                        Colour sx{};
                        for (; ray < lines.size(); ++ray) {
                            const Line& line = lines[static_cast<std::size_t>(ray)];
                            const Real each = line.weight.x;
                            const Colour before = fate.landed;
                            const long passes_before = fate.fine_passes, blocks_before = fate.fine_blocks;
                            std::size_t first_exit = fate.exits.size(), end_exit = 0;
                            if (walks) {
                                const std::size_t i = l0 + static_cast<std::size_t>(ray);
                                first_exit = ray > 0 ? static_cast<std::size_t>(walks->exits_after[i - 1]) : 0;
                                end_exit = static_cast<std::size_t>(walks->exits_after[i]);
                                fate.landed = walks->landed_after[i];
                                fate.fine_passes = walks->passes_after[i];
                                fate.fine_blocks = walks->blocks_after[i];
                            } else {
                                walk(cell.rays, locator, line, counts.max_events, fate);
                                end_exit = fate.exits.size();
                            }
                            {
                                // The line's outcome: its heaviest exit.
                                int outcome = 0;
                                Real heaviest = 0.0;
                                for (std::size_t x = first_exit; x < end_exit; ++x) {
                                    const Real w = largest(fate.exits[x].weight);
                                    if (outcome == 0 || w > heaviest) {
                                        heaviest = w;
                                        outcome = fate.exits[x].field_law ? 2 + fate.exits[x].face : 1;
                                    }
                                }
                                table[static_cast<std::size_t>(4 * start_grid.cell(line.st) +
                                                               sub.direction_quarter(false, e, line.direction)) *
                                          classes +
                                      outcome] += 1.0;
                                // What the exits hand on of a pattern: weight x the hand-on
                                // factor (ray_share.hpp: 0 by default, the receivers' direct spread alone).
                                fate.sub_cell.resize(fate.exits.size(), 0);
                                for (std::size_t x = first_exit; x < end_exit; ++x) {
                                    const BuiltExit& ex = fate.exits[x];
                                    const Real area = entries
                                                          .pieces[static_cast<std::size_t>(
                                                              entries.out_ref[static_cast<std::size_t>(ex.out)].piece)]
                                                          .area;
                                    const Real t2 = fate.reach[x] * fate.reach[x] / area;
                                    const Real carried = (ex.weight.x + ex.weight.y + ex.weight.z) / 3.0 *
                                                         hand_on_factor(counts.hand_on, t2);
                                    if (!ex.field_law) {
                                        continue;
                                    }
                                    fate.sub_cell[x] =
                                        static_cast<unsigned char>(sub.of(true, ex.out, ex.st, ex.direction));
                                    hand[ex.out] += carried;
                                }
                                // Fine content the line met (alpha-tested surfaces).
                                {
                                    const bool crossed = fate.fine_passes > passes_before;
                                    const bool met = fate.fine_blocks > blocks_before;
                                    pool_lines += 1;
                                    pool_crossed += crossed ? 1 : 0;
                                    pool_met += met ? 1 : 0;
                                    pool_fine += crossed || met ? 1 : 0;
                                }
                            }
                            const Colour x = fate.landed - before;
                            for (int ch = 0; ch < 3; ++ch) {
                                sxx[ch] += x[ch] * x[ch];
                                sxs[ch] += x[ch] * each;
                            }
                            sss += each * each;
                            sx = sx + x;
                        }
                        if (walks) {
                            fate.absorbed = walks->absorbed[ce0];
                            fate.cut = walks->cut[ce0];
                            fate.lost = walks->lost[ce0];
                            fate.unresolved = walks->unresolved[ce0];
                            fate.answers = walks->answers[ce0];
                            fate.events = walks->events[ce0];
                            fate.draws = walks->draws[ce0];
                        }
                        const std::size_t ce = static_cast<std::size_t>(e);
                        exits_of[ce] = std::move(fate.exits);
                        sub_of[ce] = std::move(fate.sub_cell);
                        sub_of[ce].resize(exits_of[ce].size(), 0);
                        hand_of[ce].assign(hand.begin(), hand.end());
                        built.losses.absorbed[ce] = fate.absorbed;
                        built.losses.cut[ce] = fate.cut;
                        built.losses.lost[ce] = fate.lost;
                        built.losses.unresolved[ce] = fate.unresolved;
                        built.rays[ce] = static_cast<int>(ray);
                        {
                            // y = sum x / sum s (the shares sum to 1); the error of the
                            // total is sqrt(sum x^2 - 2 y sum x s + y^2 sum s^2).
                            Colour se{};
                            for (int ch = 0; ch < 3; ++ch) {
                                const Real y = sx[ch];
                                const Real v = sxx[ch] - 2.0 * y * sxs[ch] + y * y * sss;
                                (ch == 0 ? se.x : ch == 1 ? se.y : se.z) = std::sqrt(std::max<Real>(0.0, v));
                            }
                            built.column_se[ce] = se;
                        }
                        built.answers[ce] = fate.answers;
                        total_rays += static_cast<long>(ray);
                        total_answers += fate.answers;
                        total_events += fate.events;
                        total_draws += fate.draws;
                    }
                    // Fine content: the share of the piece's lines that met it, where both outcomes occur.
                    const Real fine_share = pool_crossed > 0 && pool_met > 0 && pool_lines > 0
                                                ? static_cast<Real>(pool_fine) / static_cast<Real>(pool_lines)
                                                : 0.0;
                    const Real fine_noise =
                        pool_lines > 0 ? std::sqrt(fine_share * (1.0 - fine_share) / static_cast<Real>(pool_lines))
                                       : 0.0;
                    for (int k = 0; k < K * K; ++k) {
                        built.in_fine[static_cast<std::size_t>(group.first + k)] = fine_share;
                        built.in_fine_noise[static_cast<std::size_t>(group.first + k)] = fine_noise;
                        built.in_holes[static_cast<std::size_t>(group.first + k)] =
                            pool_lines > 0 ? static_cast<Real>(pool_crossed) / static_cast<Real>(pool_lines) : 0.0;
                    }
                    Real noise = 0.0;
                    const Real spread = table_effect(table, table_rows, classes, true, &noise);
                    for (int k = 0; k < K * K; ++k) {
                        built.in_spread[static_cast<std::size_t>(group.first + k)] = spread;
                        built.in_spread_noise[static_cast<std::size_t>(group.first + k)] = noise;
                        built.in_side[static_cast<std::size_t>(group.first + k)] = grid_cells;
                    }
                }
            }
            built.total_rays = total_rays;
            built.total_answers = total_answers;
            built.total_events = total_events;
            built.total_line_draws = total_draws;
            // The beams: the lines of one IN-FACE that leave by an out-entry after a field-law event
            // (a line that came in by another face is another beam: its light is another light),
            // `slots` = the faces + 1 (the last slot: lines that start inside, none here), and the
            // same lines pooled over the entries of the out-entry's piece by the cells of a grid of
            // the piece as fine as they carry.
            const int slots = static_cast<int>(cell.geometry.faces.size()) + 1;
            built.slots = slots;
            {
                const auto in_face = [&](int e) {
                    return entries.pieces[static_cast<std::size_t>(entries.in_ref[static_cast<std::size_t>(e)].piece)]
                        .face;
                };
                const std::size_t n_keys = static_cast<std::size_t>(n_pieces) * static_cast<std::size_t>(slots);
                // Pass 1: the pooled sums by (out piece, in-face), then the side of each grid.
                std::vector<Real> psum(n_keys, 0.0), psq(n_keys, 0.0);
                built.exit_start.assign(1, 0);
                built.hand_start.assign(1, 0);
                for (int e = 0; e < n_in; ++e) {
                    const std::size_t ce = static_cast<std::size_t>(e);
                    const int f = in_face(e);
                    for (const BuiltExit& x : exits_of[ce]) {
                        if (x.field_law) {
                            const std::size_t key =
                                static_cast<std::size_t>(entries.out_ref[static_cast<std::size_t>(x.out)].piece) *
                                    slots +
                                f;
                            const Real w = (x.weight.x + x.weight.y + x.weight.z) / 3.0;
                            psum[key] += w;
                            psq[key] += w * w;
                        }
                    }
                }
                std::vector<int> side(n_keys, 0);
#pragma omp parallel for schedule(dynamic, 16)
                for (int piece = 0; piece < n_pieces; ++piece) {
                    for (int f = 0; f < slots; ++f) {
                        const std::size_t key = static_cast<std::size_t>(piece) * slots + f;
                        if (psq[key] > 0.0) {
                            side[key] = grid_side(psum[key] * psum[key] / psq[key], 1);
                            (void)sub.grid(piece, side[key]);
                        }
                    }
                }
                // Pass 2: the counts, by (out-entry, in-face) with the entry's own 16 sub-cells and by
                // (out piece, in-face) with the grid's cells.
                std::unordered_map<std::size_t, BeamCount> own;
                std::unordered_map<std::size_t, BinCount> pooled;
                for (int e = 0; e < n_in; ++e) {
                    const std::size_t ce = static_cast<std::size_t>(e);
                    const int f = in_face(e);
                    for (std::size_t k = 0; k < exits_of[ce].size(); ++k) {
                        const BuiltExit& x = exits_of[ce][k];
                        if (x.field_law) {
                            const int piece = entries.out_ref[static_cast<std::size_t>(x.out)].piece;
                            const std::size_t pkey = static_cast<std::size_t>(piece) * slots + f;
                            const Real w = (x.weight.x + x.weight.y + x.weight.z) / 3.0;
                            own[static_cast<std::size_t>(x.out) * slots + f].add(sub_of[ce][k], w);
                            // A beam with no weight (its exits all carry none) has no grid: nothing to
                            // count.
                            if (side[pkey] < 1) {
                                continue;
                            }
                            BinCount& pool = pooled[pkey];
                            const PieceGrid& grid = sub.grid(piece, side[pkey]);
                            if (pool.bin.empty()) {
                                pool = BinCount(side[pkey] * side[pkey]);
                            }
                            pool.add(grid.cell(x.st), w);
                        }
                    }
                    built.exits.insert(built.exits.end(), exits_of[ce].begin(), exits_of[ce].end());
                    built.exit_start.push_back(static_cast<int>(built.exits.size()));
                    std::vector<BuiltExit>().swap(exits_of[ce]);
                    std::vector<unsigned char>().swap(sub_of[ce]);
                    for (const auto& [out, value] : hand_of[ce]) {
                        built.hand_out.push_back(out);
                        built.hand_value.push_back(value);
                    }
                    built.hand_start.push_back(static_cast<int>(built.hand_out.size()));
                }
                built.beam.assign(static_cast<std::size_t>(n_out) * slots, BeamStat{});
                built.beam_side.assign(static_cast<std::size_t>(n_out) * slots, 0);
                std::vector<std::size_t> keys;
                keys.reserve(own.size());
                for (const auto& [key, count] : own) {
                    keys.push_back(key);
                }
#pragma omp parallel for schedule(static)
                for (long i = 0; i < static_cast<long>(keys.size()); ++i) {
                    const std::size_t key = keys[static_cast<std::size_t>(i)];
                    const int out = static_cast<int>(key / slots), f = static_cast<int>(key % slots);
                    const int piece = entries.out_ref[static_cast<std::size_t>(out)].piece;
                    const std::size_t pkey = static_cast<std::size_t>(piece) * slots + f;
                    built.beam[key] = beam_stat(own.at(key), sub.measure(true, out), pooled.at(pkey),
                                                sub.grid(piece, side[pkey]).measure);
                    built.beam_side[key] = side[pkey];
                }
            }
            if (with_part) {
                built.part = make_field_part(built, entries, built_shares(built, counts.share, {}));
            }
            return built;
        }

    }  // namespace

    BuiltFieldPart build_field_part(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts,
                                    bool with_part) {
        return build_part(cell, entries, counts, with_part, nullptr);
    }

    BuiltFieldPart build_field_part(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts,
                                    bool with_part, const FieldWalks& walks) {
        return build_part(cell, entries, counts, with_part, &walks);
    }

    std::vector<std::vector<Line>> field_start_lines(const UnifiedCell& cell, const CellEntries& entries,
                                                     const FieldBuildCounts& counts) {
        if (counts.l_p < 1 || counts.l_d < 1) {
            throw std::invalid_argument("field_start_lines: the counts must be at least 1");
        }
        const int K = cell.geometry.K;
        const std::vector<int> rank = ranks(entries);
        std::vector<std::vector<Line>> out(static_cast<std::size_t>(entries.in_count()));
        const long n_pieces = static_cast<long>(entries.pieces.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (long q = 0; q < n_pieces; ++q) {
            const std::size_t p = static_cast<std::size_t>(q);
            const EntryPiece& pc = entries.pieces[p];
            const FaceGeometry& face = cell.geometry.faces[static_cast<std::size_t>(pc.face)];
            const Frame frame = face.frame();
            const std::uint64_t base = piece_stream(entries, p, counts.stream, rank[p]);
            std::vector<FanTriangle> fan;
            const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p, fan);
            const EntryGroup group = entries.in_group[p];
            for (int k = 0; k < K * K; ++k) {
                const std::uint64_t stream = mix64(base ^ static_cast<std::uint64_t>(k));
                out[static_cast<std::size_t>(group.first + k)] =
                    entry_lines(face, frame, pc, strata, fan, stream, k, K, counts.l_d);
            }
        }
        return out;
    }

    std::vector<int> field_strata(const CellGeometry& geometry, const CellEntries& entries, int l_p) {
        std::vector<int> strata;
        strata.reserve(entries.pieces.size());
        std::vector<FanTriangle> fan;
        for (const EntryPiece& pc : entries.pieces) {
            const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
            strata.push_back(static_cast<int>(piece_strata(face, pc, l_p, fan).size()));
        }
        return strata;
    }

    std::vector<Real> built_shares(const BuiltFieldPart& built, ShareSetting setting,
                                   const std::vector<Real>& receiver) {
        std::vector<Real> share(built.beam.size());
        for (std::size_t i = 0; i < share.size(); ++i) {
            const std::size_t o = i / static_cast<std::size_t>(built.slots);
            share[i] = ray_share(setting, true, &built.beam[i], o < receiver.size() ? receiver[o] : 0.0);
        }
        return share;
    }

    FieldPart make_field_part(const BuiltFieldPart& built, const CellEntries& entries, const std::vector<Real>& share,
                              const std::vector<Real>& exit_fine) {
        const int n_in = entries.in_count(), n_out = entries.out_count();
        const int n_pieces = static_cast<int>(entries.pieces.size());
        std::vector<std::vector<int>> kept_rows(static_cast<std::size_t>(n_in)),
            mixed_rows(static_cast<std::size_t>(n_in));
        std::vector<std::vector<Colour>> kept_vals(static_cast<std::size_t>(n_in)),
            mixed_vals(static_cast<std::size_t>(n_in));
#pragma omp parallel
        {
            Column kept(n_out), mixed(n_out);
#pragma omp for schedule(static)
            for (int e = 0; e < n_in; ++e) {
                const std::size_t ce = static_cast<std::size_t>(e);
                const int face = entries.pieces[static_cast<std::size_t>(entries.in_ref[ce].piece)].face;
                for (int k = built.exit_start[ce]; k < built.exit_start[ce + 1]; ++k) {
                    const BuiltExit& x = built.exits[static_cast<std::size_t>(k)];
                    Real r = x.field_law ? share[static_cast<std::size_t>(x.out) * built.slots + face] : 1.0;
                    if (x.field_law && !exit_fine.empty()) {
                        const Real f = exit_fine[static_cast<std::size_t>(k)];
                        r = f + (1.0 - f) * r;
                    }
                    if (r > 0.0) {
                        kept.add(x.out, r * x.weight);
                    }
                    if (r < 1.0) {
                        mixed.add(x.out, (1.0 - r) * x.weight);
                    }
                }
                kept.take(kept_rows[ce], kept_vals[ce]);
                mixed.take(mixed_rows[ce], mixed_vals[ce]);
            }
        }
        std::vector<int> group_of_column(static_cast<std::size_t>(n_in));
        for (int e = 0; e < n_in; ++e) {
            group_of_column[static_cast<std::size_t>(e)] = entries.in_ref[static_cast<std::size_t>(e)].piece;
        }
        // Two blocks: the ray parts (KEPT, first) and the field parts (MIXED); their sum is
        // the table of the whole operator.
        const auto block_of = [&](const std::vector<std::vector<int>>& r, const std::vector<std::vector<Colour>>& v,
                                  Arrival arrival) {
            std::vector<int> rows, cols;
            std::vector<Colour> vals;
            for (int e = 0; e < n_in; ++e) {
                const std::size_t ce = static_cast<std::size_t>(e);
                for (std::size_t j = 0; j < r[ce].size(); ++j) {
                    rows.push_back(r[ce][j]);
                    cols.push_back(e);
                    vals.push_back(v[ce][j]);
                }
            }
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.arrival = arrival;
            block.payload = make_sparse_block(rows, cols, vals, group_of_column, n_pieces);
            return block;
        };
        FieldPart part;
        part.blocks.push_back(block_of(kept_rows, kept_vals, Arrival::KEPT));
        part.blocks.push_back(block_of(mixed_rows, mixed_vals, Arrival::MIXED));
        return part;
    }

    bool FieldKey::operator==(const FieldKey& other) const {
        if (words != other.words || values.size() != other.values.size()) {
            return false;
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            const Real allowed = std::max(tolerances[i], other.tolerances[i]);
            if (!(std::abs(values[i] - other.values[i]) <= allowed)) {
                return false;
            }
        }
        return true;
    }

    namespace {

        // The parts of a key: exact words and numbers with the allowance they are
        // compared within.
        class Parts {
        public:
            FieldKey key;
            // The scales: lengths of the cell, and of the face the numbers are in.
            Real cell_scale = 1.0, face_scale = 1.0;

            void exact(std::uint64_t w) { key.words.push_back(w); }
            void exact(int i) { key.words.push_back(static_cast<std::uint64_t>(i)); }
            void number(Real r, Real scale) {
                key.values.push_back(r);
                key.tolerances.push_back(numerics().field_key_same * scale);
            }
            void length(Vec3 v) {
                number(v.x, cell_scale);
                number(v.y, cell_scale);
                number(v.z, cell_scale);
            }
            void coordinates(Vec2 v) {
                number(v.x, face_scale);
                number(v.y, face_scale);
            }
            void coordinates(const ConvexSet& s) {
                exact(static_cast<int>(s.size()));
                for (const Polygon& poly : s) {
                    exact(static_cast<int>(poly.size()));
                    for (const Vec2& v : poly) {
                        coordinates(v);
                    }
                }
            }
        };

    }  // namespace

    FieldKey field_key(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts) {
        Parts w;
        w.exact(cell.declaration.content != 0 ? cell.declaration.content
                                              : static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&cell)));
        w.exact(counts.l_p);
        w.exact(counts.l_d);
        w.exact(counts.max_events);
        w.exact(counts.stream);
        w.exact(static_cast<int>(counts.share));
        w.exact(static_cast<int>(counts.hand_on));
        w.exact(cell.geometry.K);
        w.exact(static_cast<int>(cell.geometry.faces.size()));
        // The cell's scale: its longest face axis.
        Real cell_scale = 0.0;
        for (const FaceGeometry& f : cell.geometry.faces) {
            cell_scale = std::max({cell_scale, length(f.eu), length(f.ev)});
        }
        w.cell_scale = std::max(cell_scale, numerics().region_scale_floor);
        // The extent of each face's polygon in its coordinates (a face's polygon,
        // blocked sets and pieces are numbers in them).
        std::vector<Real> extent;
        for (const FaceGeometry& f : cell.geometry.faces) {
            Vec2 lo, hi;
            bounds(f.polygon, lo, hi);
            extent.push_back(std::max(
                {std::abs(lo.x), std::abs(lo.y), std::abs(hi.x), std::abs(hi.y), numerics().region_scale_floor}));
        }
        for (std::size_t fi = 0; fi < cell.geometry.faces.size(); ++fi) {
            const FaceGeometry& f = cell.geometry.faces[fi];
            w.face_scale = extent[fi];
            w.length(f.origin);
            w.length(f.eu);
            w.length(f.ev);
            w.exact(f.hand);
            ConvexSet one;
            one.push_back(f.polygon);
            w.coordinates(one);
            w.exact(f.grid.nu);
            w.exact(f.grid.nv);
            w.coordinates(f.blocked);
        }
        w.exact(static_cast<int>(entries.pieces.size()));
        for (const EntryPiece& pc : entries.pieces) {
            w.exact(pc.face);
            w.exact(pc.iu);
            w.exact(pc.iv);
            w.face_scale = extent[static_cast<std::size_t>(pc.face)];
            w.coordinates(pc.polygons);
            w.number(pc.area, w.cell_scale * w.cell_scale);
        }
        return std::move(w.key);
    }

    std::shared_ptr<const BuiltFieldPart> FieldCache::get(const UnifiedCell& cell, const CellEntries& entries,
                                                          const FieldBuildCounts& counts) {
        const std::lock_guard<std::mutex> lock(mutex_);
        FieldKey key = field_key(cell, entries, counts);
        auto& bucket = built_[key.words];
        for (const auto& [other, part] : bucket) {
            if (other == key) {
                ++hits;
                return part;
            }
        }
        ++misses;
        // The cache keeps the exits and the losses, which no neighbour changes, and not the blocks:
        // the framework makes them (make_field_part) once for each built part.
        BuiltFieldPart built = build_field_part(cell, entries, counts, false);
        auto made = std::make_shared<const BuiltFieldPart>(std::move(built));
        bucket.emplace_back(std::move(key), made);
        lines += made->total_rays;
        answers += made->total_answers;
        events += made->total_events;
        line_draws += made->total_line_draws;
        return made;
    }

}  // namespace bolt
