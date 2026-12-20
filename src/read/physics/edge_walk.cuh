// The nearest shadow edge and the lit share of a footprint on a parallel pencil's map (the search and the sum of backend/read/lights.cpp ramp_by_edge), as
// a walk of levels of least and largest first-meeting distance instead of a ring by ring read of the cells. A block of 2^l cells is taken with the next
// column and the next row, so the pairs (x, y)-(x + 1, y) and (x, y)-(x, y + 1) belong to the block of their first cell; a block all lit or all dark for
// the receiver's plane has no edge. The answer is the CPU's: the pair of least distance, the first in the order (ring, oy, ox, side) at an equal
// distance.
//
// The walk is a job (WalkJob) that goes on one step at a time: a step takes one block off the stack, tests it and pushes its children or adds to the
// answer, the same instructions for the search of the nearest edge and for the sum of the footprint's share (the job's mode). A caller that has one job
// runs steps until it is done; a kernel that has many keeps a job a lane and gives a lane that is done the next job. Compiles for the host and the
// device; no trace call inside.
#pragma once
#include "src/read/physics/pencil_map.cuh"
#include "src/read/physics/walk_counters.cuh"

namespace bcu {

    constexpr int WALK_LEVELS = 16;  // the levels a view holds (1 .. 15) in lmm_first
    constexpr int WALK_STACK = 48;   // blocks waiting in a walk (3 a level at most, and the roots)

    enum WalkMode : int { WALK_SEARCH = 0, WALK_SHARE = 1 };

    // A job: the view's data and the receiver's plane through the point (the plane's distance along the line, the point's depth where the plane is not
    // usable), the point's place in the map, and the state of the walk.
    struct WalkJob {
        const float* dist;
        const float2* levels;
        const int* level_first;
        int w, h, top;
        // the view's lattice as the plane reads it: coord_a(x) = -1 + a_step (x + off) + a_shift, coord_b(y) = b_lo + b_step (y + off) + b_shift
        float3 origin, ax, ay;
        float a_step, off, a_shift, b_lo, b_step, b_shift;
        int planar;
        float depth, across_normal, tol;
        float3 xw, normal;
        // the point
        float fi, fj, width, cell_size;
        int i, j, limit;
        // the walk
        int mode, done, sp;
        int rx0, rx1, ry0, ry1;  // the cells the mode walks over (the window, then the footprint)
        float limit_dist;        // the search: an edge is usable only under this distance
        float best_dist;         // the pair of least distance so far, with its key and the cell of it on the shadow's side
        int best_ring, best_oy, best_ox, best_side, best_sx, best_sy;
        float half, lit, area;   // the footprint's half width and the sums of the share
        int radius;              // the window's radius
        float result;            // the share, or -1 for no ramp
        int found, usable;       // an edge was found, and it was usable
        int blocks, cells, steps_window, steps_search, steps_share;  // read by this job (counted)
#ifdef BCU_WALK_COUNTERS
        // research: the receiver's cell and piece, and the map's cells and keys of the job's view
        int own_cell, own_piece;
        const int* hit_cell;
        const std::uint64_t* hit_key;
        const float* hit_f;
        __device__ bool hit_same_plane(int at) const {
            const float* h = hit_f + 7 * at;
            return fabsf(h[4] * normal.x + h[5] * normal.y + h[6] * normal.z) > 1.0f - 1.0e-6f;
        }
#endif
    };

    BCU_FN float hit_distance(const SceneView& s, const MapView& v, int x, int y) {
        return s.ldist[s.lhit_cell_first[v.gv] + y * v.width + x];
    }

    // The job's view and plane (the cheap part: no read of the levels).
    BCU_FN void walk_prepare(const SceneView& s, const MapView& pv, float depth, float3 xw, float3 normal, WalkJob* j) {
        j->dist = s.ldist + s.lhit_cell_first[pv.gv];
        j->levels = s.lmm;
        j->level_first = s.lmm_first + pv.gv * WALK_LEVELS;
        j->w = pv.width;
        j->h = pv.height;
        j->top = 1;
        while ((1 << j->top) < max(j->w, j->h)) {
            ++j->top;
        }
        j->origin = pv.origin;
        j->ax = pv.ax;
        j->ay = pv.ay;
        j->a_step = step_a(pv);
        j->off = pv.border ? 0.0f : 0.5f;
        j->a_shift = pv.shift_a;
        j->b_lo = pv.b_lo;
        j->b_step = step_b(pv);
        j->b_shift = pv.shift_b;
        j->across_normal = dot(pv.forward, normal);
        j->planar = fabsf(j->across_normal) > s.edge_normal_usable ? 1 : 0;
        j->depth = depth;
        j->tol = s.edge_depth_tolerance * fmaxf(1.0f, fabsf(depth));
        j->xw = xw;
        j->normal = normal;
        j->blocks = j->cells = j->steps_window = j->steps_search = j->steps_share = 0;
        j->done = 0;
        j->sp = 0;
    }

    BCU_FN float walk_plane(const WalkJob& j, int x, int y) {
        if (j.planar == 0) {
            return j.depth;
        }
        const float a = -1.0f + j.a_step * (static_cast<float>(x) + j.off) + j.a_shift;
        const float b = j.b_lo + j.b_step * (static_cast<float>(y) + j.off) + j.b_shift;
        const float3 start = j.origin + a * j.ax + b * j.ay;
        return dot(j.xw - start, j.normal) / j.across_normal;
    }

    // What the plane gains from one row down (the plane is linear in x and y): the row's step of the lattice times the normal's part along it, over the
    // view's cut of the normal. A window's column is its value at the first row (walk_plane, as it is) and this a row.
    BCU_FN float walk_row_slope(const WalkJob& j) {
        return j.planar == 0 ? 0.0f : -(j.b_step * dot(j.ay, j.normal)) / j.across_normal;
    }

    // The lattice's start point of a column (its part along the first axis); a row's part (b * ay) added gives walk_plane's start point.
    BCU_FN float3 walk_column_start(const WalkJob& j, int x) {
        const float a = -1.0f + j.a_step * (static_cast<float>(x) + j.off) + j.a_shift;
        return j.origin + a * j.ax;
    }

    BCU_FN float walk_hit(WalkJob& j, int x, int y) {
        ++j.cells;
        return j.dist[y * j.w + x];
    }

    BCU_FN bool walk_lit(WalkJob& j, int x, int y) { return walk_hit(j, x, y) >= walk_plane(j, x, y) - j.tol; }

    // The largest and least plane over the cells (xa..xb, ya..yb), at the corners (the plane is linear in x and y).
    BCU_FN void plane_range(const WalkJob& j, int xa, int xb, int ya, int yb, float* lo, float* hi) {
        if (j.planar == 0) {
            *lo = *hi = j.depth;
            return;
        }
        const float p0 = walk_plane(j, xa, ya), p1 = walk_plane(j, xb, ya), p2 = walk_plane(j, xa, yb), p3 = walk_plane(j, xb, yb);
        *lo = fminf(fminf(p0, p1), fminf(p2, p3));
        *hi = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
    }

    enum BlockState : int { BLOCK_MIXED = 0, BLOCK_LIT = 1, BLOCK_DARK = 2 };

    // The state of block (bx, by) of level l >= 1 for the receiver; *min_hit its least distance (the extended block's).
    BCU_FN int block_state(WalkJob& j, int l, int bx, int by, float* min_hit) {
        const int size = 1 << l;
        const int lw = (j.w + size - 1) >> l;
        const float2 r = j.levels[j.level_first[l] + by * lw + bx];
        ++j.blocks;
        const int xa = bx << l, ya = by << l;
        float lo, hi;
        plane_range(j, xa, min(j.w - 1, xa + size), ya, min(j.h - 1, ya + size), &lo, &hi);
        if (min_hit != nullptr) {
            *min_hit = r.x;
        }
        if (r.x >= hi - j.tol) {
            return BLOCK_LIT;
        }
        if (r.y < lo - j.tol) {
            return BLOCK_DARK;
        }
        return BLOCK_MIXED;
    }

    // The smallest level whose blocks cover the cells (xa..xb, ya..yb) in at most 2 x 2 blocks.
    BCU_FN int cover_level(const WalkJob& j, int xa, int xb, int ya, int yb) {
        int l = 1;
        while (l < j.top && (((xb >> l) - (xa >> l)) > 1 || ((yb >> l) - (ya >> l)) > 1)) {
            ++l;
        }
        return l;
    }

    BCU_FN float interval_gap(float f, float lo, float hi) { return fabsf(f - fminf(fmaxf(f, lo), hi)); }

    // The least distance a pair whose first cell is in (xa..xb, ya..yb) can have (the CPU's max(d1, d2) of both sides).
    BCU_FN float block_bound(float fi, float fj, int xa, int xb, int ya, int yb) {
        const float d1x = interval_gap(fi, static_cast<float>(xa) + 0.5f, static_cast<float>(xb) + 0.5f);
        const float d2y = fmaxf(0.0f, interval_gap(fj, static_cast<float>(ya), static_cast<float>(yb)) - 0.5f);
        const float d1y = interval_gap(fj, static_cast<float>(ya) + 0.5f, static_cast<float>(yb) + 0.5f);
        const float d2x = fmaxf(0.0f, interval_gap(fi, static_cast<float>(xa), static_cast<float>(xb)) - 0.5f);
        return fminf(fmaxf(d1x, d2y), fmaxf(d1y, d2x));
    }

    BCU_FN int block_ring(int i, int j, int xa, int xb, int ya, int yb) {
        const int dx = i < xa ? xa - i : (i > xb ? i - xb : 0), dy = j < ya ? ya - j : (j > yb ? j - yb : 0);
        return max(dx, dy);
    }

    // The CPU's key of a pair against the best so far: (distance, ring, oy, ox, side) in order.
    BCU_FN bool walk_before(const WalkJob& j, float dist, int ring, int oy, int ox, int side) {
        if (dist != j.best_dist) {
            return dist < j.best_dist;
        }
        if (ring != j.best_ring) {
            return ring < j.best_ring;
        }
        if (oy != j.best_oy) {
            return oy < j.best_oy;
        }
        if (ox != j.best_ox) {
            return ox < j.best_ox;
        }
        return side < j.best_side;
    }

    BCU_FN int walk_code(int l, int bx, int by) { return l | (bx << 4) | (by << 18); }

    // Whether a search block (the cells ca..cb, da..db it holds of the window) can still hold a better pair than the best so far: its least distance is under
    // the usable limit and not over the best, and at the best's distance only if its least ring is not larger.
    BCU_FN bool search_keeps(const WalkJob& j, int ca, int cb, int da, int db, float* bound) {
        *bound = block_bound(j.fi, j.fj, ca, cb, da, db);
        if (!(*bound < j.limit_dist) || *bound > j.best_dist) {
            return false;
        }
        return !(*bound == j.best_dist && block_ring(j.i, j.j, ca, cb, da, db) > j.best_ring);
    }

    // Pushes the blocks bxs..bxe x bys..bye of level l that hold cells of the job's region (and, in the search, can still hold a better pair), the nearest
    // on top.
    BCU_FN void walk_push(WalkJob& j, int* stack, int l, int bxs, int bxe, int bys, int bye) {
        int code[4];
        float bound[4];
        int n = 0;
        for (int by = bys; by <= bye; ++by) {
            for (int bx = bxs; bx <= bxe; ++bx) {
                const int ca = max(bx << l, j.rx0), cb = min(((bx + 1) << l) - 1, j.rx1), da = max(by << l, j.ry0), db = min(((by + 1) << l) - 1, j.ry1);
                if (ca > cb || da > db) {
                    continue;
                }
                float b = 0.0f;
                if (j.mode == WALK_SEARCH && !search_keeps(j, ca, cb, da, db, &b)) {
                    continue;
                }
                code[n] = walk_code(l, bx, by);
                bound[n] = b;
                ++n;
            }
        }
        for (int a = 1; a < n; ++a) {
            const int c = code[a];
            const float b = bound[a];
            int k = a - 1;
            for (; k >= 0 && bound[k] < b; --k) {
                code[k + 1] = code[k];
                bound[k + 1] = bound[k];
            }
            code[k + 1] = c;
            bound[k + 1] = b;
        }
        for (int a = 0; a < n; ++a) {
            stack[j.sp++] = code[a];
        }
    }

    // The sum of the footprint's overlap with the cells a..b of one axis (the overlap of a cell with the square of half-width `half` about f, in closed form).
    BCU_FN float overlap_sum(float centre, float half, int a, int b) {
        return fmaxf(0.0f, fminf(centre + half, static_cast<float>(b) + 0.5f) - fmaxf(centre - half, static_cast<float>(a) - 0.5f));
    }

    BCU_FN float cell_overlap(float half, float delta) { return fmaxf(0.0f, fminf(half, delta + 0.5f) - fmaxf(-half, delta - 0.5f)); }

    // The largest blocker the window can hold, as the half of a footprint it allows: an edge is usable only where its distance is under the half of the
    // footprint it gives (0.5 x blocker x width / cell), and the blocker is at most the largest plane less the least distance of the window and the cells next to
    // it.
    BCU_FN float window_half(WalkJob& j, int radius) {
        const int xa = max(0, j.i - radius), xb = min(j.w - 1, j.i + radius), ya = max(0, j.j - radius), yb = min(j.h - 1, j.j + radius);
        float lo, hi;
        plane_range(j, xa, min(j.w - 1, xb + 1), ya, min(j.h - 1, yb + 1), &lo, &hi);
        const int l = cover_level(j, xa, xb, ya, yb);
        float least = INF;
        for (int by = ya >> l; by <= (yb >> l); ++by) {
            for (int bx = xa >> l; bx <= (xb >> l); ++bx) {
                float m;
                ++j.steps_window;
                block_state(j, l, bx, by, &m);
                least = fminf(least, m);
            }
        }
        const float blocker = hi - least;
        return (0.5f * blocker * j.width) / j.cell_size;
    }

    // The job's end: its answer (-1: no ramp) and, counted, what it read.
    BCU_FN void walk_finish(WalkJob& j, float result) {
        j.result = result;
        j.done = 1;
#ifdef BCU_WALK_COUNTERS
        walk_add(WC_CALLS, 1);
        walk_add(WC_RINGS_WALK, j.radius + 1);
        walk_add(WC_RINGS_CPU, j.found != 0 ? min(j.limit + 1, static_cast<int>(floorf(j.best_dist + 1.5f)) + 1) : j.limit + 1);
        walk_add(WC_FOUND, j.found);
        walk_add(WC_USABLE, j.usable);
        walk_add(WC_BLOCKS, j.blocks);
        walk_add(WC_CELLS, j.cells);
        walk_max(WC_MAX_BLOCKS, j.blocks);
        walk_max(WC_MAX_CELLS, j.cells);
        const int steps = j.steps_window + j.steps_search + j.steps_share;
        walk_add(WC_STEPS_WINDOW, j.steps_window);
        walk_add(WC_STEPS_SEARCH, j.steps_search);
        walk_add(WC_STEPS_SHARE, j.steps_share);
        walk_max(WC_STEPS_MAX, steps);
        walk_fine(WF_STEPS, static_cast<float>(steps));
#endif
    }

    // The job's window (after walk_prepare and the point's place: i, j, limit): an edge is usable only under the half of the footprint the window's blockers
    // allow, and a ring of the CPU's search holds no pair nearer than its number less 1, so the window is cut to the rings under that half, twice more
    // with the cut window. False where no edge can be usable (the answer is no ramp); else j.radius and *half_most (INF where the bound is not a number).
    BCU_FN bool walk_window(WalkJob& j, float* half_most_out) {
        j.radius = j.limit;
        float half_most = INF;
        for (int pass = 0; pass < 3; ++pass) {
            half_most = window_half(j, j.radius);
            if (half_most <= 0.0f) {
                return false;
            }
            if (!(half_most == half_most)) {
                half_most = INF;
                break;
            }
            const float cut = ceilf(half_most) + 1.0f;
            if (cut < static_cast<float>(j.radius)) {
                j.radius = static_cast<int>(cut);
            } else {
                break;
            }
        }
        *half_most_out = half_most;
        return true;
    }

    // The point of the job: its place in the map and the search's limit (the CPU's: the footprint's reach in cells, and two more).
    BCU_FN void walk_point(WalkJob& j, float fi, float fj, float width, float cell_size) {
        j.fi = fi;
        j.fj = fj;
        j.width = width;
        j.cell_size = cell_size;
        j.i = static_cast<int>(floorf(fi + 0.5f));
        j.j = static_cast<int>(floorf(fj + 0.5f));
        const float reach = 0.5f * j.depth * width;
        j.limit = static_cast<int>(fminf(static_cast<float>(max(j.w, j.h)), ceilf(reach / cell_size) + 2.0f));
        j.found = j.usable = 0;
    }

    // Starts the job for the point at (fi, fj) of the view (after walk_prepare): the window is cut (walk_window), then the search starts from the window's
    // blocks. Done at once where no edge can be usable.
    BCU_FN void walk_begin(WalkJob& j, int* stack, float fi, float fj, float width, float cell_size) {
        walk_point(j, fi, fj, width, cell_size);
        float half_most;
        if (!walk_window(j, &half_most)) {
            walk_add(WC_NONE, 1);
            walk_finish(j, -1.0f);
            return;
        }
        j.mode = WALK_SEARCH;
        j.limit_dist = half_most;
        j.best_dist = INF;
        j.best_ring = j.best_oy = j.best_ox = j.best_side = j.best_sx = j.best_sy = 0;
        j.rx0 = max(0, j.i - j.radius);
        j.rx1 = min(j.w - 1, j.i + j.radius);
        j.ry0 = max(0, j.j - j.radius);
        j.ry1 = min(j.h - 1, j.j + j.radius);
        j.sp = 0;
        const int l = cover_level(j, j.rx0, j.rx1, j.ry0, j.ry1);
        walk_push(j, stack, l, j.rx0 >> l, j.rx1 >> l, j.ry0 >> l, j.ry1 >> l);
    }

    // The search has no block left: the nearest edge's footprint (usable only where its distance is under half and the footprint is inside the map) is
    // summed next, or the job is done.
    BCU_FN void walk_next_phase(WalkJob& j, int* stack) {
        if (j.mode == WALK_SHARE) {
            walk_finish(j, j.area > 0.0f ? j.lit / j.area : -1.0f);
            return;
        }
        if (!isfinite(j.best_dist)) {
            walk_finish(j, -1.0f);
            return;
        }
        j.found = 1;
        const float blocker = walk_plane(j, j.best_sx, j.best_sy) - walk_hit(j, j.best_sx, j.best_sy);
        j.half = (0.5f * blocker * j.width) / j.cell_size;
        const float half = j.half;
        if (!(j.best_dist < half && j.fi - half >= -0.5f && j.fj - half >= -0.5f && j.fi + half <= static_cast<float>(j.w) - 0.5f &&
              j.fj + half <= static_cast<float>(j.h) - 0.5f)) {
            walk_finish(j, -1.0f);
            return;
        }
        j.usable = 1;
        const int x0 = max(0, static_cast<int>(floorf(j.fi - half + 0.5f)));
        const int x1 = min(j.w, static_cast<int>(ceilf(j.fi + half + 0.5f)));
        const int y0 = max(0, static_cast<int>(floorf(j.fj - half + 0.5f)));
        const int y1 = min(j.h, static_cast<int>(ceilf(j.fj + half + 0.5f)));
        j.mode = WALK_SHARE;
        j.lit = j.area = 0.0f;
        j.rx0 = x0;
        j.rx1 = x1 - 1;
        j.ry0 = y0;
        j.ry1 = y1 - 1;
        if (x0 >= x1 || y0 >= y1) {
            walk_finish(j, -1.0f);
            return;
        }
        j.sp = 0;
        const int l = cover_level(j, j.rx0, j.rx1, j.ry0, j.ry1);
        walk_push(j, stack, l, j.rx0 >> l, j.rx1 >> l, j.ry0 >> l, j.ry1 >> l);
    }

    // The pairs of the cells (ca..cb, da..db) of a block of 2 x 2 cells for the search: those whose two cells differ in being lit, against the best so far.
    BCU_FN void walk_leaf_search(WalkJob& j, int bx, int by, int ca, int cb, int da, int db) {
        signed char known[3][3];
        bool lit[3][3];
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                known[a][b] = 0;
                lit[a][b] = false;
            }
        }
        const int x0 = bx << 1, y0 = by << 1;
        const auto lit_at = [&](int x, int y) {
            if (!known[y - y0][x - x0]) {
                known[y - y0][x - x0] = 1;
                lit[y - y0][x - x0] = walk_lit(j, x, y);
            }
            return lit[y - y0][x - x0];
        };
        for (int y = da; y <= db; ++y) {
            for (int x = ca; x <= cb; ++x) {
                for (int side = 0; side < 2; ++side) {
                    const int nx = x + (side == 0 ? 1 : 0), ny = y + (side == 1 ? 1 : 0);
                    if (nx >= j.w || ny >= j.h) {
                        continue;
                    }
                    const bool here = lit_at(x, y);
                    if (lit_at(nx, ny) == here) {
                        continue;
                    }
                    const float bxx = side == 0 ? static_cast<float>(x) + 0.5f : static_cast<float>(x);
                    const float byy = side == 0 ? static_cast<float>(y) : static_cast<float>(y) + 0.5f;
                    float d1, d2;
                    if (side == 0) {
                        d1 = fabsf(j.fi - bxx);
                        d2 = fmaxf(0.0f, fabsf(j.fj - byy) - 0.5f);
                    } else {
                        d1 = fabsf(j.fj - byy);
                        d2 = fmaxf(0.0f, fabsf(j.fi - bxx) - 0.5f);
                    }
                    const float dist = fmaxf(d1, d2);
                    const int oy = y - j.j, ox = x - j.i, ring = max(abs(ox), abs(oy));
                    if (dist < j.limit_dist && walk_before(j, dist, ring, oy, ox, side)) {
                        j.best_dist = dist;
                        j.best_ring = ring;
                        j.best_oy = oy;
                        j.best_ox = ox;
                        j.best_side = side;
                        j.best_sx = here ? nx : x;
                        j.best_sy = here ? ny : y;
                    }
                }
            }
        }
    }

    // The cells (ca..cb, da..db) of a block of 2 x 2 cells for the share: each with its overlap with the footprint, lit or not.
    BCU_FN void walk_leaf_share(WalkJob& j, int ca, int cb, int da, int db) {
        for (int y = da; y <= db; ++y) {
            const float dy = cell_overlap(j.half, static_cast<float>(y) - j.fj);
            for (int x = ca; x <= cb; ++x) {
                const float part = cell_overlap(j.half, static_cast<float>(x) - j.fi) * dy;
                j.area += part;
                if (walk_lit(j, x, y)) {
                    j.lit += part;
                }
            }
        }
    }

    // One step: a block off the stack (or the end of the phase), the same for the search and the share. The block's cells of the region are tested against
    // the receiver's plane: all lit or all dark has no edge (the share adds its overlap in closed form); else its four children are pushed, or at the lowest
    // level its cells are read.
    BCU_FN void walk_step(WalkJob& j, int* stack) {
        if (j.sp == 0) {
            walk_add(WC_KIND_PHASE, 1);
            walk_next_phase(j, stack);
            return;
        }
        const int code = stack[--j.sp];
        const int l = code & 15, bx = (code >> 4) & 16383, by = (code >> 18) & 16383;
        const int ca = max(bx << l, j.rx0), cb = min(((bx + 1) << l) - 1, j.rx1), da = max(by << l, j.ry0), db = min(((by + 1) << l) - 1, j.ry1);
        const bool search = j.mode == WALK_SEARCH;
        j.steps_search += search ? 1 : 0;
        j.steps_share += search ? 0 : 1;
        float bound;
        if (search && !search_keeps(j, ca, cb, da, db, &bound)) {
            walk_add(WC_KIND_SKIP, 1);
            return;
        }
        const int state = block_state(j, l, bx, by, nullptr);
        if (state != BLOCK_MIXED) {
            walk_add(WC_KIND_UNIFORM, 1);
            if (!search) {
                const float part = overlap_sum(j.fi, j.half, ca, cb) * overlap_sum(j.fj, j.half, da, db);
                j.area += part;
                j.lit += state == BLOCK_LIT ? part : 0.0f;
            }
            return;
        }
        if (l > 1) {
            walk_add(WC_KIND_PUSH, 1);
            walk_push(j, stack, l - 1, 2 * bx, 2 * bx + 1, 2 * by, 2 * by + 1);
        } else if (search) {
            walk_add(WC_KIND_LEAF_SEARCH, 1);
            walk_leaf_search(j, bx, by, ca, cb, da, db);
        } else {
            walk_add(WC_KIND_LEAF_SHARE, 1);
            walk_leaf_share(j, ca, cb, da, db);
        }
    }

}  // namespace bcu
