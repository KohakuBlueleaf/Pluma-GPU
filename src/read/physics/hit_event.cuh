// The event a line has where the closest piece along it is met (backend/read/reader.cpp trace_meeting, frontend/triangles/region_content.cpp march): the
// cell and place of the piece from its row, the local point, which side was met, what a transmitting body's volume takes. Made after the trace, from the piece's
// row and the distance only, so the same code makes a camera line's first event from the first-hit buffer. No trace call is made here.
#pragma once
#include "src/read/physics/cell.cuh"
#include "src/read/physics/lines.cuh"
#include "src/read/physics/sharp.cuh"

namespace bcu {

    BCU_FN void write_event(const Events& e, int line, int kind, int cell, int piece, bool back, float3 local, float distance, float3 world, std::uint64_t key, int steps,
                            int chain = 0, float length = 0.0f) {
        e.key[line] = key;
        e.kind[line] = kind;
        e.cell[line] = cell;
        e.piece[line] = piece;
        e.back[line] = back ? 1 : 0;
        e.steps[line] = steps;
        e.chain[line] = chain;
        e.length[line] = length;
        e.point[line] = make_float4(local.x, local.y, local.z, distance);
        e.world[line] = make_float4(world.x, world.y, world.z, 0.0f);
    }

    // The line's answer is the end of its path (too many answers, a surface that absorbs it): kind ENDED at the cell `cell`.
    BCU_FN void end_answer(const Lines& lines, const Events& e, int line, int cell, float3 origin) {
        write_event(e, line, KIND_ENDED, cell, -1, false, origin, 0.0f, origin, mix64(lines.key[line] ^ KEY_STEP), lines.steps[line] + 1);
    }

    // The answer of the line `line` (from `origin` along `dir`): the key it has at it, mixed once an answer, and the answers its path has had. Where the line met the
    // piece `row` (-1: none) at distance t (the trace's) its event; no piece, the empty space.
    BCU_FN void event_at_hit(const SceneView& s, const Lines& lines, const Events& e, int line, float3 origin, float3 dir, int row, float t, int max_steps) {
        const std::uint64_t key = mix64(lines.key[line] ^ KEY_STEP);
        const int steps = lines.steps[line] + 1;
        if (steps > max_steps) {
            end_answer(lines, e, line, lines.start_cell[line], origin);
            return;
        }
        if (row < 0) {
            write_event(e, line, KIND_EMPTY_SPACE, s.empty_cell, -1, false, origin, 0.0f, origin, key, steps);
            return;
        }
        const int cell = cell_of_row(s, row);
        const int piece = row - s.piece_first[cell];
        const Placement pl = load_placement(s, cell);
        const float* fm = s.piece_frame + 9 * row;
        const float3 normal = make3(fm[6], fm[7], fm[8]);
        const float facing = dot(to_local_direction(pl, dir), normal);
        const bool back = facing > 0.0f;
        // A piece lying in a face is in the structure s.gas_offset inside its cell (device/face_offset.cuh): the true face is met that much further along the line
        // where it comes from inside (the back is met), that much sooner where it comes from outside.
        if (s.piece_face[row] >= 0 && facing != 0.0f) {
            t = fmaxf(t + s.gas_offset / facing, 0.0f);
        }
        const float3 world = origin + t * dir;
        const float3 local = to_local(pl, world);
        if (back && s.piece_i[5 * row + col::PIECE_TWO_SIDED] == 0) {
            end_answer(lines, e, line, cell, origin);
            return;
        }
        // The chain of a line inside a transmitting body: the consecutive events of such surfaces since the line left the last event of another kind; a line that has
        // had the budget of them is ended (a pass out of a cell starts the count again: a line that meets a piece of another cell than it left has crossed a face).
        // The length a glass body's volume takes is the line's part inside the cell the surface is of (from where it entered it).
        int chain = 0;
        float inside = 0.0f;
        const int kind = sharp_kind(s, s.piece_mat[row]);
        if (kind == SK_GLASS || kind == SK_FROSTED) {
            const int before = cell == lines.start_cell[line] ? lines.chain[line] : 0;
            float entered = 0.0f;
            int face = -1;
            // (a cell with no entry face found for the line, the line's own start cell: the line starts in it, so the segment is the whole of t)
            inside = region_enter(s, cell, origin, dir, &entered, &face) ? t - entered : (cell == lines.start_cell[line] ? t : 0.0f);
            if (static_cast<float>(before) >= s.glass_chain_budget) {
                write_event(e, line, KIND_ENDED, cell, piece, false, origin, t, origin, key, steps, before, inside);
                return;
            }
            chain = before + 1;
        }
        write_event(e, line, KIND_EVENT, cell, piece, back, local, t, world, key, steps, chain, inside);
    }

}  // namespace bcu
