// The flat arrays the device walk reads and writes (private to frontend/triangles/optix): plain
// structures of the region's content, of the cell's entry locator and of the walks' lines, read
// by the host side (walk_host.cpp) and the device side (walk_programs.cu) alike.
#pragma once
#include <cstdint>
#include "bolt/core/real.hpp"

namespace bolt::device_walk {

    struct V2 {
        Real x, y;
    };
    struct V3 {
        Real x, y, z;
    };

    // A face of the region: its plane (ray_exit, coords, point), its frame and position grid (the
    // locator), and where its grid cells' lists of entry pieces start.
    struct Face {
        V3 origin, eu, ev, normal;
        V3 t1, t2, m;
        V2 lo, hi;
        int nu, nv;
        int cell_first;
    };

    // The grid of a face's in-face pieces (in_face_grid.hpp): `nu` x `nv` cells of `scale` cells a unit from `lo`;
    // cell (iu, iv) lists from in_grid_start[first + iu + nu iv] the positions in in_face of the pieces a point of the
    // cell can lie in, in the list's order. A point outside `near_lo`..`near_hi`, or not a number, reads the whole
    // list.
    struct InGrid {
        V2 lo, scale, near_lo, near_hi;
        int nu, nv, first;
    };

    // Piece flags: the piece is met from both sides, its side in a face is the neighbour's, its triangle is
    // two-sided; its surface is partly covered (13.5), and alpha-tested (MASK: fine content).
    constexpr int TWO_SIDED = 1, BACK_ACROSS = 2, TRIANGLE_TWO_SIDED = 4, PARTIAL = 8, FINE = 16;
    // The surfaces (surface_event.hpp, SurfaceKind): a Lambert one, a mirror, a smooth dielectric, the
    // metallic-roughness law, a frosted dielectric.
    constexpr int LAMBERT = 0, MIRROR = 1, GLASS = 2, ROUGH = 3, FROSTED = 4;
    // glTF's alpha modes (material/opacity.hpp) and a texture's wraps (scene/texture.hpp).
    constexpr int ALPHA_OPAQUE = 0, ALPHA_MASK = 1, ALPHA_BLEND = 2;
    constexpr int WRAP_REPEAT = 0, WRAP_CLAMP = 1, WRAP_MIRROR = 2;
    // The most lines an event draws: the base's ray lines, a coat's lobe, a partly covered surface's straight line
    // and the field-law line (a metallic-roughness or a smooth dielectric's surface with a coat or a coverage: 4).
    constexpr int MAX_CHILDREN = 4;
    // The room of a thread's own stack of pending lines: a line that finds it full goes to the next launch's queue.
    constexpr int LOCAL_PENDING = 8;

    // A piece of the region in the cell's frame (frontend/triangles/ownership.hpp, Piece).
    struct Piece {
        V3 p0, p1, p2;
        V3 t1, t2, m;
        V2 s0, s1, s2;
        int plane, face, material, flags;
        // The piece's triangle of the scene (Parent), or -1 for one whose point reads nothing of it.
        int parent;
    };

    // A triangle of the scene (the scene's frame) as a point of its pieces reads it: its corners, its vertex
    // normals (smooth: the shading normal interpolates them), texture coordinates and tangents with their signs.
    struct Parent {
        V3 p0, p1, p2;
        V3 n0, n1, n2;
        V3 tangent0, tangent1, tangent2;
        V2 uv0, uv1, uv2;
        Real sign0, sign1, sign2;
        int smooth;
    };

    // A texture of the scene: its picture's size and channels, from `first` in the run's bytes, its wraps and
    // its filter.
    struct Texture {
        long long first;
        int width, height, channels, wrap_u, wrap_v, nearest;
    };

    // A material as the walk reads it: its kind, its base colour and its texture, a dielectric's index and
    // attenuation, the metallic-roughness numbers, the opacity (mode, cutoff, factor, texture), the clear coat
    // (factor, roughness and their textures), the normal map (texture, scale), and the layout of an event's lines
    // (line_layout: the base's ray lines, the coat's and the straight line's index or -1, n).
    struct Material {
        V3 rho, attenuation;
        Real ior, metallic, roughness;
        int kind, base_texture;
        int alpha_mode, alpha_texture;
        Real alpha_cutoff, alpha_factor;
        Real coat_factor, coat_roughness;
        int coat_factor_texture, coat_roughness_texture;
        int normal_texture;
        Real normal_scale;
        int base, coat_index, straight_index, lines;
    };

    // An entry piece of the cell (locator): its polygons and its groups of entries.
    struct EntryPiece {
        int polygon_first, polygon_count;
        int in_first, out_first;
    };

    // A starting line (field_start_lines).
    struct StartLine {
        V3 origin, direction;
        V2 st;
        Real weight;
        int face;
        std::uint64_t key;
    };

    // An exit as the device writes it: its starting line (run-wide); the entry's own order is `seq` (by starting
    // line, then key: order_exits).
    struct Exit {
        V3 direction, weight;
        V2 st;
        Real start, reach;
        std::uint64_t key;
        int entry, seq, out, face, field_law, line;
    };

    // The ledgers of an in-entry.
    struct Ledger {
        V3 absorbed, cut, lost, unresolved;
        long long answers, events, draws;
        int exits;
    };

    // One cell as the kernel reads it: device pointers into the run's arrays (indices inside are the cell's own).
    struct Cell {
        const Face* faces;
        int face_count, K;
        const Piece* pieces;
        const int* in_face_start;  // face_count + 1
        const int* in_face;
        // By face, the grid of its in-face pieces; by grid cell, where its positions start (cells + 1); the positions.
        const InGrid* in_grids;
        const int* in_grid_start;
        const int* in_grid;
        const Material* materials;
        const Parent* parents;
        // The cell's frame's origin in the scene's.
        V3 origin;
        // The medium filling the region (region_medium.hpp, MediumLaw), if `medium`: its extinction, mean cosine,
        // albedo and whether its lobe is sharp.
        int medium, sharp;
        Real sigma, g;
        V3 albedo;
        // The locator: by face grid cell, its entry pieces.
        const int* cell_start;
        const int* cell_pieces;
        const EntryPiece* entry_pieces;
        const int* polygon_start;  // polygon_count + 1
        const V2* vertices;
    };

    // A line of a walk waiting on a thread's stack (build_field.cpp, Pending).
    struct Pending {
        V3 origin, direction, weight;
        V2 st;
        std::uint64_t key;
        // ENTER: the face; LEAVE: the piece left and its side (or a scattering in the medium), and the chain of a
        // transmitting body's events it has had.
        int face, piece, events, chain;
        // Ints, not bools: OptiX's compiler restored a bool of a line live across a trace wrongly (walk_device.cuh).
        int enter, back, mixed, one_line, scatter;
    };

    // A line waiting in a launch's queue for a thread: its pending state, its in-entry and starting line (run-wide);
    // `fresh` >= 0: instead the starting lines start .. start + fresh - 1, none begun (the pending state unwritten).
    struct alignas(16) Item {
        Pending line;
        int entry, start, fresh, unused;
    };

    // The turns of its loop after which a walk still going is handed on to the next launch (once at most), where the
    // long walks are packed in full warps spread over all the SMs: of the scheduling only, not of the results.
    constexpr int HAND_ON_TURNS = 8;
    // A thread's walk handed to the next launch as it stands (walk_lines): its ledger's weights so far, which the
    // thread that takes it goes on adding to in the same order, its in-entry, its starting line, the in-entry's
    // starting lines not begun (next_line .. line_end - 1) and its stack, `top` lines from `first` of the launch's
    // handed lines. The room of the handed lines: HANDED_LINES a handed walk.
    struct Handed {
        V3 absorbed, cut, lost, unresolved;
        int entry, line, next_line, line_end, top, first;
    };
    constexpr int HANDED_LINES = 4;
    // What the threads of a launch share: the lines put in the next launch's queue (past queue_capacity: not put), the
    // walks handed on and their lines (past their rooms: not handed), and whether the launch is full (FULL_*: a line
    // found no room in the queue or the exits, and is lost: the host then throws), on its own line of the cache.
    //
    // The full rooms' recovery is disabled (the `#if 0` blocks that name it, here, in walk_device.cuh and in
    // walk_host.cpp). With it a full launch loses nothing: its threads park the lines they hold, a thread not begun
    // keeps its work, the launches after it stop, and the host grows the full room and launches what was kept. The 82
    // scenes measured at l_p = l_d = 1 never filled a room (the nearest: 639147 exits of 640768, and a queue at 6.1%),
    // and the recovery holds room for the parked lines in every run. Bring it back (every block together) if a run
    // ends with the error of a full room: other scenes, a larger l_p or l_d, or smaller first rooms.
    constexpr int FULL_EXITS = 1, FULL_QUEUE = 2;
    struct WalkState {
        unsigned long long queued;
        unsigned int handed, handed_lines;
#if 0
        // The full rooms' recovery (walk_arrays.hpp).
        unsigned int parked, skipped, stopped;
#endif
        alignas(128) int full;
    };

    // One run: every in-entry of every cell (numbered run-wide), its lines, and what the walks write.
    struct Run {
        const Cell* cells;
        const int* cell_of_entry;
        int entries, max_events;
        Real cut_weight, entry_settle;
        // The numerics of the surfaces: the glass chain's budget, the shading normal's bend and raise, GGX's least
        // alpha.
        int chain_budget;
        Real bend_cosine, raise_fraction, raise_height, alpha_min;
        // The scene's textures and their bytes, the sRGB code's linear values (256), and the GGX lobe's tables of
        // 13.1 (gltf.hpp, RoughTableData: 48 x 48 A1, A5 and cumulative, 48 means and totals).
        const Texture* textures;
        const unsigned char* texels;
        const Real* srgb;
        const Real *a1, *a5, *mean1, *mean5, *cumulative, *total;
        // The walk: a launch's thread walks one work, an in-entry (the first launch, queue_in null) or a line or
        // starting lines of queue_in (walk_lines); the lines its stack has no room for go to queue_out for the
        // next launch. A launch is full when a line finds no room in queue_out or the exits. A launch's
        // works are the walks the launch before handed on (to handed_out and handed_lines_out) and the lines it
        // queued, in that order, counted from its state `before`; or, `before` null, `works` of which `handed` handed
        // on.
        WalkState* state;
        const WalkState* before;
        int works, handed;
        const Handed* handed_in;
        Handed* handed_out;
        const Pending* handed_lines_in;
        Pending* handed_lines_out;
        unsigned int handed_capacity, handed_lines_capacity;
        const Item* queue_in;
        Item* queue_out;
        unsigned long long queue_capacity;
#if 0
       // The full rooms' recovery (walk_arrays.hpp).
       // A full launch's threads park what they hold (at most PARK_ROOM lines); one not begun puts its work's index in
       // `skipped`.
        Item* parked;
        unsigned int park_capacity;
        int* skipped;
#endif
        const StartLine* lines;
        const int* line_start;  // entries + 1, run-wide line numbers
        Exit* exits;
        unsigned long long* exit_count;
        unsigned long long exit_capacity;
        int* exits_after;
        V3* landed_after;
        // By line, the alpha-tested surfaces looked past and met so far in its in-entry (Answer::Fine). The walk adds
        // each line's own exits, passes and blocks; order_exits makes them running sums and the landed weight.
        int* passes_after;
        int* blocks_after;
        Ledger* ledgers;
    };

#if 0
    // The full rooms' recovery (walk_arrays.hpp).
    // The most lines a thread parks when its launch is full: its stack, an event's lines, the line it met, its
    // in-entry's starting lines not begun.
    constexpr int PARK_ROOM = LOCAL_PENDING + MAX_CHILDREN + 2;
#endif

    // What a launch of the walks' OptiX programs reads (walk_programs.cu): the cells' acceleration structures
    // (OptiX's traversable handles, 0 for a cell without pieces) and the run.
    struct WalkParams {
        const unsigned long long* handles;
        Run run;
    };

}  // namespace bolt::device_walk
