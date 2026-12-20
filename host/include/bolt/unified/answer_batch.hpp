// A cell's answers in plain data (RayPart::tables): the tables an answer reads, uploaded once, and a batch
// of lines in and of answers out as structures of arrays. With BOLT_ANSWER_LAW=1 the batch also
// handles non-uniform opaque surfaces on the 4 x 4 law lattice. Uncovered lines come back with
// status HOST for the cell's own callback.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/unified/answer_surface.hpp"
#include "bolt/unified/ray_part.hpp"
#include "bolt/unified/triangle_export.hpp"
#include "bolt/unified/answer_law_tables.hpp"

namespace bolt {

    // The cell's tables (cell frame), flat. Indices into the CSR arrays are int32.
    struct AnswerTables {
        // Which cell: the identity the cell's answer tap names (answer_tap.hpp).
        const void* id = nullptr;
        // False: the cell has content the batch does not cover (a medium, a glass body, a deposit by
        // weights): every line is HOST.
        bool covered = false;
        // Only with BOLT_ANSWER_PIECES=1. The formula and triangle tables share one host copy.
        std::shared_ptr<const AnswerSurfaceTables> surface;
        int K = 1;
        Real entry_settle = 0.0;
        law::Tables laws;

        struct Face {
            Vec3 origin, eu, ev, normal;
            // The entry locator's face: its bounds, its frame and its grid of entry pieces.
            Vec2 lo, hi;
            Frame frame;
            int nu = 1, nv = 1;
            int cells_first = 0;  // into cell_first: nu * nv + 1 offsets
        };
        std::vector<Face> faces;
        std::vector<int> cell_first, cell_pieces;  // entry pieces by grid cell (CSR)

        enum PieceFlag : std::uint32_t {
            TWO_SIDED = 1,
            BACK_ACROSS = 2,
            // A partly covered surface, a transmitting one, an emitter, or a texture without surface tables.
            HOST_MEETING = 4,
        };
        struct Piece {
            std::array<Vec3, 3> p;
            Frame frame;
            std::array<Vec2, 3> st;
            int plane = -1, face = -1;
            std::uint32_t flags = 0;
            int lines = 0;                                 // event_lines of its material
            Colour rho{};                                  // the base colour (untextured)
            int fragments_first = 0, fragments_count = 0;  // into piece_fragments
            int crossing_first = 0, crossing_count = 0;    // into crossing (plane indices)
            int signs_first = 0, signs_count = 0;          // into sign_entries
            int entries_first = 0, entries_count = 0;      // into entry_lists
        };
        std::vector<Piece> pieces;

        using Node = ExportNode;
        std::vector<Node> nodes;
        std::vector<int> members;
        std::vector<int> in_face_first, in_face;  // pieces lying in each face (CSR, faces + 1 offsets)

        // Entry pieces (EntryLocator): their convex polygons (CSR of polygons, CSR of vertices), groups, refs.
        std::vector<int> entry_poly_first, poly_vertex_first;
        std::vector<Vec2> vertices;
        std::vector<int> in_group_first, out_group_first, in_ref_piece, out_ref_piece;

        // The patches (PatchSet): fragments, the planes that cut the pieces, the lookups by signs and by entry.
        bool formula = false;
        struct Fragment {
            int st_first = 0, st_count = 0;  // into vertices: its polygon in face coordinates
            Vec3 centroid{};
            std::array<int, 2> patch{-1, -1};
            int signs_first = 0;  // into signs: its own signs over its piece's crossing planes
        };
        std::vector<Fragment> fragments;
        std::vector<int> piece_fragments, crossing;
        struct Plane {
            Vec3 n;
            Real d = 0.0;
        };
        std::vector<Plane> planes;
        std::vector<signed char> signs;
        struct SignEntry {
            int signs_first = 0;  // into signs (crossing_count of the piece)
            int fragment = -1;
        };
        std::vector<SignEntry> sign_entries;
        struct EntryList {
            int entry = -1;
            int first = 0, count = 0;  // into entry_fragments
        };
        std::vector<EntryList> entry_lists;
        std::vector<int> entry_fragments;
        struct Patch {
            bool uniform = false, box = false;
            Vec3 centroid{}, t1{}, t2{};
            int leaving_first = 0, arriving_first = 0;
            Vec3 m{};
            int chart = -1;
        };
        std::vector<Patch> patches;
        int product_field = -1, product_slopes = -1, order = 0;
        // The deposit of light is HIT (a line's beam is not read).
        bool deposit_hit = false;
        bool has_surface_inputs() const;
    };

    enum class AnswerStatus : std::uint8_t { DONE = 0, HOST = 1 };
    // Why a line is HOST (in AnswerBatchOut::kind then): the cell is not covered or the line is a collision; a
    // piece the batch does not make the event of (or the tree's stack) was met or left; a scatter of a medium; a
    // line started on a face; the law is unsupported or the event is on a medium box; a beam's
    // footprint is to be shared.
    enum class AnswerHost : std::uint8_t { CELL = 0, PIECE = 1, MEDIUM = 2, ON_FACE = 3, LAW = 4, BEAM = 5 };

    // A batch of lines (structure of arrays; n lines).
    struct AnswerBatchIn {
        int n = 0;
        std::vector<std::uint8_t> start, carries;  // Line::Start, Line::Carries
        std::vector<int> face;
        std::vector<std::uint64_t> line_key;
        std::vector<Real> st_x, st_y;
        std::vector<Real> origin_x, origin_y, origin_z;
        std::vector<Real> dir_x, dir_y, dir_z;
        std::vector<Real> weight_x, weight_y, weight_z;
        std::vector<std::uint64_t> word0, word1, word2, word3;  // the handle of a LEAVE line
        std::vector<std::uint8_t> collision, beam;              // the handle is a collision; the line has a beam
        void resize(int count);
        void set(int i, const Line& line);
    };

    // Uniform cells use four slots. Law cells size their rows for the widest supported response.
    constexpr int ANSWER_ITEMS = law::uniform_slots;
    enum class AnswerItem : std::uint8_t { ADD = 0, INCIDENT = 1 };

    struct AnswerFlight {
        int chart = -1;
        bool diffuse = false, directional = false;
    };

    struct AnswerBatchOut {
        std::vector<AnswerFlight> flight;
        int n = 0;
        AnswerSurfaceBatch surface;              // law inputs for non-uniform patches, including HOST LAW
        std::vector<std::uint8_t> status, kind;  // AnswerStatus, Answer::Kind (DONE) or AnswerHost (HOST)
        std::vector<Real> distance;
        std::vector<int> face;
        std::vector<Real> st_x, st_y, point_x, point_y, point_z, dir_x, dir_y, dir_z, weight_x, weight_y, weight_z;
        std::vector<std::uint64_t> word0, word1, word2, word3;
        std::vector<int> handle_lines, lines;
        std::vector<std::uint32_t> narrow;
        std::vector<Real> shift_x, shift_y;
        std::vector<int> lattice;
        std::vector<Real> normal_x, normal_y, normal_z;
        std::vector<int> side, key;
        std::vector<std::uint8_t> items;
        int row_items = ANSWER_ITEMS;
        // By line and item (i * row_items + k).
        std::vector<std::uint8_t> item_call, item_set_kind;
        std::vector<int> item_set_index, item_index;
        std::vector<Real> item_x, item_y, item_z;
        void resize_rows(int width);
        void resize(int count);
        // The answer of line i and its receiver calls replayed on `row` (status DONE).
        Answer answer(int i, const Line& line, Receiver& row) const;
    };

    // The host reference: every line of the batch, in order, with the device's arithmetic.
    void answer_batch_host(const AnswerTables& tables, const AnswerBatchIn& in, AnswerBatchOut* out);

    // The device: the tables uploaded once (DeviceAnswerTables), a batch at a time. False where the build has no
    // CUDA (BOLT_WITH_CUDA_ANSWER off), no device is found or a CUDA call failed (`error` says which).
    struct DeviceAnswerTables;
    std::shared_ptr<DeviceAnswerTables> answer_tables_upload(const AnswerTables& tables, std::string* error);
    bool answer_batch_device(const DeviceAnswerTables& tables, const AnswerBatchIn& in, AnswerBatchOut* out,
                             std::string* error);
    // Common entry point for walkers. The table type selects the backend, so
    // an upload failure cannot silently turn a device request into a host run.
    inline void answer_batch(const AnswerTables& tables, const AnswerBatchIn& in, AnswerBatchOut* out) {
        answer_batch_host(tables, in, out);
    }
    [[nodiscard]] inline bool answer_batch(const DeviceAnswerTables& tables, const AnswerBatchIn& in,
                                           AnswerBatchOut* out, std::string* error) {
        return answer_batch_device(tables, in, out, error);
    }

    // Whether the build has the device path.
    bool answer_device_built();

}  // namespace bolt
