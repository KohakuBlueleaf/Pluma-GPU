// The direct light of the sources that declare a pencil, read from the lamp end's visibility
// maps (docs/implementation.md 7.1, 7.2): at an event the kernel toward the source, the source's
// declared strength and law, and the map's seen or hidden at the event's point, exact edges and
// no line (a point the map is not sure of is resolved by one line of the general path, the
// look-up's own rule). The same integral as a connection's, the map in the place of the segment's
// transmittance.
#pragma once

#include "bolt/xport/access.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/inputs.hpp"
#include "bolt/backend/read/sky_certificate.hpp"
#include "bolt/backend/read/stats.hpp"

namespace bolt {

    // THE DIRECT TERM OF AN AREA LAMP (docs/implementation.md 7.1, "the direct term of an area lamp").
    // The lamp's light at a pushed event x is a sum over the lamp's own bins (one pencil and one
    // visibility map a bin, at the bin's centre y_k, the bin of the area a_k):
    //     E(x) = sum_k L_k G(x, y_k) a_k v_k(x),
    // v_k the share of bin k that x sees. The forms differ only in v_k; each is one value of the key
    // `dform=` and each is tested apart. Only the pencils of an emitter group (`Source::emitter_groups`)
    // are bins; every other pencil (a sky's node, a point or a spot) is read as before.
    //   POINT  v_k = the centre's map (0 or 1; a point the map is not sure of by one line).
    //   RAMP   today's edge ramp (the default): the share by the nearest change of the map.
    //   SHARE  the bin's exposed share by the edge's position: the half plane that x's shadow edge
    //          cuts out of the bin's triangle, from the signed distance to the edge and the
    //          blocker's depth AT THE EDGE. It reads the edge in the bin's OWN map for every bin whose
    //          centre is hard (no neighbour's map is asked); the edge's normal goes from the map's
    //          lattice to the lamp by the inverse transpose of the lattice's map. Exact for one
    //          straight edge across the bin.
    //   MARCH  asks the neighbouring bins' maps: where one disagrees with the bin's about x it takes
    //          each centre's signed distance (positive where its map sees x) and fits the field
    //          they make, linear over the bin and its neighbours' centres, taking the area where it is
    //          positive. Exact for one straight edge across the bin and its neighbours; a bin with
    //          fewer than two usable neighbours (the model has two unknowns) is undecided.
    //   LINES  asks the neighbours' maps too: a bin whose centre map disagrees with a neighbouring
    //          bin's sends m x m regular lines from x to the bin's points, each resolved by the general
    //          path; v the share that arrive.
    // In every form v is in [0, 1]. A bin whose neighbours' maps all agree with its own (MARCH, LINES)
    // is its centre's 1 or 0 with no extra work; SHARE has no such shortcut: its probe of the edge is
    // made for each hard bin (a bin with no edge in its band keeps its centre). Where the edge is not
    // decidable (two edges within the band, a blocker nearer than the first-order law holds, the band
    // across a view's border, too few neighbours) SHARE and MARCH take LINES. The counts are of one
    // kind in every form: a bin resolved by lines is counted undecided, its lines counted, and cut when
    // the share that arrives is fractional; a bin resolved by the form's geometry is cut when its share
    // is fractional.
    enum class DirectForm { POINT, RAMP, SHARE, MARCH, LINES };

    const char* direct_form_name(DirectForm form);
    // The form of a word (`point`, `ramp`, `share`, `march`, `lines`); false for another word.
    bool direct_form_from_name(const std::string& name, DirectForm* form);

    struct DirectOptions {
        DirectForm form = DirectForm::RAMP;
        // The key `dm`: the lines a side of a bin's m x m regular lines (LINES, and the other forms'
        // undecided bins).
        int lines = 2;
        // The key `dq`: the draws a bin of an area lamp takes where a near blocker clips it and no certificate
        // holds (each draw one pair of points and one visibility query): their mean is the bin's term. 1: one.
        int queries = 1;
    };

    // What the forms counted, in all events: bins summed (every bin of an area lamp whose term was
    // read), bins cut (0 < v < 1 by the form's own geometry), bins undecided (taken by lines) and the
    // lines sent. The program divides by its pixels for the line it prints.
    struct DirectCounts {
        long summed = 0, cut = 0, undecided = 0, lines = 0;
    };

    struct EventShadows;

    class LightMaps {
        friend struct xport::Access;
    public:
        // `maps` are the lamp end's light maps in the order it made them (the k-th of a cell
        // is the k-th of that cell's `source.pencils`). A cell is MAPPED when it has pencils and
        // every one of its pencils has a map of the shape it declares (a point or a spot a
        // perspective one, a directional a parallel one).
        // `edge`: a PARALLEL pencil that declares a width is read with its edge as a ramp (the map
        // gives, once, the distance of each lattice cell to the nearest change of what the lines
        // through it first meet).
        // `patch_split`: the per-patch list (ReadInputs::patch_split; 0: none).
        // `direct`: the form of an area lamp's direct term (DirectForm; the default is today's ramp).
        LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps, bool edge = true, int patch_split = 0,
                  DirectOptions direct = DirectOptions{});

        void index_cost(ReadStats& stats) const;

        // The counts of the direct term's forms so far (all threads).
        DirectCounts direct_counts() const {
            return {tally_summed_.load(), tally_cut_.load(), tally_undecided_.load(), tally_lines_.load()};
        }

        bool mapped(int cell) const {
            return static_cast<std::size_t>(cell) < mapped_.size() && mapped_[static_cast<std::size_t>(cell)];
        }
        const std::vector<int>& mapped_cells() const { return cells_; }
        // Whether `direct` gives the same light at an event whatever the key it is asked with: every cell's
        // transmission is key-free (a cell is empty or declares FIXED_TRANSMISSION) and every mapped pencil is
        // parallel (the points and edge choices of an area lamp's bins are keyed). Decided from the cells' declarations
        // when the maps are made, never from what a draw happened to give.
        bool fixed_direct() const { return fixed_direct_; }

        // The light of every mapped cell's pencils at the event `a` of cell `e` (world point
        // xw), for a line of weight `weight`: weight x kernel x seen x strength (and the
        // law, and 1 / r^2). `key` keys a choice at an edge. The counts of the look-ups are
        // added to *stats.
        // `sky`: what the stage proved for this event (7.3), if anything: it is used only where the
        // per-patch list leaves a sky beam to the look-up, and never changes the value.
        Colour direct(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key, ReadStats* stats,
                      const SkyEvent* sky = nullptr) const;

        // The sky's beams the bulk proofs are made for, in the order of the bits of their sets (7.3), and, for
        // an event, the beams entered for it: those that face its surface and that the per-patch list leaves
        // to the look-up (as bits of `entered`, `ceil(beams / 64)` words, which the call adds to). The
        // per-patch list is asked here, as the direct term asks it.
        const std::vector<SkyBeam>& sky_beams() const { return sky_beams_; }
        void sky_enter(int e, const Answer& a, Vec3 xw, std::uint64_t key, ReadStats* stats,
                       std::uint64_t* entered) const;

    private:
        const Carrier& carrier_;
        bool fixed_direct_ = true;
        // By cell: its maps (in the order of its pencils), and whether it is mapped.
        std::vector<std::vector<const PencilMap*>> maps_;
        // By cell and pencil: the edge field of its map (empty: the hard map).
        struct EdgeField {
            int width = 0, height = 0;
            // By lattice cell: the offset (cells) to the nearest cell with a neighbour of another
            // first meeting, and that cell's neighbour across the change.
            std::vector<std::int16_t> dx, dy;
            std::vector<int> partner;
        };
        // By cell, pencil, view (a PARALLEL map has one view, a point's cube six).
        std::vector<std::vector<std::vector<EdgeField>>> edges_;
        // The ramp share (1 lit .. 0 shadow) of the point `xw` for the pencil `k` of cell `s`
        // whose map answered `t` (1 or 0): t where no change is within the ramp.
        Real ramp(const std::vector<EdgeField>& fields, const PencilMap& map, const SourcePencil& sp, Vec3 xw, Real t,
                  int receiver, const Answer& event, bool classify_only, ReadStats* stats, EventShadows* shadows) const;
        std::vector<char> mapped_;
        std::vector<int> cells_;
        bool edge_ramp_ = true;

        // The transmittance of pencil k of cell s at the point of the event `a` of cell e: the
        // map's look-up (counted into *counts) and the penumbra ramp.
        // `sky`: what is proven for the point (7.3): the centre (the look-up is not made) and that the ramp
        // would give the centre's value (the ramp is not made).
        Colour visibility(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                          PencilLookupCounts* counts, ReadStats* stats, bool classify_only = false,
                          SkyVerdict sky = SkyVerdict{}, EventShadows* shadows = nullptr) const;
        // By cell and pencil: the place of a sky beam in `sky_beams_` (-1: not one).
        std::vector<std::vector<int>> sky_index_;
        std::vector<SkyBeam> sky_beams_;

        // THE PER-PATCH LIST (7.2). The receiver's triangle is cut into split x split patches (a
        // regular subdivision, the triangle's own barycentric lattice). For a patch and a pencil,
        // once, from probes (the patch's corners, edge middles and centre, each by the look-up and
        // the ramp as a point is) and the pencil's edge field: WHOLLY LIT (all probes see it, with
        // no ramp, and no change of what the lines meet within the patch's footprint in the
        // lattice and the margin of a cell), WHOLLY IN SHADOW likewise, else MIXED (looked up for
        // every point). The footprint's centre is where the edge field is read: the nearest change
        // must be farther than the probes' spread and a cell and a half.
        enum PatchState : std::uint8_t { UNKNOWN = 0, LIT = 1, SHADOW = 2, MIXED = 3 };
        int patch_split_ = 0;
        // By cell: the index in its lent triangles of a key.
        std::vector<std::unordered_map<std::uint64_t, int>> triangle_of_;
        // By cell: the number of the cell's first pencil among all mapped pencils.
        std::vector<std::size_t> pencil_base_;
        std::size_t pencil_total_ = 0;
        struct PatchKey {
            int cell;
            std::uint64_t key;
            std::uint32_t tile;
            bool operator==(const PatchKey& o) const { return cell == o.cell && key == o.key && tile == o.tile; }
        };
        struct PatchKeyHash {
            std::size_t operator()(const PatchKey& k) const {
                return static_cast<std::size_t>((static_cast<std::uint64_t>(k.cell) + 1) * 0x9e3779b97f4a7c15ULL ^
                                                (k.key * 0xbf58476d1ce4e5b9ULL + k.tile * 0x94d049bb133111ebULL));
            }
        };
        struct PatchShard {
            std::mutex mutex;
            std::unordered_map<PatchKey, std::unique_ptr<std::atomic<std::uint8_t>[]>, PatchKeyHash> tiles;
        };
        static constexpr int PATCH_SHARDS = 64;
        std::unique_ptr<PatchShard[]> shards_;
        PatchState patch_state(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                               ReadStats* stats) const;

        // THE BINS OF AN AREA LAMP. By cell and pencil: the emitter group the pencil is a bin of (-1:
        // not a bin), the bin's edge neighbours (the pencils whose triangles share an edge with it, -1
        // where there is none) and, when the group's lattice is the declared one (p x p congruent
        // triangles, the generator's order), the bin's triangle in the world.
        struct Bin {
            int group = -1;
            std::array<int, 3> neighbour{-1, -1, -1};
            bool shaped = false;
            std::array<Vec3, 3> vertex{};
        };
        std::vector<std::vector<Bin>> bins_;
        std::vector<std::array<Vec3, 3>> opaque_support_;
        // Consecutive runs only: the clipping order and its work limit are observable.
        std::vector<std::array<Vec3, 2>> support_boxes_;
        // Cells too large for the support budget retain one conservative bound, not their mesh.
        struct Bound {
            Vec3 centre;
            Real radius;
        };
        std::vector<Bound> excluded_;
        bool complete_support_ = true;
        bool separated(const std::array<Vec3, 3>& bin, Vec3 x, ReadStats* stats) const;
        // The bins of one cell's pencils (made once, by the generator's order of the points).
        static void make_bins(const UnifiedCell& cell, std::vector<Bin>& out);
        DirectOptions direct_;
        mutable std::atomic<long> tally_summed_{0}, tally_cut_{0}, tally_undecided_{0}, tally_lines_{0};

        // What one event's bins of one lamp cell have read so far: the centre's transmittance by pencil.
        struct BinWork {
            std::vector<Colour> t;
            std::vector<char> have;
        };
        // What one event's bins counted (added to the totals once).
        struct BinTally {
            long summed = 0, cut = 0, undecided = 0, lines = 0;
        };
        // The edge of the map of pencil k of cell s as the point xw sees it: the nearest boundary
        // between the cells that are lit for the point and those that are shadow for it, fitted by a
        // straight line through the boundary's neighbourhood. `theta` is the signed angle from the
        // point's direction to the edge, positive on the lit side, along the unit vector `lit_ward`
        // (perpendicular to the direction, toward the lit cells); `blocker` is the distance of the
        // shadowed cell next to the edge (d_b); `kappa` is 1 / d_b - 1 / d_x. UNDECIDED: two edges
        // within the band, a blocker nearer than the first-order law holds, or the band across a
        // view's border. NONE: no change that matters within the band.
        struct EdgeProbe {
            enum class Kind { NONE, EDGE, UNDECIDED } kind = Kind::NONE;
            Real theta = 0.0, blocker = 0.0, kappa = 0.0;
            Vec3 lit_ward{};
        };
        EdgeProbe probe_edge(int s, std::size_t k, Vec3 xw, Vec3 normal) const;
        // The centre's transmittance of bin q of cell s at xw: the per-patch list's verdict where it
        // has one, else the map's look-up (no ramp); kept in `work`.
        Colour centre_transmittance(int s, std::size_t q, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                    ReadStats* stats, BinWork& work) const;
        // The share of bin k of cell s that the point sees, by the form (SHARE, MARCH, LINES).
        Colour bin_transmittance(int s, std::size_t k, int e, const Answer& a, Vec3 xw, std::uint64_t key,
                                 ReadStats* stats, BinWork& work, BinTally& tally) const;
        // The m x m regular lines from xw to the bin's points, resolved by the general path.
        Colour bin_lines(int s, std::size_t k, int e, Vec3 xw, std::uint64_t key, BinTally& tally) const;
    };

}  // namespace bolt
