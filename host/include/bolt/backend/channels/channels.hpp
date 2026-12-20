// The channels (docs/implementation.md 6.8): the stored cell-to-cell step of a line. By
// geometry alone (it does not depend on the light), for every BUNDLE, one out position
// piece of a face times one direction square (an out-entry of the assembly), the list of
// the (cell, face) its lines can enter next:
//   - through a shared part it is the twin face (one entry in the list: no search);
//   - through the empty space it is the faces its lines can reach first: the faces the
//     cone of the bundle (its piece, its direction square) meets that no blocker hides
//     (channels.cpp, reach_of_exposed_bundles). The empty space's table holds the same
//     relation for the field (which in-entries an out-entry reaches: its support is a
//     sample of this list, taken at the nodes of the quadrature); the list is the whole of
//     it, by geometry, so the field's cell-to-cell relation and the rays' are ONE relation
//     in two uses. A bundle whose cone meets no face is the sink.
// A line that leaves a cell knows its bundle (its piece and square: found where it
// leaves) and intersects only the listed faces; a bundle with one listed face needs one
// intersection. `next` is the ONE function by which a line finds its next cell; the live
// search of the carrier (the tree over the regions, the faces across) is private to it:
// it is taken for a line with no bundle (one that starts in the empty space), and for a
// line that misses a listed face by no more than rounding (a case at a face's edge), which
// is counted. A line that meets no listed face meets no region.
#pragma once
#include <functional>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/channels/bundle_reach.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    // What the steps cost, by kind (one per user, summed by `add`).
    struct ChannelCounts {
        // Steps taken, and how each was found: through a shared part (the twin, no face
        // tested), to the sink with no listed face met (an empty list, or every listed face
        // missed: the list holds every face the lines can meet first), by the listed faces,
        // by the live search because the line had no bundle (it started in the empty space,
        // or no piece held its point) and because it missed a listed face by no more than
        // rounding.
        long steps = 0, shared = 0, stored_sink = 0, listed = 0, no_bundle = 0, fallbacks = 0;
        // The faces intersected: the listed ones, and those of the live search (its
        // regions' faces and the faces across a point).
        long faces_tested = 0, live_faces_tested = 0;

        void add(const ChannelCounts& o) {
            steps += o.steps;
            shared += o.shared;
            stored_sink += o.stored_sink;
            listed += o.listed;
            no_bundle += o.no_bundle;
            fallbacks += o.fallbacks;
            faces_tested += o.faces_tested;
            live_faces_tested += o.live_faces_tested;
        }
        // The faces tested a step, all kinds.
        Real faces_a_step() const {
            return steps > 0 ? static_cast<Real>(faces_tested + live_faces_tested) / static_cast<Real>(steps) : 0.0;
        }
    };

    // A line that leaves a cell, or starts in the empty space.
    struct Leaving {
        // The cell it leaves (an index of the carrier), -1: it starts in the empty space
        // and has no bundle.
        int cell = -1;
        // The face of that cell it leaves by, and the point's face coordinates in it.
        int face = -1;
        Vec2 st;
        // The world point and the unit world direction.
        Vec3 point{}, direction{};
        std::uint64_t key = 0;
    };

    // Where the line goes next: the cell it enters (-1: it meets no region, the sink),
    // by which face, the point's coordinates in that face of the cell's own frame, the
    // world point and the distance along the line from where it left.
    struct NextCell {
        int cell = -1;
        int face = -1;
        Vec2 st;
        Vec3 point{};
        Real distance = 0.0;
    };

#ifdef BOLT_CUDA_KEPT
    class SceneImage;
    namespace channel_gpu {
        struct Device;
        struct Input;
    }  // namespace channel_gpu
#endif

    class Channels {
    public:
        // The channels of `scene`, assembled from the cells `carrier` holds, in the same
        // order. Both must outlive the channels. `reach`, when given, finds the exposed bundles' lists
        // (bundle_reach.hpp) in place of the host.
        Channels(const Carrier& carrier, const AssembledScene& scene, const BundleLister& reach = {});

        // The next cell of the line. `counts` (if given) is added to.
        NextCell next(const Leaving& line, ChannelCounts* counts = nullptr) const;

        // The first region a line enters after it left a cell by a face into the empty space (the read's
        // lines), found in the list of the bundle it leaves in, the carrier's live search's own answer: `hit`
        // is the region entered (hit.cell < 0: none, the sink) and the result true. False asks the live
        // search: the line has no exposed bundle, or its list was shortened by a blocker (PRUNED), or its
        // exit does not lie strictly inside the piece or on the face's plane, or a listed region ties or
        // touches at zero distance, or the point entered lies at the edge of its face. A line that has a
        // shared neighbour crosses by `across`, not here.
        bool exposed_hit(const Leaving& line, CarrierHit& hit) const;
        // Whether these channels were made from this carrier and this scene, where they stand now.
        bool bound_to(const Carrier& carrier, const AssembledScene* scene) const {
            return carrier_ == &carrier && scene_ == scene && scene && stands_on_entries(*scene);
        }

        // The bundle of a line that leaves cell `cell` through `face` at `st` along the
        // world direction `direction`: its global out-entry, or -1 when no piece holds
        // the point.
        int bundle(int cell, int face, Vec2 st, Vec3 direction) const;

        // What making the channels did: the exposed pieces taken, the (piece, face) pairs
        // examined, the faces that stayed candidates of a piece (before its squares), the
        // (square, face) cone tests made, the blocker tests made, and the entries listed.
        struct BuildCounts {
            long pieces = 0, pairs = 0, candidates = 0, cone_tests = 0, blocker_tests = 0, listed = 0;
        };
        const BuildCounts& built() const { return built_; }

        // The channels refer to the carrier and the scene by address. When these were MOVED (a
        // carrier and channels made before the cells and the scene went into the frame's registry:
        // the cells' vector and the scene's vectors keep their buffers, the objects change place)
        // this makes them refer to the new places. `stands_on_entries(scene)` says whether the
        // channels were made from the same entries' buffer as the scene given (and
        // Carrier::stands_on(cells) the same of the cells; a copy is not the same): rebind is valid
        // only then.
        void rebind(const Carrier& carrier, const AssembledScene& scene) {
            carrier_ = &carrier;
            scene_ = &scene;
        }
        bool stands_on_entries(const AssembledScene& scene) const { return entries_data_ == scene.cell_entries.data(); }

        // What is stored: the bundles (out-entries) and the listed faces in all.
        long bundles() const { return bundles_; }
        long listed_faces() const { return static_cast<long>(faces_.size()); }
        // The listed faces of a global out-entry on an exposed part (cell, face).
        std::pair<const std::pair<int, int>*, const std::pair<int, int>*> list(int out) const;

    private:
#ifdef BOLT_CUDA_KEPT
        std::shared_ptr<channel_gpu::Device> device_;
        std::shared_ptr<channel_gpu::Input> input_;

    public:
        // The binding owns the host mirror used by CPU rays and the independent
        // device CSR used by resident kept. The latter never needs a readback.
        void prepare_device(SceneImage* image);
        void build_device(bool custom_scan, const std::function<void()>& submitted = {});
        void verify_device() const;
        auto device_channels() const { return device_; }

    private:
#endif
        friend struct ChannelsExperiment;
        friend struct KeptChannelView;

        struct Plane {
            Vec3 point{}, normal{};
        };
        // PRUNED is an exposed bundle whose list a blocker shortened: `next` treats it as EXPOSED (the blocked
        // faces are never first); only `exposed_hit` tells them apart, for it needs every contender.
        enum class Kind : char { NONE, SHARED, EXPOSED, PRUNED };

        // The listed faces of every exposed bundle: the faces its lines can reach first, by
        // geometry alone (see the file's header).
        void reach_of_exposed_bundles(const BundleLister& reach, bool fast);

        // The old search, as it was: across a shared part, else the first region. Only
        // `next` (for the lines described above) and the experiment call it.
        NextCell live(const Leaving& line, ChannelCounts* counts) const;
        const Plane& plane(int cell, int face) const {
            return planes_[static_cast<std::size_t>(plane_first_[static_cast<std::size_t>(cell)] + face)];
        }

        // The carrier and the scene the channels were made from, by address (rebind moves them).
        const Carrier* carrier_;
        const AssembledScene* scene_;
        // The first of scene.cell_entries when made: the locators hold the entries by address.
        const CellEntries* entries_data_;
        std::vector<std::unique_ptr<EntryLocator>> locators_;
        // The faces' planes in the world, by cell then face.
        std::vector<int> plane_first_;
        std::vector<Plane> planes_;
        // By global entry (the out-entries are used): how its lines go on, the twin of a
        // shared part, and the listed faces of an exposed part as ranges of faces_.
        std::vector<Kind> kind_;
        std::vector<std::pair<int, int>> twin_;
        std::vector<std::size_t> first_;
        std::vector<std::pair<int, int>> faces_;
        long bundles_ = 0;
        BuildCounts built_;
    };

}  // namespace bolt
