// The lamp end and the read's light maps on the card, behind one switch: BOLT_LAMP_DEVICE=1 (the default is off and the host stages are
// untouched). A kind of lamp, surface or size the device stage does not do is refused by name (printed once, LAMP_DEVICE_REFUSED ...) and
// the stage then runs as it does without the switch.
#pragma once

#include <cstddef>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "device_maps.hpp"
#include "src/kept/maps/maps.hpp"

namespace bolt::lamp_device {

    // Whether the switch is on (read at every call) and the build has the device parts.
    bool enabled();

    // Whether the host keeps a full copy of the read's maps (BOLT_LAMP_DEVICE_HOST_MAPS, default 1). 0: the maps are the card's alone.
    bool host_maps();

    // The memory the stage may hold on the card, in bytes: BOLT_LAMP_DEVICE_MB (default 1024), counted from sizes, never from free memory.
    std::size_t budget_bytes();

    // A map of the read in the container's layout, on the card (the lamp end's own pencil maps and the read's maps both).
    struct ResidentMap {
        int cell = -1;
        std::size_t pencil = 0;
        bool lamp = false;
        // The lattices (origin, axes, extent, shift of each view), the cell that holds each view's origin and the cells that hold content
        // and lend nothing: what the container's lview.*, lmap.origin_cell and lmap.unlent hold.
        Pencil lattice;
        std::vector<int> origin_cell, unlent_cells;
        std::vector<ViewResident> views;
        // lmap.i of the container: the pencil's number (`pencil`), the mode (1: raster), the views' count (views.size()) and the maps' triangle
        // table (the maps one builder made share one; the container numbers the distinct tables as it meets them).
        int mode = 1;
        std::shared_ptr<const TriangleTable> table;
    };

    // The most bytes the stage has held on the card in this process, counted from sizes (the triangles, the workers' scratch, the maps kept).
    std::size_t peak_bytes();

    // The maps kept on the card by the last stage that made them; the stage that makes maps again replaces them.
    std::vector<std::shared_ptr<const ResidentMap>> resident_maps();
    void release_resident_maps();

    // The rasteriser of the maps of one carrier (the lent triangles are uploaded on the first map). `lamp`: the maps of the lamp end
    // (the faces the lines cross are made too and the cells that meet at their face leave the lent triangles).
    class Builder {
    public:
        explicit Builder(bool lamp);
        ~Builder();
        Builder(const Builder&) = delete;
        Builder& operator=(const Builder&) = delete;
        // Takes the lent triangles a raster of the earlier device path's switches has already made (its host copy of them, made while the
        // pilots ran), instead of making them again; the raster keeps what it needs to make a map itself.
        void adopt(read2::Raster& raster);
        // The map of `pencil` through the cells of `carrier` as the host's raster makes it. False: refused (the reason is printed once) and
        // `map` is not to be used; the caller makes the map as it does without the switch. `cell` and `source` name the map for the registry.
        bool build(const Carrier& carrier, const Pencil& pencil, PencilCounts* made, PencilMap* map, int cell,
                   std::size_t source);

        // The same, made later together with the others deferred (several at once on the card): `slot` is where the map is to be put in `maps`.
        void defer(const Pencil& pencil, int cell, std::size_t source, std::size_t slot);
        // Makes every deferred map into maps[slot].map and adds their counts to `made`; returns the slots (and lattices) of the maps refused,
        // which the caller makes as it does without the switch.
        std::vector<std::pair<std::size_t, Pencil>> run(const Carrier& carrier, std::vector<LampSide::LightMap>& maps,
                                                        PencilCounts* made);

    private:
        struct State;
        std::unique_ptr<State> state_;
    };

    // What one lamp_side call (all its passes: the rule's pilots and the last) shares: a pass lays the sky and fills its vectors again, the
    // sky's means are the same in each, so the first pass keeps them. Made at the start of lamp_side; none lives outside it.
    class CallScope {
    public:
        CallScope();
        ~CallScope();
        CallScope(const CallScope&) = delete;
        CallScope& operator=(const CallScope&) = delete;
        static CallScope* current();
        std::shared_ptr<void> sky;
        // Work started for the call that nothing in it waits for (a table of the lent triangles' numbers made while the passes run): the call
        // ends when it is done.
        std::vector<std::future<void>> pending;
    };

    // The sky's field form laid on the in-entries (the host's lay_sky): the same flux in the same order. The mean radiance of each (cell, face,
    // square) is found once a call, on the card from the data of the environments (Source::sky_environments), or by the threads where a cell
    // does not give them; `carriers` and `carrier` name the cells whose functions `skies` holds, in order.
    void lay_sky(const std::vector<const std::function<Colour(Vec3)>*>& skies, const AssembledScene& scene, LampSide* out,
                 const Carrier& carrier, const std::vector<SourceCarrier>& carriers);

    // The lamp end's vectors by unknown made zero by the threads (the pages first touched in parallel), as the host's assign and resize make them.
    void zero_vectors(LampSide* out, std::size_t unknowns, bool flight);

    // The lamp's lent triangles made while the pilots run (the earlier device path's prepare_lamp does the same on one thread): the cells'
    // triangles carried to the world by the threads; the table of their numbers only when something reads it (the host keeps the maps, or a flat
    // mirror's image pencil looks the map up).
    std::future<read2::Raster> prepare_lamp(const Carrier& carrier);

    // The refusal of a stage, said once a process for each reason.
    void refuse(const std::string& what, const std::string& why);
    // What the stage does that a reader of the host's products must know, said once a process.
    void notice(const std::string& what, const std::string& text);

}  // namespace bolt::lamp_device
