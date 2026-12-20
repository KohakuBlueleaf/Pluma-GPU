// The empty space's table (backend/empty/table.hpp) made on an NVIDIA GPU (CUDA and OptiX): the same nodes as
// empty_table's; where their light lands is not computed by overlaps but estimated by rays, the same number from each
// node, stratified over the piece and the node's directions. The same interface gives the same rays. Single precision.
// Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <cstddef>
#include <functional>
#include <memory>

#include "bolt/backend/empty/table.hpp"

namespace bolt::device_table {
    struct KeptSurfaces;
}  // namespace bolt::device_table

namespace bolt {

    // The time of each part of table_on_device in milliseconds (the host's clock, the device waited for at the end
    // of each part), and what it took.
    struct DeviceTableTimes {
        // The interface as flat arrays, and their way up; the faces each out-entry can meet.
        Real flatten = 0.0f, upload = 0.0f, reach = 0.0f;
        // Over the batches of out-entries: the nodes, their landings, the sums by entry.
        Real nodes = 0.0f, land = 0.0f, sums = 0.0f;
        // The acceleration structure of the pieces and the faces.
        Real structure = 0.0f;
        Real total = 0.0f;
        // The batches made, and of them those that outgrew a buffer and were made again smaller; the nodes landed.
        int batches = 0, outgrown = 0;
        long long leaves = 0;
        // The most memory of the device the table held, in bytes (the kernels' own stacks apart).
        long long device_bytes = 0;
    };

    // The table's OptiX pipeline, of no scene: made once, its time in setup_ms.
    class TablePipeline {
    public:
        struct Impl;
        TablePipeline();
        TablePipeline(const TablePipeline&) = delete;
        TablePipeline& operator=(const TablePipeline&) = delete;
        ~TablePipeline();
        Real setup_ms() const;
        const Impl& impl() const { return *impl_; }

    private:
        std::unique_ptr<Impl> impl_;
    };

    // The table's values as they lie on the device (the order of EmptyTable::G, so by out-entry, its column):
    // in-entry, out-entry, share and four moments a value; `stream` is the table's.
    struct DeviceTableValues {
        const int *rows = nullptr, *cols = nullptr;
        const Real *vals = nullptr, *moments = nullptr;
        std::size_t count = 0;
        void* stream = nullptr;
    };

    // The table in the device's memory, its values in the order (out-entry, in-entry), and by entry what an out-entry
    // has besides them. The kernels' buffers are given back.
    class DeviceTable {
    public:
        struct Held;
        explicit DeviceTable(std::unique_ptr<Held> held);
        DeviceTable(DeviceTable&&) noexcept;
        DeviceTable& operator=(DeviceTable&&) noexcept;
        ~DeviceTable();
        // The table brought to the host; from any thread, one at a time.
        EmptyTable host() const;
        DeviceTableValues values() const;
        // What the table's rays were traced against, kept as long as the table (table_rays.hpp); null for an interface
        // with no out-entry on an exposed part.
        const device_table::KeptSurfaces* surfaces() const;

    private:
        std::unique_ptr<Held> held_;
    };

    // The rays of a node of the device's table by default.
    constexpr int TABLE_RAYS_DEFAULT = 16;

    // The table of `itf` with the tolerance c, for empty_table(itf, s, c) (no cover; of the counts only the directions
    // and the values); the rays take the place of the s x s rule, which the table only states; `rays`, a power of two,
    // are the rays of a node (the sequence they follow is stratified at those). Throws std::runtime_error, saying
    // which, for an interface that has more than the kernels' room. `pipeline` is asked for once the steps that trace
    // nothing are done: it may wait for one that is still being made.
    DeviceTable table_on_device(const Interface& itf, int s, Real c,
                                const std::function<const TablePipeline&()>& pipeline,
                                DeviceTableTimes* times = nullptr, int rays = TABLE_RAYS_DEFAULT);

}  // namespace bolt
