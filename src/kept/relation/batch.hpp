// A batch speculates only on geometry. The original follower consumes the hits in
// source order, retaining its DFS, including the order of rows, events and crossings.
#pragma once
#include <atomic>
#include <memory>
#include "geometry.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt::lamp_detail {
    struct Packet;
    struct ExitRecord;
}  // namespace bolt::lamp_detail

namespace bolt::kept_gpu {
    struct Work {
        long long channels = 0, landings = 0, enters = 0, departures = 0, children = 0;
        long long passes = 0, surfaces = 0, absorbed = 0, mirrors = 0, home_steps = 0;
    };

    Device* borrow_channels(Geometry view);
    Geometry device_geometry(const Device* d);
    class Context {
    public:
        Context(const Carrier& carrier, const Channels& channels, bool channels_only = false);
        Geometry view() const { return device_geometry(device.get()); }
        void report(long long total) const;
        void add(const Work& w);

    private:
        friend class Batch;
        std::shared_ptr<channel_gpu::Device> channels_device_;
        std::unique_ptr<Device, decltype(&release)> device{nullptr, release};
        std::atomic<long long> batches{}, submitted{};
        Work work_;
    };

    class Batch {
    public:
        Batch(Context* context, const Carrier& carrier, const Channels& channels)
            : context_(context), carrier_(carrier), channels_(channels) {}
        void enter(int cell, int face, Vec2 st, Vec3 direction);
        void exit(const lamp_detail::ExitRecord& record);
        void channel(int cell, int face, Vec2 st, Vec3 point, Vec3 direction, std::uint64_t key);
        void leave(int cell, Vec3 point, Vec3 direction, const Handle& handle);
        void child(const lamp_detail::Packet& p);
        void run(std::vector<Hit>& output);
        std::size_t size() const { return queries_.size(); }

    private:
        Context* context_;
        const Carrier& carrier_;
        const Channels& channels_;
        std::vector<Query> queries_;
    };

    void compare(const EntryRelation& got, const EntryRelation& ref);
}  // namespace bolt::kept_gpu
