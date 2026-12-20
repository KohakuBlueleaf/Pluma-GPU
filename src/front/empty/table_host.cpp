// The host's side of the empty space's table on the device (device_table.hpp): the interface as flat arrays, the
// batches of out-entries with their buffers, and the table put together from the batches' entries.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/backend/empty/reach.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "bolt/unified/ray_share.hpp"
#include "table_arrays.hpp"
#include "table_rays.hpp"

namespace bolt {

    namespace {

        using namespace device_table;
        using device_walk::check;
        using device_walk::Clock;
        using device_walk::ms_since;
        using device_walk::PoolBlock;

        // The buffers of a batch, in elements; a batch that outgrows one is made again with half its out-entries.
        constexpr int NODE_ROOM = 1 << 22, LEAF_ROOM = 1 << 22, SLOT_ROOM = 1 << 22, ENTRY_ROOM = 3 << 20,
                      CLASS_ROOM = 1 << 22;
        // The first batch's out-entries, and the share of a buffer the next batch is sized to fill.
        constexpr int FIRST_COLUMNS = 1 << 14;
        constexpr Real FILL = 0.6f;
        // A launch put on the stream before the nodes it divides are counted: wider than the batch before says, by this
        // ratio and this many threads.
        constexpr Real WIDER = 1.25f;
        constexpr int LEAST_WIDTH = 4096;

        V2 flat(Vec2 v) {
            return {v.x, v.y};
        }
        V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }

        [[noreturn]] void refuse(const std::string& what) {
            throw std::runtime_error("table_on_device: " + what);
        }

        // The interface as the kernels read it.
        struct Flat {
            std::vector<Face> faces;
            std::vector<Cell> regions;
            std::vector<Piece> pieces;
            std::vector<Loop> polygons;
            std::vector<V2> vertices;
            std::vector<Sender> senders;
            std::vector<Column> columns;
            std::vector<int> column_entry;
            std::vector<DirectionBox> boxes;
            std::vector<int> coarse_first, fine_first;
        };

        void flatten_faces(const Interface& itf, Flat& out) {
            int most_K = 0;
            for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
                const bolt::Region& r = itf.regions[static_cast<std::size_t>(c)];
                const int K = itf.K_of(c);
                most_K = std::max(most_K, K);
                Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
                for (int f = 0; f < r.face_count(); ++f) {
                    const RegionFace rf = r.face(f);
                    const Frame frame = r.frame(f);
                    const int fi = itf.face_index(c, f);
                    Face g{};
                    g.origin = flat(rf.origin);
                    g.eu = flat(rf.eu);
                    g.ev = flat(rf.ev);
                    g.normal = flat(rf.normal);
                    g.t1 = flat(frame.t1);
                    g.t2 = flat(frame.t2);
                    g.m = flat(frame.m);
                    std::vector<Vec3> corners;
                    if (r.is_box()) {
                        for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                            corners.push_back(rf.point(st));
                        }
                    } else {
                        corners = r.polygon(f);
                    }
                    if (corners.size() > static_cast<std::size_t>(FACE_ROOM)) {
                        refuse("more vertices a face than the kernels hold");
                    }
                    g.vertices = static_cast<int>(corners.size());
                    for (std::size_t k = 0; k < corners.size(); ++k) {
                        g.vertex[k] = flat(corners[k]);
                        g.extent = std::max(g.extent, length(corners[k] - corners[0]));
                    }
                    for (std::size_t k = 0; k + 2 < corners.size() && g.turn == 0; ++k) {
                        const Real w =
                            dot(cross(corners[k + 1] - corners[k], corners[k + 2] - corners[k + 1]), rf.normal);
                        g.turn = w > 0 ? Real(1) : w < 0 ? Real(-1) : Real(0);
                    }
                    for (const Vec3 p : r.polygon(f)) {
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                    g.region = c;
                    g.nu = itf.face_nu[static_cast<std::size_t>(fi)];
                    g.nv = itf.face_nv[static_cast<std::size_t>(fi)];
                    out.faces.push_back(g);
                }
                out.regions.push_back({std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z}), K});
            }
            // The squares' boxes of directions, by the counts that occur.
            out.coarse_first.assign(static_cast<std::size_t>(most_K) + 1, -1);
            out.fine_first = out.coarse_first;
            for (const Cell& r : out.regions) {
                const std::size_t k = static_cast<std::size_t>(r.K);
                if (out.coarse_first[k] >= 0) {
                    continue;
                }
                for (const auto& [first, count] :
                     {std::pair<int*, int>{&out.coarse_first[k], r.K}, {&out.fine_first[k], PARTS * r.K}}) {
                    *first = static_cast<int>(out.boxes.size());
                    for (int q = 0; q < count * count; ++q) {
                        const VectorBox b = square_directions_box(count, q);
                        const auto over = [](Vec3 v) { return V3{1 / v.x, 1 / v.y, 1 / v.z}; };
                        out.boxes.push_back({flat(b.lo), flat(b.hi), over(b.lo), over(b.hi)});
                    }
                }
            }
        }

        void flatten_pieces(const Interface& itf, Flat& out) {
            const int count = static_cast<int>(itf.pieces.size());
            out.pieces.resize(static_cast<std::size_t>(count));
            for (int p = 0; p < count; ++p) {
                const PositionPiece& q = itf.pieces[static_cast<std::size_t>(p)];
                Piece& g = out.pieces[static_cast<std::size_t>(p)];
                g.polygon = static_cast<int>(out.polygons.size());
                g.polygons = static_cast<int>(q.polygons.size());
                g.shared = itf.parts[static_cast<std::size_t>(q.part)].shared ? 1 : 0;
                for (const bolt::Polygon& poly : q.polygons) {
                    if (poly.size() < 3) {
                        refuse("a piece's polygon of fewer than three vertices");
                    }
                    out.polygons.push_back(
                        {area(poly), static_cast<int>(out.vertices.size()), static_cast<int>(poly.size())});
                    for (const Vec2 v : poly) {
                        out.vertices.push_back(flat(v));
                    }
                }
                if (!g.shared) {
                    const int K = itf.K_of(q.cell);
                    for (int k = 0; k < K * K; ++k) {
                        out.columns.push_back({static_cast<int>(out.senders.size()), k});
                        out.column_entry.push_back(itf.entry(p, SIDE_OUT, k));
                    }
                    out.senders.push_back({});
                    out.senders.back().piece = p;
                    out.senders.back().column = static_cast<int>(out.columns.size()) - K * K;
                }
            }
#pragma omp parallel for schedule(static)
            for (int p = 0; p < count; ++p) {
                const PositionPiece& q = itf.pieces[static_cast<std::size_t>(p)];
                Piece& g = out.pieces[static_cast<std::size_t>(p)];
                // The area centroid, the origin of the moments (table.cpp's polygon_area_centroid).
                Vec2 at{0.0f, 0.0f};
                Real weight = 0.0f;
                for (const bolt::Polygon& poly : q.polygons) {
                    Real twice = 0.0f;
                    Vec2 m{0.0f, 0.0f};
                    for (std::size_t i = 0; i < poly.size(); ++i) {
                        const Vec2 u = poly[i], v = poly[(i + 1) % poly.size()];
                        const Real cr = cross(u, v);
                        twice += cr;
                        m = m + cr * (u + v);
                    }
                    if (twice != 0.0f) {
                        const Real a = std::abs(0.5f * twice);
                        at = at + a * ((1.0f / (3.0f * twice)) * m);
                        weight += a;
                    }
                }
                at = weight > 0.0f ? (1.0f / weight) * at : q.polygons[0][0];
                g.centroid = flat(at);
                g.median = g.shared ? V2{0.0f, 0.0f} : flat(piece_medians(q.polygons));
                g.area = q.area;
                g.polygon_area = area(q.polygons);
                g.entry = itf.entry(p, SIDE_IN, 0);
                g.face = itf.face_index(q.cell, q.face);
            }
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < out.senders.size(); ++i) {
                Sender& s = out.senders[i];
                const PositionPiece& q = itf.pieces[static_cast<std::size_t>(s.piece)];
                const Frame frame = itf.regions[static_cast<std::size_t>(q.cell)].frame(q.face);
                const PlaneCoords plane = itf.plane(q.cell, q.face);
                const Vec3 first = plane.point(q.polygons[0][0]);
                Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
                for (const bolt::Polygon& poly : q.polygons) {
                    for (const Vec2 v : poly) {
                        const Vec3 x = plane.point(v);
                        const Vec3 l{dot(x, frame.t1), dot(x, frame.t2), dot(x, frame.m)};
                        lo = {std::min(lo.x, l.x), std::min(lo.y, l.y), std::min(lo.z, l.z)};
                        hi = {std::max(hi.x, l.x), std::max(hi.y, l.y), std::max(hi.z, l.z)};
                        s.extent = std::max(s.extent, length(x - first));
                    }
                }
                s.box = {flat(lo), flat(hi)};
            }
        }

        // Memory of the device that the table holds, counted.
        struct Device {
            cudaStream_t stream = nullptr;
            long long bytes = 0, most = 0;
            Device() { check(cudaStreamCreate(&stream), "cudaStreamCreate"); }
            Device(const Device&) = delete;
            Device& operator=(const Device&) = delete;
            ~Device() { cudaStreamDestroy(stream); }
            // A kernel that could not start is seen here, not by a later stage's check.
            void wait() const {
                check(cudaGetLastError(), "the table's kernels");
                check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            }
        };
        template <class T> struct Array {
            Device& device;
            PoolBlock block;
            explicit Array(Device& d) : device(d), block(d.stream) {}
            ~Array() { device.bytes -= static_cast<long long>(block.size); }
            T* make(std::size_t count) {
                device.bytes -= static_cast<long long>(block.size);
                block.allocate(count * sizeof(T));
                device.bytes += static_cast<long long>(block.size);
                device.most = std::max(device.most, device.bytes);
                return get();
            }
            T* upload(const std::vector<T>& from) {
                make(from.size());
                if (!from.empty()) {
                    check(cudaMemcpyAsync(block.data, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice,
                                          device.stream),
                          "the table's inputs up");
                }
                return get();
            }
            void release() {
                device.bytes -= static_cast<long long>(block.size);
                block.release();
            }
            T* get() const { return reinterpret_cast<T*>(block.data); }
        };

        template <class T> void download(Device& d, T* to, const T* from, std::size_t count) {
            if (count > 0) {
                check(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyDeviceToHost, d.stream),
                      "the table's entries down");
            }
        }

        // Values of the table in one block: the rows, the columns, the shares, the moments.
        struct EntryBlock {
            Array<char> bytes;
            std::size_t count;
            EntryBlock(Device& d, std::size_t n) : bytes(d), count(n) { bytes.make(n * ENTRY_BYTES); }
            Entries arrays() const {
                int* rows = reinterpret_cast<int*>(bytes.get());
                Real* vals = reinterpret_cast<Real*>(rows + 2 * count);
                return {rows, rows + count, vals, vals + count};
            }
        };

        void on_device(Device& d, void* to, const void* from, std::size_t bytes) {
            check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, d.stream), "the table's parts together");
        }

        // The arrays a TableScene points to, but the faces each column can meet.
        struct SceneArrays {
            Array<Face> faces;
            Array<Cell> regions;
            Array<Piece> pieces;
            Array<Loop> polygons;
            Array<V2> vertices;
            Array<int> coarse_first, fine_first;
            Array<Sender> senders;
            Array<Column> columns;
            Array<int> column_entry;
            Array<DirectionBox> boxes;
            explicit SceneArrays(Device& d)
                : faces(d), regions(d), pieces(d), polygons(d), vertices(d), coarse_first(d), fine_first(d), senders(d),
                  columns(d), column_entry(d), boxes(d) {}
        };

    }  // namespace

    struct DeviceTable::Held {
        Device device;
        int s = 1;
        Real c = 0.0f;
        std::size_t entries = 0;
        EmptyTable::Counts counts;
        // None for an interface with no out-entry on an exposed part.
        std::unique_ptr<EntryBlock> values;
        Array<Real> by_entry{device};
        // What the rays were traced against.
        SceneArrays scene{device};
        std::unique_ptr<const SurfaceStructure> structure;
        KeptSurfaces surfaces{};

        ByEntry arrays() const {
            Real* at = by_entry.get();
            return {at, at + entries, at + 2 * entries, at + 3 * entries, at + 4 * entries, at + 8 * entries};
        }
    };
    DeviceTable::DeviceTable(std::unique_ptr<Held> held) : held_(std::move(held)) {
    }
    DeviceTable::DeviceTable(DeviceTable&&) noexcept = default;
    DeviceTable& DeviceTable::operator=(DeviceTable&&) noexcept = default;
    DeviceTable::~DeviceTable() = default;

    DeviceTableValues DeviceTable::values() const {
        if (!held_->values) {
            return {};
        }
        const Entries e = held_->values->arrays();
        return {e.rows, e.cols, e.vals, e.moments, held_->values->count, held_->device.stream};
    }

    const KeptSurfaces* DeviceTable::surfaces() const {
        return held_->structure ? &held_->surfaces : nullptr;
    }

    EmptyTable DeviceTable::host() const {
        Device& d = held_->device;
        EmptyTable t;
        t.s = held_->s;
        t.c = held_->c;
        t.counts = held_->counts;
        const std::size_t ne = held_->entries, n = held_->values ? held_->values->count : 0;
        // The moments are over half of it: their memory is made beside the rest's.
        auto moments = std::async(std::launch::async, [&]() { t.M.resize(n); });
        t.G.rows.resize(n);
        t.G.cols.resize(n);
        t.G.vals.resize(n);
        for (std::vector<Real>* v : {&t.sink, &t.lost, &t.spread, &t.distance}) {
            v->assign(ne, 0.0f);
        }
        t.sink_moment.assign(ne, std::array<Real, 4>{});
        t.lost_moment.assign(ne, std::array<Real, 4>{});
        moments.get();
        if (held_->values) {
            const Entries e = held_->values->arrays();
            download(d, t.G.rows.data(), e.rows, n);
            download(d, t.G.cols.data(), e.cols, n);
            download(d, t.G.vals.data(), e.vals, n);
            download(d, reinterpret_cast<Real*>(t.M.data()), e.moments, 4 * n);
            const ByEntry b = held_->arrays();
            download(d, t.sink.data(), b.sink, ne);
            download(d, t.lost.data(), b.lost, ne);
            download(d, t.spread.data(), b.spread, ne);
            download(d, t.distance.data(), b.distance, ne);
            download(d, reinterpret_cast<Real*>(t.sink_moment.data()), b.sink_moment, 4 * ne);
            download(d, reinterpret_cast<Real*>(t.lost_moment.data()), b.lost_moment, 4 * ne);
            d.wait();
        }
        return t;
    }

    DeviceTable table_on_device(const Interface& itf, int s, Real c,
                                const std::function<const TablePipeline&()>& pipeline, DeviceTableTimes* times,
                                int rays) {
        if (rays < 1 || rays > (1 << 16) || (rays & (rays - 1)) != 0) {
            throw std::invalid_argument("table_on_device: the rays of a node are a power of two, 1 to 65536");
        }
        if (s < 1) {
            throw std::invalid_argument("table_on_device: s must be at least 1");
        }
        if (!(c >= 0.0f)) {
            throw std::invalid_argument("table_on_device: c must not be negative");
        }
        static_assert(sizeof(Real) == sizeof(0.0F), "the device's table is built in single precision");
        const auto start = Clock::now();
        DeviceTableTimes tm;
        auto t0 = Clock::now();
        Flat flat_itf;
        flatten_faces(itf, flat_itf);
        flatten_pieces(itf, flat_itf);
        const int columns = static_cast<int>(flat_itf.columns.size());
        tm.flatten = ms_since(t0);

        auto held = std::make_unique<DeviceTable::Held>();
        held->s = s;
        held->c = c;
        held->entries = static_cast<std::size_t>(itf.entry_count());
        if (columns == 0) {
            if (times) {
                *times = tm;
            }
            return DeviceTable(std::move(held));
        }

        t0 = Clock::now();
        device_walk::kept_pool();
        Device& dev = held->device;
        SceneArrays& up = held->scene;
        Array<int>& column_entry = up.column_entry;
        TableScene sc{};
        sc.faces = up.faces.upload(flat_itf.faces);
        sc.regions = up.regions.upload(flat_itf.regions);
        sc.pieces = up.pieces.upload(flat_itf.pieces);
        sc.polygons = up.polygons.upload(flat_itf.polygons);
        sc.vertices = up.vertices.upload(flat_itf.vertices);
        sc.senders = up.senders.upload(flat_itf.senders);
        sc.columns = up.columns.upload(flat_itf.columns);
        column_entry.upload(flat_itf.column_entry);
        sc.boxes = up.boxes.upload(flat_itf.boxes);
        sc.coarse_first = up.coarse_first.upload(flat_itf.coarse_first);
        sc.fine_first = up.fine_first.upload(flat_itf.fine_first);
        sc.face_count = static_cast<int>(flat_itf.faces.size());
        sc.piece_count = static_cast<int>(flat_itf.pieces.size());
        sc.polygon_count = static_cast<int>(flat_itf.polygons.size());
        sc.vertex_count = static_cast<int>(flat_itf.vertices.size());
        sc.column_count = columns;
        sc.words = (sc.face_count + 31) / 32;
        sc.c = c;
        const Numerics& num = numerics();
        sc.channel_pad = num.channel_pad;
        sc.count_tie = num.strata_count_tie;
        sc.entry_settle = num.entry_settle;
        dev.wait();
        tm.upload = ms_since(t0);

        t0 = Clock::now();
        Array<int> meet_first(dev), meet_face(dev);
        std::vector<int> meets(static_cast<std::size_t>(columns) + 1);
        {
            Array<unsigned int> behind(dev), masks(dev);
            behind.make(static_cast<std::size_t>(sc.face_count) * static_cast<std::size_t>(sc.words));
            Array<int> face_counts(dev);
            const std::size_t n = static_cast<std::size_t>(columns) + 1;
            masks.make(static_cast<std::size_t>(columns) * 2 * static_cast<std::size_t>(sc.words));
            face_counts.make(n);
            check(cudaMemsetAsync(face_counts.get(), 0, n * sizeof(int), dev.stream), "the counts emptied");
            mark_faces(sc, static_cast<int>(flat_itf.senders.size()), behind.get(), masks.get(), face_counts.get(),
                       dev.stream);
            sc.meet_first = meet_first.make(n);
            running_sums(face_counts.get(), sc.meet_first, columns + 1, dev.stream);
            download(dev, meets.data(), sc.meet_first, n);
            dev.wait();
            sc.meet_face = meet_face.make(static_cast<std::size_t>(meets.back()));
            list_faces(sc, masks.get(), dev.stream);
            dev.wait();
        }
        tm.reach = ms_since(t0);

        // The batches' buffers.
        Array<Node> nodes(dev);
        Array<Leaf> leaves(dev);
        Array<int> at(dev), at_alt(dev);
        Array<Slot> slots(dev);
        Array<ColumnSums> sums(dev);
        Array<Real> classes(dev);
        Array<Counters> counters(dev);
        Array<unsigned long long> keys(dev), keys_alt(dev);
        Array<char> scratch(dev);
        Batch b{};
        b.nodes = nodes.make(2 * static_cast<std::size_t>(NODE_ROOM));
        b.leaves = leaves.make(LEAF_ROOM);
        b.slots = slots.make(SLOT_ROOM);
        b.classes = classes.make(static_cast<std::size_t>(CLASS_ROOM) * 4);
        b.count = counters.make(1);
        b.node_room = 2 * NODE_ROOM;
        b.leaf_room = LEAF_ROOM;
        b.slot_mask = SLOT_ROOM - 1;
        b.sums = sums.make(static_cast<std::size_t>(columns));
        keys.make(ENTRY_ROOM);
        keys_alt.make(ENTRY_ROOM);
        at.make(ENTRY_ROOM);
        at_alt.make(ENTRY_ROOM);
        const std::size_t scratch_bytes = sort_bytes(ENTRY_ROOM);
        scratch.make(scratch_bytes);

        held->by_entry.make(held->entries * BY_ENTRY_REALS);
        check(cudaMemsetAsync(held->by_entry.get(), 0, held->entries * BY_ENTRY_REALS * sizeof(Real), dev.stream),
              "the table's numbers by entry emptied");

        t0 = Clock::now();
        held->structure = std::make_unique<const SurfaceStructure>(pipeline(), sc, rays, dev.stream);
        const SurfaceStructure& structure = *held->structure;
        held->surfaces = {sc, column_entry.get(), structure.handle(), structure.surface()};
        held->surfaces.scene.meet_first = held->surfaces.scene.meet_face = nullptr;
        tm.structure = ms_since(t0);
        Counters seen{};
        const auto read = [&]() {
            download(dev, &seen, b.count, 1);
            dev.wait();
        };
        std::vector<std::unique_ptr<EntryBlock>> parts;
        int size = FIRST_COLUMNS;
        // By launch of the batch before, the nodes that waited an out-entry.
        std::vector<Real> waited;
        for (int column = 0; column < columns;) {
            size = std::max(1, std::min(size, columns - column));
            // The batch's classes: the faces its out-entries meet, and the sink of each.
            while (size > 1 &&
                   meets[static_cast<std::size_t>(column + size)] - meets[static_cast<std::size_t>(column)] + size >
                       CLASS_ROOM) {
                size /= 2;
            }
            b.column = column;
            b.columns = size;
            b.class_count =
                meets[static_cast<std::size_t>(column + size)] - meets[static_cast<std::size_t>(column)] + size;
            if (b.class_count > CLASS_ROOM) {
                refuse("more faces an out-entry can meet than the kernels hold");
            }
            ++tm.batches;
            t0 = Clock::now();
            check(cudaMemsetAsync(b.count, 0, sizeof(Counters), dev.stream), "the counts emptied");
            first_nodes(sc, b, dev.stream);
            structure.take(sc, b, dev.stream);
            // As many launches as the batch before took, as wide as its nodes were, put on the stream without a wait;
            // what they leave, launch by launch.
            for (const Real w : waited) {
                const int width = static_cast<int>(
                    std::min(w * static_cast<Real>(size) * WIDER + LEAST_WIDTH, static_cast<Real>(NODE_ROOM)));
                next_nodes(b, width, dev.stream);
                structure.divide(width, dev.stream);
            }
            for (;;) {
                next_nodes(b, b.node_room, dev.stream);
                read();
                if (seen.to == seen.from) {
                    break;
                }
                structure.divide(seen.to - seen.from, dev.stream);
            }
            const int most_nodes = *std::max_element(seen.waiting, seen.waiting + LEVELS);
            if (seen.full == 0) {
                waited.clear();
                for (int k = 0; k < seen.launches; ++k) {
                    waited.push_back(static_cast<Real>(seen.waiting[k]) / static_cast<Real>(size));
                }
            }
            tm.nodes += ms_since(t0);
            const int made = std::min(seen.leaves, LEAF_ROOM);
            if (seen.full == 0) {
                t0 = Clock::now();
                clear_sums(b, dev.stream);
                if (made > 0) {
                    structure.land(made, dev.stream);
                }
                read();
                tm.land += ms_since(t0);
            }
            if (seen.full == 0 && seen.used > ENTRY_ROOM) {
                seen.full = FULL_SLOTS;
            }
            if (seen.full != 0) {
                ++tm.outgrown;
                if (size == 1) {
                    refuse("more nodes, fragments or entries an out-entry than the buffers hold");
                }
                size /= 2;
                continue;
            }
            tm.leaves += made;
            t0 = Clock::now();
            if (seen.used > 0) {
                parts.push_back(std::make_unique<EntryBlock>(dev, static_cast<std::size_t>(seen.used)));
                sort_entries(b, seen.used, keys.get(), keys_alt.get(), at.get(), at_alt.get(), scratch.get(),
                             scratch_bytes, column_entry.get(), parts.back()->arrays(), dev.stream);
            }
            finish_columns(sc, b, column_entry.get(), held->arrays(), dev.stream);
            tm.sums += ms_since(t0);
            const Real used = std::max({static_cast<Real>(most_nodes) / NODE_ROOM, static_cast<Real>(made) / LEAF_ROOM,
                                        static_cast<Real>(seen.used) / ENTRY_ROOM, Real(1e-6f)});
            column += size;
            size = static_cast<int>(static_cast<Real>(size) * std::min(Real(4.0f), FILL / used));
        }

        t0 = Clock::now();
        // The largest buffers given back before the parts are put together.
        nodes.release();
        leaves.release();
        slots.release();
        std::size_t total = 0;
        for (const auto& p : parts) {
            total += p->count;
        }
        if (parts.size() == 1) {
            held->values = std::move(parts.front());
        } else {
            held->values = std::make_unique<EntryBlock>(dev, total);
            const Entries to = held->values->arrays();
            std::size_t base = 0;
            for (auto& p : parts) {
                const Entries from = p->arrays();
                const std::size_t n = p->count;
                on_device(dev, to.rows + base, from.rows, n * sizeof(int));
                on_device(dev, to.cols + base, from.cols, n * sizeof(int));
                on_device(dev, to.vals + base, from.vals, n * sizeof(Real));
                on_device(dev, to.moments + 4 * base, from.moments, 4 * n * sizeof(Real));
                base += n;
            }
        }
        dev.wait();
        tm.sums += ms_since(t0);
        held->counts.directions = static_cast<long>(tm.leaves);
        held->counts.values = static_cast<long>(total);
        tm.device_bytes = dev.most;
        tm.total = ms_since(start);
        held->counts.loop_seconds = tm.total / 1000;
        if (times) {
            *times = tm;
        }
        return DeviceTable(std::move(held));
    }

}  // namespace bolt
