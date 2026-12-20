#include "batch.hpp"
#include "backend/channels/device.hpp"
#include "backend/lamp/follow.hpp"
#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace bolt {
    namespace {
        template <typename T> int count(const std::vector<T>& v) {
            if (v.size() > INT32_MAX)
                throw std::overflow_error("GPU_KEPT index overflow");
            return static_cast<int>(v.size());
        }

        struct Mesh : TraceReceiver {
            kept_gpu::Storage& s;
            std::vector<std::vector<int>> by_face;
            explicit Mesh(kept_gpu::Storage& storage, int faces) : s(storage), by_face(faces) {}
            void piece(const TracePiece& p) override {
                if (p.face >= 0)
                    by_face.at(p.face).push_back(count(s.pieces) - s.cells.back().piece);
                s.pieces.push_back(p);
            }
            void node(const TraceNode& n) override { s.nodes.push_back(n); }
            void member(int i) override { s.members.push_back(i); }
        };
    }  // namespace

    // Read the already-built lists and twins, including their original order.
    struct KeptChannelView {
        static void pack(const Channels& channels, kept_gpu::Storage& s) {
            auto flat = [&](std::pair<int, int> f) { return s.cells.at(f.first).face + f.second; };
            s.bundles.resize(channels.kind_.size());
            s.listed.reserve(channels.faces_.size());
            for (std::size_t i = 0; i < s.bundles.size(); ++i) {
                auto& b = s.bundles[i];
                if (channels.kind_[i] == Channels::Kind::SHARED) {
                    b.twin = flat(channels.twin_[i]);
                } else {
                    // Channels::next uses every non-twin's list, including
                    // PRUNED bundles. Only the reader needs unpruned ties.
                    b.first = count(s.listed);
                    for (auto k = channels.first_[i]; k < channels.first_[i + 1]; ++k)
                        s.listed.push_back(flat(channels.faces_[k]));
                    b.end = count(s.listed);
                }
            }
        }
    };
}  // namespace bolt

namespace bolt::kept_gpu {
    Context::Context(const Carrier& carrier, const Channels& channels, bool channels_only) {
        if (channels_only && (channels_device_ = channels.device_channels())) {
            channels_device_->validate();
            device.reset(borrow_channels(channels_device_->view));
            std::printf("CHANNELS_DEVICE consumer=resident\n");
            return;
        }
        Storage s;
        s.channel_pad = numerics().channel_pad;
        for (int i = 0; i < carrier.count(); ++i) {
            const auto& cell = carrier.cell(i);
            const auto& p = cell.placement;
            const auto& faces = cell.geometry.faces;
            const bool lends = !channels_only && cell.rays.trace_geometry && cell.rays.trace_start;
            s.cells.push_back({p.origin, p.axis[0], p.axis[1], p.axis[2], count(s.faces), 0, count(s.pieces),
                               count(s.nodes), count(s.members), lends, false});
            Mesh mesh(s, count(faces));
            if (lends)
                cell.rays.trace_geometry(mesh);
            if (lends && cell.abilities.has(Ability::FLAT_MIRRORS) && cell.abilities.has(Ability::PASSES_UNCHANGED)) {
                for (int j = 0; j < count(cell.abilities.mirrors); ++j) {
                    const auto key = cell.abilities.mirrors[j].key;
                    if (key < s.pieces.size() - s.cells.back().piece)
                        s.pieces[s.cells.back().piece + key].mirror = j;
                }
            }
            for (int j = 0; j < count(faces); ++j) {
                const auto& f = faces[j];
                int polygon = count(s.polygons), first = count(s.in_face);
                s.polygons.insert(s.polygons.end(), f.polygon.begin(), f.polygon.end());
                s.in_face.insert(s.in_face.end(), mesh.by_face[j].begin(), mesh.by_face[j].end());
                s.faces.push_back({p.to_world(f.origin), p.to_world_direction(f.normal()), f.origin, f.normal(), f.eu,
                                   f.ev, i, j, polygon, count(s.polygons), first, count(s.in_face)});
            }
            s.cells.back().end = count(s.faces);
            s.cells.back().tree = s.cells.back().node != count(s.nodes);
        }
        KeptChannelView::pack(channels, s);
        device.reset(upload(s));
    }

    void Batch::enter(int cell, int face, Vec2 st, Vec3 direction) {
        const auto& p = carrier_.cell(cell).placement;
        queries_.push_back({{}, p.to_local_direction(p.to_world_direction(direction)), st, 0, cell, face});
    }

    void Batch::exit(const lamp_detail::ExitRecord& r) {
        // Re-locate as Channels::next does. A supplied out can differ after a transform round trip.
        const auto& p = r.p;
        channel(p.cell, r.face, r.st, p.point, p.direction, p.key);
    }

    void Batch::channel(int cell, int face, Vec2 st, Vec3 point, Vec3 direction, std::uint64_t key) {
        const int bundle = channels_.bundle(cell, face, st, direction);
        queries_.push_back({point, direction, {}, key, -1, -1, -1, bundle});
    }

    void Batch::leave(int cell, Vec3 point, Vec3 direction, const Handle& h) {
        const auto decode = carrier_.cell(cell).rays.trace_start;
        queries_.push_back({point, direction, {}, 0, cell, -1, decode ? decode(h) : -1});
    }

    void Batch::child(const lamp_detail::Packet& p) {
        const auto& place = carrier_.cell(p.cell).placement;
        leave(p.cell, place.to_local(p.point), place.to_local_direction(p.direction), p.handle);
    }

    void Batch::run(std::vector<Hit>& output) {
        output.resize(queries_.size());
        if (queries_.empty())
            return;
        trace(context_->device.get(), queries_.data(), output.data(), count(queries_));
        ++context_->batches;
        context_->submitted += count(queries_);
        queries_.clear();
    }

    void Context::add(const Work& w) {
        work_.channels += w.channels;
        work_.landings += w.landings;
        work_.enters += w.enters;
        work_.departures += w.departures;
        work_.children += w.children;
        work_.passes += w.passes;
        work_.surfaces += w.surfaces;
        work_.absorbed += w.absorbed;
        work_.mirrors += w.mirrors;
        work_.home_steps += w.home_steps;
    }

    void Context::report(long long total) const {
        const auto& w = work_;
        const auto covered = w.channels + w.landings + w.enters + w.departures + w.children;
        std::printf("GPU_KEPT dispatches=%lld total=%lld fraction=%.9f exit=%lld landing=%lld enter=%lld "
                    "departure=%lld child=%lld passes=%lld surfaces=%lld absorbed=%lld mirrors=%lld home_steps=%lld "
                    "batches=%lld queries=%lld\n",
                    covered, total, total ? double(covered) / total : 0., w.channels, w.landings, w.enters,
                    w.departures, w.children, w.passes, w.surfaces, w.absorbed, w.mirrors, w.home_steps, batches.load(),
                    submitted.load());
    }

    void compare(const EntryRelation& a, const EntryRelation& b) {
        // G is gathered in increasing target order. Compare over the union so a
        // missing entry is charged its full weight, even when row starts shift.
        long long different = 0, structure = 0;
        double delta = 0, norm = 0, worst = 0;
        const bool shape = a.entries == b.entries && a.unknowns == b.unknowns;
        for (int r = 0; r < std::max(a.unknowns, b.unknowns); ++r) {
            int i = r < a.unknowns ? a.row_start[r] : 0, m = r < a.unknowns ? a.row_start[r + 1] : 0;
            int j = r < b.unknowns ? b.row_start[r] : 0, n = r < b.unknowns ? b.row_start[r + 1] : 0;
            bool ids = r >= std::min(a.unknowns, b.unknowns), values = false;
            while (i < m || j < n) {
                const int x = i < m ? a.row_out[i] : INT32_MAX;
                const int y = j < n ? b.row_out[j] : INT32_MAX;
                ids |= x != y;
                const Colour u = x <= y ? a.row_weight[i++] : Colour{};
                const Colour v = y <= x ? b.row_weight[j++] : Colour{};
                for (int k = 0; k < 3; ++k) {
                    double d = std::abs(double(u[k]) - double(v[k]));
                    if (!std::isfinite(d))
                        d = std::numeric_limits<double>::infinity();
                    values |= d != 0;
                    delta += d;
                    norm += std::abs(double(v[k]));
                    worst = std::max(worst, d);
                }
            }
            different += ids || values;
            structure += ids;
        }
        const bool csr = shape && !structure && a.col_start == b.col_start && a.col_in == b.col_in;
        const auto same = [](const std::vector<Colour>& u, const std::vector<Colour>& v) {
            return u.size() == v.size() && std::equal(u.begin(), u.end(), v.begin(), [](Colour x, Colour y) {
                       return x.x == y.x && x.y == y.y && x.z == y.z;
                   });
        };
        const bool aux = same(a.col_weight, b.col_weight) && same(a.kept, b.kept) && same(a.lost, b.lost) &&
                         a.exit_scale == b.exit_scale && a.by_lines == b.by_lines && a.cross_start == b.cross_start &&
                         a.cross_entry == b.cross_entry && same(a.cross_weight, b.cross_weight) &&
                         a.inc_start == b.inc_start && a.inc_in == b.inc_in && same(a.inc_weight, b.inc_weight) &&
                         a.made.dispatched == b.made.dispatched;
        std::printf("GPU_KEPT_CHECK G rows=%d nnz=%zu cpu_nnz=%zu structure=%s structural_rows=%lld "
                    "differing_rows=%lld max_abs=%.9g relL1=%.9g auxiliary=%s\n",
                    a.unknowns, a.row_out.size(), b.row_out.size(), csr ? "same" : "different", structure, different,
                    worst, norm > 0 ? delta / norm : delta, aux ? "same" : "different");
    }
}  // namespace bolt::kept_gpu
