// The check of the cells' answers in plain data (unified/answer_batch.hpp) against their callbacks: a frame of a
// scene is run as read_scene runs it (the frame, then the read's picture) with a tap on the formula cells' answers
// that records a sample of the real calls (the line, the answer, the receiver's calls); then each cell's tables are
// made and every recorded line is answered by the host reference and, where the build has it, by the device. It
// prints the coverage (lines DONE, the reasons of HOST), the mismatches against the callback and the times.
// BOLT_ANSWER_PIECES=1 also checks the intermediate law inputs against the original event for each recorded handle.
// Environment: BOLT_ANSWER_CHECK_STRIDE (record every n-th call, default 7), BOLT_ANSWER_CHECK_CAP (at most this many
// records, default 2000000), BOLT_ANSWER_CHECK_DEVICE=0 (skip the device). Exit 0: no mismatch of the host
// reference and none of the device; 1: a mismatch; 3: nothing recorded.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/unified/answer_batch.hpp"
#include "bolt/unified/answer_kernel.hpp"
#include "bolt/unified/answer_tap.hpp"

#include "../../common/read_frame.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;
using namespace bolt::setup;

namespace {

    using Clock = std::chrono::steady_clock;

    struct Call {
        bool add = true;
        Unknown unknown;
        Colour weight{};
    };

    struct Record {
        const void* id = nullptr;
        bool charts_ready = false;
        int phase = 0;  // 0 the frame (its stages: the kept relation, ...), 1 the read's picture
        Line line;
        Answer answer;
        std::vector<Call> calls;
    };

    class LogRow : public Receiver {
    public:
        LogRow(Receiver* inner, std::vector<Call>* calls) : inner_(inner), calls_(calls) {}
        bool projected = false;
        bool project(int chart, Vec3 x, Vec3 away, Colour weight, std::span<const WideTerm> terms) override {
            projected = inner_ && inner_->project(chart, x, away, weight, terms);
            return projected;
        }
        void add(const Unknown& u, Colour w) override {
            calls_->push_back({true, u, w});
            if (inner_ != nullptr) {
                inner_->add(u, w);
            }
        }
        void add_incident(const Unknown& u, Colour w) override {
            calls_->push_back({false, u, w});
            if (inner_ != nullptr) {
                inner_->add_incident(u, w);
            }
        }

    private:
        Receiver* inner_;
        std::vector<Call>* calls_;
    };

    class NullRow : public Receiver {
    public:
        void add(const Unknown&, Colour) override {}
    };

    class Tap : public AnswerTap {
    public:
        Tap(long stride, long cap) : stride_(stride), cap_(cap) {}
        Answer call(const void* id, bool expressed, bool charts_ready, const Line& line, Receiver& row,
                    const std::function<Answer(const Line&, Receiver&)>& answer) override {
            const long n = count_.fetch_add(1, std::memory_order_relaxed);
            if (!expressed || n % stride_ != 0 || taken_.load(std::memory_order_relaxed) >= cap_) {
                return answer(line, row);
            }
            Record r;
            r.id = id;
            r.charts_ready = charts_ready;
            r.phase = phase.load(std::memory_order_relaxed);
            r.line = line;
            LogRow log(&row, &r.calls);
            r.answer = answer(line, log);
            // A receiver that consumed the projected law did not request
            // explicit rows. Preserve the real read and exclude that call.
            if (log.projected) {
                ++projected;
                return r.answer;
            }
            const Answer out = r.answer;
            {
                std::lock_guard<std::mutex> guard(lock_);
                if (static_cast<long>(records.size()) < cap_) {
                    records.push_back(std::move(r));
                    taken_.store(static_cast<long>(records.size()), std::memory_order_relaxed);
                }
            }
            return out;
        }
        std::atomic<long> projected{0};
        std::atomic<int> phase{0};
        std::vector<Record> records;
        std::map<const AnswerSurfaceTables*, SurfaceReference> references;
        void surface_reference(const AnswerSurfaceTables* t, SurfaceReference f) override {
            std::lock_guard<std::mutex> guard(lock_);
            references[t] = std::move(f);
        }
        long calls() const { return count_.load(); }

    private:
        long stride_, cap_;
        std::atomic<long> count_{0}, taken_{0};
        std::mutex lock_;
    };

    bool same_real(Real a, Real b) {
        return std::memcmp(&a, &b, sizeof(Real)) == 0;
    }
    bool same_vec(Vec3 a, Vec3 b) {
        return same_real(a.x, b.x) && same_real(a.y, b.y) && same_real(a.z, b.z);
    }

    // Check the intermediate event too. These lines are still HOST LAW until a law consumes them.
    bool same_surface(const Answer& event, const AnswerSurfaceInputs& s, AnswerBatchOut& out, int i) {
        const auto a = answer_kernel::load_surface(out.surface.view(), i);
        const auto& w = event.handle.word;
        return w[0] == out.word0[i] && w[1] == out.word1[i] && w[2] == out.word2[i] && w[3] == out.word3[i] &&
               event.handle.lines == out.handle_lines[i] && event.visibility.side == out.side[i] &&
               event.visibility.key == static_cast<std::uint64_t>(out.key[i]) &&
               same_real(event.distance, out.distance[i]) &&
               same_vec(event.point, {out.point_x[i], out.point_y[i], out.point_z[i]}) && same_vec(s.point, a.point) &&
               same_vec(s.along, a.along) && same_vec(s.rho, a.rho) && same_vec(s.law.m, a.law.m) &&
               same_vec(s.law.t1, a.law.t1) && same_vec(s.law.t2, a.law.t2) && same_real(s.cover, a.cover) &&
               same_real(s.coat_factor, a.coat_factor) && same_real(s.coat_roughness, a.coat_roughness) &&
               s.shaded == a.shaded;
    }

    // The fields of the two answers that differ (empty: bit for bit the same).
    std::string differ(const Answer& a, const std::vector<Call>& ca, const Answer& b, const std::vector<Call>& cb) {
        std::string d;
        const auto note = [&](bool same, const char* what) {
            if (!same) {
                d += d.empty() ? "" : ",";
                d += what;
            }
        };
        note(a.kind == b.kind, "kind");
        note(same_real(a.distance, b.distance), "distance");
        note(a.face == b.face, "face");
        note(same_real(a.st.x, b.st.x) && same_real(a.st.y, b.st.y), "st");
        note(same_vec(a.point, b.point), "point");
        note(same_vec(a.direction, b.direction), "direction");
        note(same_vec(a.weight, b.weight), "weight");
        note(a.handle.word == b.handle.word, "handle");
        note(a.handle.lines == b.handle.lines && a.handle.collision == b.handle.collision &&
                 same_real(a.handle.carried, b.handle.carried) && a.handle.narrow == b.handle.narrow &&
                 same_real(a.handle.shift.x, b.handle.shift.x) && same_real(a.handle.shift.y, b.handle.shift.y) &&
                 a.handle.lattice == b.handle.lattice,
             "handle_fields");
        note(a.lines == b.lines, "lines");
        note(a.value.has_value() == b.value.has_value() && (!a.value || same_vec(*a.value, *b.value)), "value");
        note(same_vec(a.visibility.point, b.visibility.point) &&
                 same_vec(a.visibility.geometric_normal, b.visibility.geometric_normal) &&
                 same_vec(a.visibility.shading_normal, b.visibility.shading_normal) &&
                 a.visibility.side == b.visibility.side && a.visibility.key == b.visibility.key,
             "visibility");
        note(a.flight_chart == b.flight_chart && a.flight_diffuse_row == b.flight_diffuse_row &&
                 a.flight_directional_row == b.flight_directional_row && a.repeatable_event == b.repeatable_event,
             "flight");
        note(a.segment_row_items == b.segment_row_items, "segment_row_items");
        note(same_vec(a.radiance, b.radiance) && same_real(a.cosine, b.cosine) && same_real(a.density, b.density),
             "emit");
        note(same_vec(a.unresolved, b.unresolved), "unresolved");
        note(a.fine.passes == b.fine.passes && a.fine.blocked == b.fine.blocked, "fine");
        bool calls = ca.size() == cb.size();
        bool unknowns = calls;
        for (std::size_t k = 0; calls && k < ca.size(); ++k) {
            const bool u = ca[k].add == cb[k].add && ca[k].unknown.set == cb[k].unknown.set &&
                           ca[k].unknown.index == cb[k].unknown.index;
            unknowns = unknowns && u;
            calls = u && same_vec(ca[k].weight, cb[k].weight);
        }
        note(unknowns, "row_unknowns");
        note(calls || !unknowns, "row_weights");
        return d;
    }

    struct Tally {
        long records = 0, done = 0, mismatch = 0, device_mismatch = 0, device_vs_host = 0;
        long host_by[6] = {0, 0, 0, 0, 0, 0};
        double callback_all = 0.0, callback_done = 0.0, host_ref = 0.0, device = 0.0;
    };

    long env_long(const char* name, long fallback) {
        const char* v = std::getenv(name);
        return v != nullptr && *v != '\0' ? std::strtol(v, nullptr, 10) : fallback;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    Arguments taken;
    if (!take_arguments(argc, argv, {"SCENE WIDTH HEIGHT [key=value ...]", 3, key_names()}, &taken)) {
        return 2;
    }
    const ReadKeys rk = make_read_keys(taken.keys);
    if (taken.positional.size() != 3 || !check_read_keys(rk, stderr, argv[0], "SCENE WIDTH HEIGHT")) {
        return 2;
    }
    const std::string name = taken.positional[0];
    const int width = std::atoi(taken.positional[1].c_str()), height = std::atoi(taken.positional[2].c_str());
    const long stride = std::max(1L, env_long("BOLT_ANSWER_CHECK_STRIDE", 7));
    const long cap = std::max(1L, env_long("BOLT_ANSWER_CHECK_CAP", 2000000));
    const bool want_device = env_long("BOLT_ANSWER_CHECK_DEVICE", 1) != 0;

    Tap tap(stride, cap);
    set_answer_tap(&tap);
    ReadFrame rf;
    build_read_frame(rf, name, width, height, rk);
    const Carrier& carrier = rf.carrier();
    tap.phase.store(1);
    const auto read_start = std::chrono::steady_clock::now();
    if (rk.word("read") == "lookup") {
        const ReadInputs inputs = make_read_inputs(rf, rk, true);
        const ReadOptions options = make_read_options(rf, rk);
        Reader reader(carrier, inputs, options);
        reader.build_gather(rf.camera);
        (void)lookup_render(reader, carrier, rf.camera, static_cast<int>(rk.key("lat")), 1,
                            rk.word("cammap") == "lines" ? PencilMode::LINES : PencilMode::RASTER);
    }
    const auto read_end = std::chrono::steady_clock::now();
    if (env_long("BOLT_STAGE_TIMES", 0) && rf.frame) {
        for (const auto& cost : rf.frame->costs) {
            if (cost.name == "kept relation")
                std::printf("STAGE_TIMES kept_s=%.6f read_s=%.6f\n", double(cost.seconds),
                            std::chrono::duration<double>(read_end - read_start).count());
        }
    }
    std::printf("ANSWER_CHECK projected_excluded %ld\n", tap.projected.load());
    std::printf("ANSWER_CHECK calls %ld recorded %zu (every %ld-th call of a cell with its field form, cap %ld)\n",
                tap.calls(), tap.records.size(), stride, cap);
    if (tap.records.empty()) {
        set_answer_tap(nullptr);
        return 3;
    }

    // The cells' tables, by id.
    std::map<const void*, int> cell_of;
    std::map<const void*, std::shared_ptr<const AnswerTables>> tables;
    for (int c = 0; c < carrier.count(); ++c) {
        const UnifiedCell& cell = carrier.cell(c);
        if (!cell.rays.tables) {
            continue;
        }
        std::shared_ptr<const AnswerTables> t = cell.rays.tables();
        if (t && t->id != nullptr) {
            cell_of[t->id] = c;
            tables[t->id] = t;
        }
    }
    set_answer_tap(nullptr);
    std::map<std::pair<const void*, bool>, std::vector<const Record*>> by_cell;
    for (const Record& r : tap.records) {
        by_cell[{r.id, r.charts_ready}].push_back(&r);
    }

    const bool device_built = answer_device_built();
    std::printf("ANSWER_CHECK device %s\n", !want_device   ? "skipped"
                                            : device_built ? "built (BOLT_WITH_CUDA_ANSWER)"
                                                           : "not built");
    Tally all[2];
    long surfaces[2]{}, shaded[2]{}, surface_mismatch[2]{}, device_surface_mismatch[2]{};
    int shown = 0, device_shown = 0;
    std::string device_error;
    for (const auto& [group, list] : by_cell) {
        const auto [id, charts_ready] = group;
        const auto t = tables.find(id);
        if (t == tables.end()) {
            std::printf("ANSWER_CHECK cell ? : %zu records of a cell with no tables\n", list.size());
            continue;
        }
        const int cell = cell_of[id];
        const UnifiedCell& uc = carrier.cell(cell);
        // The frame can query the cell before BEFORE_SOLVE assigns charts.
        // Reconstruct the initial table state independently of the recorded answers.
        auto snapshot = t->second;
        if (!charts_ready) {
            auto initial = std::make_shared<AnswerTables>(*snapshot);
            for (auto& patch : initial->patches)
                patch.chart = -1;
            snapshot = std::move(initial);
        }
        const auto reference = tap.references.find(snapshot->surface.get());
        std::string error;
        const auto up = want_device && device_built ? answer_tables_upload(*snapshot, &error) : nullptr;
        for (int phase = 0; phase < 2; ++phase) {
            std::vector<const Record*> rs;
            for (const Record* r : list) {
                if (r->phase == phase) {
                    rs.push_back(r);
                }
            }
            if (rs.empty()) {
                continue;
            }
            const int n = static_cast<int>(rs.size());
            AnswerBatchIn in;
            in.resize(n);
            for (int i = 0; i < n; ++i) {
                in.set(i, rs[static_cast<std::size_t>(i)]->line);
            }
            Tally tl;
            tl.records = n;
            AnswerBatchOut host;
            auto t0 = Clock::now();
            answer_batch(*snapshot, in, &host);
            tl.host_ref = std::chrono::duration<double>(Clock::now() - t0).count();
            // The callback again, on the same lines (no tap): all of them, then the DONE ones.
            NullRow null_row;
            t0 = Clock::now();
            for (const Record* r : rs) {
                (void)uc.rays.answer(r->line, null_row);
            }
            tl.callback_all = std::chrono::duration<double>(Clock::now() - t0).count();
            t0 = Clock::now();
            for (int i = 0; i < n; ++i) {
                if (host.status[static_cast<std::size_t>(i)] == static_cast<std::uint8_t>(AnswerStatus::DONE)) {
                    (void)uc.rays.answer(rs[static_cast<std::size_t>(i)]->line, null_row);
                }
            }
            tl.callback_done = std::chrono::duration<double>(Clock::now() - t0).count();

            AnswerBatchOut dev;
            bool device_ran = false;
            if (want_device && device_built) {
                if (up) {
                    t0 = Clock::now();
                    device_ran = answer_batch(*up, in, &dev, &error);
                    tl.device = std::chrono::duration<double>(Clock::now() - t0).count();
                }
                if (!device_ran && device_error.empty()) {
                    device_error = error.empty() ? "upload or batch failed" : error;
                }
            }
            for (int i = 0; i < n; ++i) {
                const std::size_t k = static_cast<std::size_t>(i);
                const Record& r = *rs[k];
                if (!host.surface.patch.empty()) {
                    const int patch = host.surface.patch[k];
                    bool device_differs = device_ran && dev.surface.patch[k] != patch;
                    if (patch >= 0) {
                        ++surfaces[phase];
                        shaded[phase] += host.surface.shaded[k];
                        const bool valid = reference != tap.references.end() && r.answer.kind == Answer::Kind::EVENT &&
                                           !r.answer.handle.collision;
                        const auto s = valid ? reference->second(r.answer.handle) : AnswerSurfaceInputs{};
                        if (!valid || !same_surface(r.answer, s, host, i)) {
                            ++surface_mismatch[phase];
                            ++tl.mismatch;
                            if (shown++ < 12) {
                                std::printf("ANSWER_CHECK host surface mismatch cell %d phase %d record %d patch %d\n",
                                            cell, phase, i, patch);
                            }
                        }
                        device_differs |= device_ran && (!valid || !same_surface(r.answer, s, dev, i));
                    }
                    if (device_differs) {
                        ++device_surface_mismatch[phase];
                        ++tl.device_mismatch;
                        if (device_shown++ < 12) {
                            std::printf("ANSWER_CHECK device surface mismatch cell %d phase %d record %d patch %d\n",
                                        cell, phase, i, patch);
                        }
                    }
                }
                if (host.status[k] != static_cast<std::uint8_t>(AnswerStatus::DONE)) {
                    tl.host_by[host.kind[k] < 6 ? host.kind[k] : 0] += 1;
                } else {
                    ++tl.done;
                    std::vector<Call> calls;
                    LogRow log(nullptr, &calls);
                    const Answer a = host.answer(i, r.line, log);
                    const std::string d = differ(r.answer, r.calls, a, calls);
                    if (!d.empty()) {
                        ++tl.mismatch;
                        if (shown++ < 12) {
                            std::printf("ANSWER_CHECK host mismatch cell %d phase %d start %d carries %d: %s\n", cell,
                                        phase, static_cast<int>(r.line.start), static_cast<int>(r.line.carries),
                                        d.c_str());
                            std::printf("    callback kind %d distance %.9g face %d lines %d items %zu | batch kind %d "
                                        "distance %.9g face %d lines %d items %zu | line face %d origin %.9g %.9g %.9g "
                                        "dir %.9g %.9g %.9g\n",
                                        static_cast<int>(r.answer.kind), double(r.answer.distance), r.answer.face,
                                        r.answer.lines, r.calls.size(), static_cast<int>(a.kind), double(a.distance),
                                        a.face, a.lines, calls.size(), r.line.face, double(r.line.origin.x),
                                        double(r.line.origin.y), double(r.line.origin.z), double(r.line.direction.x),
                                        double(r.line.direction.y), double(r.line.direction.z));
                            for (std::size_t q = 0; q < calls.size() && q < r.calls.size(); ++q) {
                                std::printf("    call %zu: %d %d/%d %d %.9g | %d %d/%d %d %.9g\n", q,
                                            int(r.calls[q].add), int(r.calls[q].unknown.set.kind),
                                            r.calls[q].unknown.set.index, r.calls[q].unknown.index,
                                            double(r.calls[q].weight.x), int(calls[q].add),
                                            int(calls[q].unknown.set.kind), calls[q].unknown.set.index,
                                            calls[q].unknown.index, double(calls[q].weight.x));
                            }
                        }
                    }
                }
                if (device_ran) {
                    if (dev.status[k] != host.status[k]) {
                        ++tl.device_vs_host;
                    }
                    if (dev.status[k] == static_cast<std::uint8_t>(AnswerStatus::DONE)) {
                        std::vector<Call> calls;
                        LogRow log(nullptr, &calls);
                        const Answer a = dev.answer(i, r.line, log);
                        const std::string d = differ(r.answer, r.calls, a, calls);
                        if (!d.empty()) {
                            ++tl.device_mismatch;
                            if (device_shown++ < 12) {
                                std::printf("ANSWER_CHECK device mismatch cell %d phase %d start %d carries %d: %s\n",
                                            cell, phase, static_cast<int>(r.line.start),
                                            static_cast<int>(r.line.carries), d.c_str());
                            }
                        }
                    }
                }
            }
            std::printf(
                "ANSWER_CHECK cell %d phase %s records %ld done %ld (%.1f%%) host cell %ld piece %ld medium %ld "
                "on_face %ld law %ld beam %ld mismatch %ld device_mismatch %ld device_status_differs %ld "
                "callback %.4f s callback_on_done %.4f s (%.1f%% of the time) host_ref %.4f s device %.4f s\n",
                cell, phase == 0 ? "frame" : "read", tl.records, tl.done,
                100.0 * static_cast<double>(tl.done) / static_cast<double>(tl.records), tl.host_by[0], tl.host_by[1],
                tl.host_by[2], tl.host_by[3], tl.host_by[4], tl.host_by[5], tl.mismatch, tl.device_mismatch,
                tl.device_vs_host, tl.callback_all, tl.callback_done,
                tl.callback_all > 0.0 ? 100.0 * tl.callback_done / tl.callback_all : 0.0, tl.host_ref, tl.device);
            Tally& s = all[phase];
            s.records += tl.records;
            s.done += tl.done;
            s.mismatch += tl.mismatch;
            s.device_mismatch += tl.device_mismatch;
            s.device_vs_host += tl.device_vs_host;
            for (int k = 0; k < 6; ++k) {
                s.host_by[k] += tl.host_by[k];
            }
            s.callback_all += tl.callback_all;
            s.callback_done += tl.callback_done;
            s.host_ref += tl.host_ref;
            s.device += tl.device;
        }
    }
    if (!device_error.empty()) {
        std::printf("ANSWER_CHECK device error: %s\n", device_error.c_str());
    }
    long mismatches = 0;
    for (int phase = 0; phase < 2; ++phase) {
        const Tally& s = all[phase];
        if (!tap.references.empty()) {
            std::printf("ANSWER_CHECK surface %s records %ld shaded %ld mismatch %ld device_mismatch %ld\n",
                        phase == 0 ? "frame" : "read", surfaces[phase], shaded[phase], surface_mismatch[phase],
                        device_surface_mismatch[phase]);
        }
        mismatches += s.mismatch + s.device_mismatch;
        std::printf(
            "ANSWER_CHECK TOTAL %s records %ld done %ld (%.1f%% of the calls) host cell %ld piece %ld medium %ld "
            "on_face %ld law %ld beam %ld mismatch %ld device_mismatch %ld device_status_differs %ld "
            "callback %.4f s on_done %.4f s (%.1f%% of the time) host_ref %.4f s device %.4f s\n",
            phase == 0 ? "frame" : "read", s.records, s.done,
            s.records > 0 ? 100.0 * static_cast<double>(s.done) / static_cast<double>(s.records) : 0.0, s.host_by[0],
            s.host_by[1], s.host_by[2], s.host_by[3], s.host_by[4], s.host_by[5], s.mismatch, s.device_mismatch,
            s.device_vs_host, s.callback_all, s.callback_done,
            s.callback_all > 0.0 ? 100.0 * s.callback_done / s.callback_all : 0.0, s.host_ref, s.device);
    }
    std::printf("ANSWER_CHECK %s\n", mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    return run_program(program_main, argc, argv);
}
