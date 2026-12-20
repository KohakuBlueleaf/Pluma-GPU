#include "lamp_device.hpp"

#include <algorithm>
#include <parallel/algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "src/kept/maps/maps.hpp"
#ifdef BOLT_READ2_CUDA
#include <cuda_runtime.h>
#endif

namespace bolt::lamp_device {

    using namespace bolt::read2;

    namespace {
#include "src/kept/maps/active.inc"
#include "src/kept/maps/crossings.inc"

        std::atomic<std::size_t> peak{0};
        std::mutex registry_lock;
        std::vector<std::shared_ptr<const ResidentMap>> registry;

        // The bytes the registry holds on the card (the lock is held).
        std::size_t registry_bytes() {
            std::size_t total = 0;
            std::set<const void*> tables;
            for (const auto& r : registry) {
                if (r->table && tables.insert(r->table.get()).second) {
                    total += r->table->bytes;
                }
                for (const ViewResident& v : r->views) {
                    total += v.bytes;
                }
            }
            return total;
        }
    }  // namespace

    bool enabled() {
#ifdef BOLT_READ2_CUDA
        const char* value = std::getenv("BOLT_LAMP_DEVICE");
        return value && std::strcmp(value, "1") == 0;
#else
        return false;
#endif
    }

    std::size_t peak_bytes() {
        return peak.load();
    }

    bool host_maps() {
        const char* value = std::getenv("BOLT_LAMP_DEVICE_HOST_MAPS");
        return !(value && std::strcmp(value, "0") == 0);
    }

    std::size_t budget_bytes() {
        const char* value = std::getenv("BOLT_LAMP_DEVICE_MB");
        const long mb = value ? std::atol(value) : 1024;
        return static_cast<std::size_t>(mb > 0 ? mb : 1024) << 20;
    }

    void refuse(const std::string& what, const std::string& why) {
        static std::mutex lock;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> guard(lock);
        if (said.insert(what + "|" + why).second) {
            std::printf("LAMP_DEVICE_REFUSED %s: %s\n", what.c_str(), why.c_str());
            std::fflush(stdout);
        }
    }

    void notice(const std::string& what, const std::string& text) {
        static std::mutex lock;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> guard(lock);
        if (said.insert(what + "|" + text).second) {
            std::printf("LAMP_DEVICE_NOTICE %s: %s\n", what.c_str(), text.c_str());
            std::fflush(stdout);
        }
    }

    std::vector<std::shared_ptr<const ResidentMap>> resident_maps() {
        std::lock_guard<std::mutex> guard(registry_lock);
        return registry;
    }

    void release_resident_maps() {
        std::lock_guard<std::mutex> guard(registry_lock);
        registry.clear();
#ifdef BOLT_READ2_CUDA
        release_pool();
#endif
    }

    namespace {
        // The lent triangles of the carrier in the order of its cells and their lent triangles (the host's Raster::prepare), carried to the
        // world cell by cell by the threads; the table of their numbers (what the host's maps carry) only when `need_index`.
        void prepare_triangles(const Carrier& carrier, bool faces, bool need_index, std::vector<Flat>* flat_out,
                               std::vector<int>* unlent_out, decltype(PencilMap::triangle_index)* index_out,
                               std::future<void>* later = nullptr) {
            const auto t_start = std::chrono::steady_clock::now();
            std::vector<Flat>& flat = *flat_out;
            std::vector<std::size_t> first(static_cast<std::size_t>(carrier.count()) + 1, 0);
            for (int c = 0; c < carrier.count(); ++c) {
                const auto& cell = carrier.cell(c);
                if (faces ? meets_at_face(cell) : holds_unlent_content(cell)) {
                    unlent_out->push_back(c);
                }
                const bool lent = lends_triangles(cell) && cell.geometry.has_region() && !(faces && meets_at_face(cell));
                first[static_cast<std::size_t>(c) + 1] =
                    first[static_cast<std::size_t>(c)] + (lent ? cell.abilities.triangles.size() : 0);
            }
            flat.resize(first.back());
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < carrier.count(); ++c) {
                const auto& cell = carrier.cell(c);
                std::size_t at = first[static_cast<std::size_t>(c)];
                if (at == first[static_cast<std::size_t>(c) + 1]) {
                    continue;
                }
                for (const auto& lt : cell.abilities.triangles) {
                    Flat f{c, lt.key, lt.two_sided, lt.cover, lt.cover_varies, {}};
                    for (int k = 0; k < 3; ++k) {
                        f.w[k] = cell.placement.to_world(lt.p[k]);
                    }
                    flat[at++] = f;
                }
            }
            const auto t_index = std::chrono::steady_clock::now();
            if (need_index) {
                auto ids = std::make_shared<std::unordered_map<PencilTriangleId, int, PencilTriangleIdHash>>();
                ids->reserve(flat.size());
                *index_out = ids;
                // Inserted in the order of the buckets the keys fall in (the threads sort them; equal keys keep their order, so the last wins as
                // before). With `later` the insertion is left to a thread that the caller waits for before the table is read.
                const auto fill = [ids, &flat]() {
                    std::vector<std::uint64_t> order(flat.size());
                    const long total = static_cast<long>(flat.size());
#pragma omp parallel for schedule(static)
                    for (long i = 0; i < total; ++i) {
                        const std::size_t at = static_cast<std::size_t>(i);
                        order[at] = (static_cast<std::uint64_t>(ids->bucket({flat[at].cell, flat[at].key})) << 32) |
                                    static_cast<std::uint64_t>(i);
                    }
                    __gnu_parallel::sort(order.begin(), order.end());
                    for (const std::uint64_t o : order) {
                        const std::size_t i = static_cast<std::size_t>(o & 0xffffffffu);
                        (*ids)[{flat[i].cell, flat[i].key}] = static_cast<int>(i);
                    }
                };
                if (later) {
                    // The thread owns copies of the keys: the triangles' vector is moved and freed while it runs.
                    std::vector<std::pair<int, std::uint64_t>> keys(flat.size());
                    for (std::size_t at = 0; at < flat.size(); ++at) {
                        keys[at] = {flat[at].cell, flat[at].key};
                    }
                    *later = std::async(std::launch::async, [ids, keys = std::move(keys)]() {
                        std::vector<std::uint64_t> order(keys.size());
                        for (std::size_t at = 0; at < keys.size(); ++at) {
                            order[at] = (static_cast<std::uint64_t>(ids->bucket({keys[at].first, keys[at].second})) << 32) |
                                        static_cast<std::uint64_t>(at);
                        }
                        std::sort(order.begin(), order.end());
                        for (const std::uint64_t o : order) {
                            const std::size_t i = static_cast<std::size_t>(o & 0xffffffffu);
                            (*ids)[{keys[i].first, keys[i].second}] = static_cast<int>(i);
                        }
                    });
                } else {
                    fill();
                }
            }
            if (std::getenv("BOLT_LAMP_DEVICE_DETAIL")) {
                std::printf("LAMP_DEVICE_TRIANGLES triangles=%zu transform_ms=%.3f index_ms=%.3f\n", flat.size(),
                            std::chrono::duration<double, std::milli>(t_index - t_start).count(),
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_index).count());
            }
        }

        // Whether something looks a lamp map's triangles up by number: a flat mirror's image pencil does (make_images).
        bool has_flat_mirrors(const Carrier& carrier) {
            for (int c = 0; c < carrier.count(); ++c) {
                if (carrier.cell(c).abilities.has(Ability::FLAT_MIRRORS)) {
                    return true;
                }
            }
            return false;
        }
    }  // namespace

    struct Builder::State {
        bool lamp = false, prepared = false;
        std::atomic<bool> first_map{true};
        struct Job {
            Pencil pencil;
            int cell = -1;
            std::size_t source = 0, slot = 0;
        };
        std::vector<Job> jobs;
        std::vector<Flat> flat;
        // The maps' triangle table on the card, made when the first map is kept there; the maps of one builder share it.
        std::mutex table_lock;
        std::shared_ptr<const TriangleTable> table;
        std::vector<int> unlent;
        decltype(PencilMap::triangle_index) index;
        std::shared_ptr<Gpu> gpu;
        long edges = 0, shared = 0;

        void prepare(const Carrier& carrier, bool faces, bool need_index) {
            prepare_triangles(carrier, faces, need_index, &flat, &unlent, &index);
#ifdef BOLT_READ2_CUDA
            upload();
#endif
            prepared = true;
        }

        // The lent triangles to the card, sized from their count (about 340 bytes a triangle: the triangle, its setup for a view, its
        // adjacency, its pairs): refused by name when they do not fit the budget.
        bool make(const Carrier&, const Pencil&, PencilCounts*, PencilMap*, int, std::size_t, Gpu&);

        void upload() {
            if (flat.empty()) {
                return;
            }
            const std::size_t need = flat.size() * 340;
            if (need > budget_bytes()) {
                refuse("light maps", std::to_string(flat.size()) + " lent triangles need " + std::to_string(need >> 20) +
                                         " MB, over the budget of " + std::to_string(budget_bytes() >> 20) + " MB");
                return;
            }
            gpu = gpu_prepare(flat, &edges, &shared);
        }
    };

    std::future<read2::Raster> prepare_lamp(const Carrier& carrier) {
        int threads = 1;
#ifdef _OPENMP
        threads = std::max(1, omp_get_max_threads());
#endif
        CallScope* scope = CallScope::current();
        const bool mirrors = has_flat_mirrors(carrier);
        const bool index = host_maps() || mirrors;
        int device = 0;
#ifdef BOLT_READ2_CUDA
        if (cudaGetDevice(&device) != cudaSuccess) {
            throw std::runtime_error("lamp device: no current CUDA device");
        }
#endif
        return std::async(std::launch::async, [&carrier, threads, index, mirrors, device, scope]() {
#ifdef _OPENMP
            omp_set_num_threads(std::max(1, threads / 3));
#else
            (void)threads;
#endif
#ifdef BOLT_READ2_CUDA
            cudaSetDevice(device);
#else
            (void)device;
#endif
            const auto t0 = std::chrono::steady_clock::now();
            read2::Raster raster;
            raster.lamp = true;
            // A table something reads while the passes run (a flat mirror's image pencil) is made at once; the host's copy of the maps reads it
            // after, so its insertion goes on in a thread the call waits for.
            std::future<void> later;
            prepare_triangles(carrier, true, index, &raster.flat, &raster.unlent, &raster.index, mirrors ? nullptr : &later);
            if (later.valid()) {
                if (scope) {
                    scope->pending.push_back(std::move(later));
                } else {
                    later.wait();
                }
            }
            if (std::getenv("BOLT_LAMP_DEVICE_DETAIL")) {
                std::printf("LAMP_DEVICE_PREPARE triangles=%zu index=%d ms=%.3f\n", raster.flat.size(), int(index),
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            return raster;
        });
    }

    Builder::Builder(bool lamp) : state_(std::make_unique<State>()) {
        state_->lamp = lamp;
    }
    Builder::~Builder() = default;

    void Builder::adopt(read2::Raster& raster) {
        State& s = *state_;
        if (s.prepared || raster.flat.empty()) {
            return;
        }
        s.flat = std::move(raster.flat);
        s.index = std::move(raster.index);
        s.unlent = std::move(raster.unlent);
        raster.flat.clear();
        raster.index = nullptr;
        raster.unlent.clear();
#ifdef BOLT_READ2_CUDA
        const auto t0 = std::chrono::steady_clock::now();
        s.upload();
        if (std::getenv("BOLT_LAMP_DEVICE_DETAIL")) {
            std::printf("LAMP_DEVICE_ADOPT triangles=%zu upload_ms=%.3f\n", s.flat.size(),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
#endif
        s.prepared = true;
    }

    // One map by one worker `gpu`; false: refused, `out` is not to be used. Safe to call from several threads at once on different workers.
    bool Builder::State::make(const Carrier& carrier, const Pencil& pencil, PencilCounts* made, PencilMap* out, int cell_tag,
                              std::size_t source_tag, Gpu& gpu) {
        State& s = *this;
        const bool detail = std::getenv("BOLT_LAMP_DEVICE_DETAIL") != nullptr;
        const auto t_start = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        double prepare_ms = 0, view_ms = 0, faces_ms = 0, unlent_ms = 0, active_ms = 0;
        PencilCounts total;
        if (s.first_map.exchange(false)) {
            total.edges_looked_up = s.edges;
            total.edges_shared = s.shared;
        }
        PencilMap map;
        map.pencil = pencil;
        map.mode = PencilMode::RASTER;
        map.triangle_index = s.index;
        map.unlent_cells = s.unlent;
        auto resident = std::make_shared<ResidentMap>();
        resident->cell = cell_tag;
        resident->pencil = source_tag;
        resident->lamp = s.lamp;
        resident->lattice = pencil;
        resident->unlent_cells = s.unlent;
        const std::size_t budget = budget_bytes();
        std::size_t pending = 0;
        // BOLT_LAMP_DEVICE_HOST_MAPS=0: the maps are the card's alone (the read that follows is on the card too): the host keeps neither the
        // read's hits and cell records nor the triangle table, so a host reader of them would read empty maps. The lamp end's own maps stay
        // whole (its image pencils look them up).
        const char* host_setting = std::getenv("BOLT_LAMP_DEVICE_HOST_MAPS");
        const bool host_maps = !(host_setting && std::strcmp(host_setting, "0") == 0);
        // Cells that hold content and lend nothing are merged into the hits by the host's lines, after the raster: the host keeps the hits and
        // the card's copy of them would be the unmerged ones, so no map is kept on the card for such a scene.
        const bool unlent = !s.unlent.empty();
        if (unlent) {
            refuse("resident light maps",
                   std::to_string(s.unlent.size()) + " cells hold content and lend no triangle (merged by lines on the host)");
        }
        if (!host_maps && !s.lamp) {
            notice("light maps", "the host's copy of the read's maps is not made (BOLT_LAMP_DEVICE_HOST_MAPS=0): they are on the "
                                 "card alone, and a "
                                 "host reader of LIGHT_MAPS would read empty maps");
        }
        const bool host_hits = host_maps || s.lamp || unlent;
        const bool host_cells = host_maps || s.lamp || unlent;
        for (auto& v : pencil.views) {
            const auto t0 = std::chrono::steady_clock::now();
            const int n = v.width * v.height;
            std::vector<char> active(carrier.count());
#pragma omp parallel for schedule(static) if (carrier.count() > 512)
            for (int c = 0; c < carrier.count(); ++c) {
                active[c] = carrier.cell(c).geometry.has_region() && region_meets_view(carrier.cell(c), v);
            }
            map.origin_cell.push_back(v.kind == PencilKind::PERSPECTIVE ? carrier.inside(v.origin) : -1);
            auto& hits = map.hits.emplace_back(n);
            auto& comp = map.component.emplace_back(s.flat.size());
            auto& cells = map.cells.emplace_back();
            cells.init(v.width, v.height);
            const Real round = numerics().pencil_distance_round;
            bool keep = false;
            {
                std::lock_guard<std::mutex> guard(registry_lock);
                keep = !unlent && registry_bytes() + pending + (std::size_t(n) * 100) <= budget;
            }
            const auto t1 = std::chrono::steady_clock::now();
            active_ms += ms(t0, t1);
            ViewOut done;
            std::string why;
#ifdef BOLT_READ2_CUDA
            if (!gpu_view(gpu, View(v), active, round, keep, host_hits, host_cells, budget, hits.data(), comp.data(), &done,
                          &why)) {
                refuse("light maps", why);
                return false;
            }
#else
            (void)round;
            refuse("light maps", "built without CUDA");
            return false;
#endif
            const auto t2 = std::chrono::steady_clock::now();
            view_ms += ms(t1, t2);
            cells.band = std::move(done.bands);
            if (keep) {
                pending += done.resident.bytes;
                resident->views.push_back(std::move(done.resident));
            }
            total.components += done.components;
            total.triangles_submitted += done.submitted;
            total.triangles_set_aside += done.aside;
            total.points_tested += done.tested;
            total.points_covered += done.covered;
            total.lattice_points += n;
            const auto t3 = std::chrono::steady_clock::now();
            if (s.lamp) {
                map.crossing_first.emplace_back();
                map.crossing_list.emplace_back();
                faces_of_view(carrier, v, map.hits.size() - 1, &map, &total);
            }
            const auto t4 = std::chrono::steady_clock::now();
            faces_ms += ms(t3, t4);
            if (!s.unlent.empty()) {
                // Cells that hold content and lend nothing answer by lines, merged by the strict distance tie as the host's raster does.
                const std::size_t w = map.hits.size() - 1;
#pragma omp parallel
                {
                    PencilCounts local;
#pragma omp for schedule(dynamic, 64)
                    for (int p = 0; p < n; ++p) {
                        const int i = p % v.width, j = p / v.width;
                        const Vec3 o = v.start(i, j), d = v.direction(i, j);
                        const int holder = v.kind == PencilKind::PERSPECTIVE ? map.origin_cell[w] : carrier.inside(o);
                        const auto key = mix64(static_cast<uint64_t>(p) ^ mix64(w + 1));
                        ++local.merged_lines;
                        for (int c : s.unlent) {
                            const auto h = meet_in_cell(carrier, c, o, d, c == holder, &local, s.lamp, key);
                            if (h.kind != PencilHit::Kind::NONE && h.distance < hits[p].distance) {
                                hits[p] = h;
                            }
                        }
                        local.unresolved_lines += hits[p].kind == PencilHit::Kind::UNRESOLVED;
                    }
#pragma omp critical
                    total.add(local);
                }
            }
        }
        if (detail) {
            std::printf("LAMP_DEVICE_MAP lamp=%d views=%zu points=%ld prepare_ms=%.3f active_ms=%.3f views_ms=%.3f faces_ms=%.3f "
                        "total_ms=%.3f\n",
                        int(s.lamp), pencil.views.size(), total.lattice_points, prepare_ms, active_ms, view_ms, faces_ms,
                        ms(t_start, std::chrono::steady_clock::now()));
        }
        (void)unlent_ms;
        if (made) {
            made->add(total);
        }
        if (auto* q = query_counts()) {
            q->views += pencil.views.size();
            q->points += total.lattice_points;
            q->triangles += total.triangles_submitted;
            q->tested += total.points_tested;
            q->covered += total.points_covered;
            q->face_triangles += total.face_triangles;
            q->face_tested += total.face_points_tested;
            q->face_covered += total.face_points_covered;
            q->merged_lines += total.merged_lines;
            q->merged_answers += total.merged_answers;
        }
        resident->origin_cell = map.origin_cell;
        if (!resident->views.empty()) {
            std::lock_guard<std::mutex> guard(s.table_lock);
            if (!s.table) {
                s.table = gpu_triangle_table(gpu);
            }
            resident->table = s.table;
        }
        if (!resident->views.empty() && resident->views.size() == pencil.views.size()) {
            std::lock_guard<std::mutex> guard(registry_lock);
            registry.erase(std::remove_if(registry.begin(), registry.end(),
                                          [&](const std::shared_ptr<const ResidentMap>& r) {
                                              return r->cell == cell_tag && r->pencil == source_tag && r->lamp == s.lamp;
                                          }),
                           registry.end());
            registry.push_back(resident);
        }
        *out = std::move(map);
        return true;
    }

    bool Builder::build(const Carrier& carrier, const Pencil& pencil, PencilCounts* made, PencilMap* out, int cell_tag,
                        std::size_t source_tag) {
        State& s = *state_;
        if (!s.prepared) {
            s.prepare(carrier, s.lamp, host_maps() || (s.lamp && has_flat_mirrors(carrier)));
        }
        if (s.flat.empty() || !s.gpu) {
            if (s.flat.empty()) {
                refuse("light maps", "the carrier lends no triangle");
            }
            return false;
        }
        const bool made_map = s.make(carrier, pencil, made, out, cell_tag, source_tag, *s.gpu);
        std::size_t held = gpu_scene_bytes(*s.gpu) + gpu_bytes(*s.gpu);
        std::lock_guard<std::mutex> guard(registry_lock);
        held += registry_bytes();
        std::size_t old = peak.load();
        while (held > old && !peak.compare_exchange_weak(old, held)) {
        }
        return made_map;
    }

    void Builder::defer(const Pencil& pencil, int cell, std::size_t source, std::size_t slot) {
        state_->jobs.push_back({pencil, cell, source, slot});
    }

    std::vector<std::pair<std::size_t, Pencil>> Builder::run(const Carrier& carrier, std::vector<LampSide::LightMap>& maps,
                                                             PencilCounts* made) {
        State& s = *state_;
        std::vector<std::pair<std::size_t, Pencil>> refused;
        const std::size_t count = s.jobs.size();
        if (count == 0) {
            return refused;
        }
        if (!s.prepared) {
            s.prepare(carrier, s.lamp, host_maps() || (s.lamp && has_flat_mirrors(carrier)));
        }
        if (s.flat.empty() || !s.gpu) {
            if (s.flat.empty()) {
                refuse("light maps", "the carrier lends no triangle");
            }
            for (const auto& job : s.jobs) {
                refused.emplace_back(job.slot, job.pencil);
            }
            s.jobs.clear();
            return refused;
        }
        // Several maps at once, each worker with its own stream and scratch (about 260 bytes a lent triangle and the view's dense records): the
        // longest tiles of one map are waited for while another's kernels run. The count is sized from the budget, never from free memory.
        const char* setting = std::getenv("BOLT_LAMP_DEVICE_STREAMS");
        long workers = setting ? std::atol(setting) : 4;
        const std::size_t per_worker = s.flat.size() * 260 + (std::size_t(8) << 20);
        const std::size_t held = gpu_scene_bytes(*s.gpu) + gpu_bytes(*s.gpu);
        while (workers > 1 && held + per_worker * static_cast<std::size_t>(workers - 1) > budget_bytes()) {
            --workers;
        }
        workers = std::max<long>(1, std::min<long>(workers, static_cast<long>(count)));
        if (QueryLedger::active) {
            workers = 1;
        }
        const auto run_start = std::chrono::steady_clock::now();
        std::vector<char> ok(count, 0);
        std::vector<PencilCounts> counts(count);
        std::atomic<std::size_t> next{0};
        std::exception_ptr failure;
        std::mutex failure_lock;
        int threads = 1;
#ifdef _OPENMP
        threads = std::max(1, omp_get_max_threads());
#endif
        int device = 0;
#ifdef BOLT_READ2_CUDA
        if (cudaGetDevice(&device) != cudaSuccess) {
            throw std::runtime_error("lamp device: no current CUDA device");
        }
#endif
        const auto work = [&](std::shared_ptr<Gpu> gpu, int team) {
#ifdef BOLT_READ2_CUDA
            cudaSetDevice(device);
#endif
#ifdef _OPENMP
            omp_set_num_threads(team);
#else
            (void)team;
#endif
            try {
                for (;;) {
                    const std::size_t i = next.fetch_add(1);
                    if (i >= count) {
                        break;
                    }
                    const State::Job& job = s.jobs[i];
                    ok[i] = s.make(carrier, job.pencil, &counts[i], &maps[job.slot].map, job.cell, job.source, *gpu) ? 1 : 0;
                }
            } catch (...) {
                std::lock_guard<std::mutex> guard(failure_lock);
                if (!failure) {
                    failure = std::current_exception();
                }
                next = count;
            }
        };
        std::vector<std::thread> pool;
        std::vector<std::shared_ptr<Gpu>> gpus{s.gpu};
        for (long w = 1; w < workers; ++w) {
            gpus.push_back(gpu_worker(*s.gpu));
        }
        const int team = std::max(1, threads / static_cast<int>(workers));
        for (long w = 1; w < workers; ++w) {
            pool.emplace_back(work, gpus[static_cast<std::size_t>(w)], team);
        }
        work(gpus[0], team);
        for (auto& t : pool) {
            t.join();
        }
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        if (failure) {
            std::rethrow_exception(failure);
        }
        {
            std::size_t held = gpu_scene_bytes(*s.gpu);
            for (const auto& g : gpus) {
                held += gpu_bytes(*g);
            }
            std::lock_guard<std::mutex> guard(registry_lock);
            held += registry_bytes();
            std::size_t old = peak.load();
            while (held > old && !peak.compare_exchange_weak(old, held)) {
            }
        }
        if (std::getenv("BOLT_LAMP_DEVICE_DETAIL")) {
            std::printf("LAMP_DEVICE_RUN maps=%zu workers=%ld wall_ms=%.3f\n", count, workers,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_start).count());
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (ok[i]) {
                if (made) {
                    made->add(counts[i]);
                }
            } else {
                refused.emplace_back(s.jobs[i].slot, s.jobs[i].pencil);
            }
        }
        s.jobs.clear();
        return refused;
    }

}  // namespace bolt::lamp_device
