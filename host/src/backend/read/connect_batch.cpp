#include "connect_batch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "bolt/backend/carry/transmittance.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "src/kept/field_read/connect_sum.cuh"
#ifdef BOLT_CUDA_READ
#include "src/kept/field_read/connect_visibility.cuh"
#endif

namespace bolt::read_connect {
    namespace {
        using Clock = std::chrono::steady_clock;

        // All emission is accounted for by points of extended surface
        // patches. A pencil with zero spacing could represent a true point.
        bool area_only(const UnifiedCell& cell) {
            const Source& s = cell.source;
            return s.toward_complete && !s.emit_rest && !s.toward_rays && !s.sky && !s.pencils.empty() &&
                   cell.abilities.has(Ability::ANALYTIC_SOURCE) &&
                   std::all_of(s.pencils.begin(), s.pencils.end(), [](const SourcePencil& p) {
                       return p.shape == SourcePencil::Shape::HEMISPHERE && p.spacing > 0;
                   });
        }

        // discrete_slots counts once per source, even if its slots leave
        // by several segments. The other call sites count once per ray.
        long long calls(const Ledger& l, const Job& job) {
            if (job.kind != Kind::Slots) {
                return job.end - job.first;
            }
            long long count = 1;
            for (auto i = job.first + 1; i < job.end; ++i) {
                count += l.rays[i].source != l.rays[i - 1].source;
            }
            return count;
        }

        // One OpenMP worker owns all of a pixel's samples. Merge the
        // deferred sums in recording order with one final rounding per pixel.
        void apply_pixels(const Ledger& l, LookupPicture& picture, Real inv_sub) {
            for (std::size_t i = 0; i < l.jobs.size();) {
                const int pixel = l.jobs[i].pixel;
                double total[3]{}, carried[3]{};
                do {
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real v = l.results[i].light[ch];
                        total[ch] += v;
                        if (l.jobs[i].carried) {
                            carried[ch] += v;
                        }
                    }
                    ++i;
                } while (i < l.jobs.size() && l.jobs[i].pixel == pixel);
                for (int ch = 0; ch < 3; ++ch) {
                    const auto k = static_cast<std::size_t>(3 * pixel + ch);
                    picture.mean[k] = static_cast<Real>(picture.mean[k] + inv_sub * total[ch]);
                    picture.carried[k] = static_cast<Real>(picture.carried[k] + inv_sub * carried[ch]);
                }
            }
        }
    }  // namespace

    void Ledger::append(const Ledger& other) {
        slots += other.slots;
        surface += other.surface;
        field += other.field;
        area_skips += other.area_skips;
        bad_skips += other.bad_skips;
        const auto nr = static_cast<std::int64_t>(rays.size());
        const auto nv = static_cast<std::int64_t>(values.size());
        for (auto j : other.jobs) {
            j.first += nr;
            j.end += nr;
            jobs.push_back(j);
        }
        for (auto r : other.rays) {
            r.first += nv;
            r.end += nv;
            rays.push_back(r);
        }
        values.insert(values.end(), other.values.begin(), other.values.end());
    }

    struct Batch::State {
        const Carrier& carrier;
        std::vector<Ledger> workers;
        std::vector<char> area;
        bool check;
        long long slots = 0, surface = 0, field = 0, skipped = 0, queued = 0, segments = 0;
        long long device_calls = 0, device_segments = 0, host_geometry = 0, fallback = 0;
        long long checked = 0, bad_flags = 0, bad_jobs = 0, bad_skips = 0, bytes = 0;
        double seconds = 0, max_abs = 0;
#ifdef BOLT_CUDA_READ
        std::unique_ptr<Scene> scene;
        std::unique_ptr<Device> device;
#endif

        State(const Carrier& carrier, int threads, bool check)
            : carrier(carrier), workers(threads), area(carrier.count()), check(check) {
            for (int i = 0; i < carrier.count(); ++i) {
                area[i] = area_only(carrier.cell(i));
            }
            for (auto& w : workers) {
                w.area_only = &area;
                w.check = check;
            }
        }

        void run(Ledger& l, LookupPicture& picture, Real inv_sub) {
            slots += l.slots;
            surface += l.surface;
            field += l.field;
            skipped += l.area_skips;
            bad_skips += l.bad_skips;
            l.slots = l.surface = l.field = l.area_skips = l.bad_skips = 0;
            if (l.jobs.empty()) {
                return;
            }
            l.results.resize(l.jobs.size());
            std::vector<unsigned char> flags(check ? l.rays.size() : 0), ref(flags.size());
            bool gpu = false;
#ifdef BOLT_CUDA_READ
            if (!scene) {
                scene = std::make_unique<Scene>(carrier);
                device = upload(*scene);
            }
            if (device) {
                gpu = device->run(l, check ? flags.data() : nullptr);
                bytes = device->bytes;
                if (!gpu) {
                    device.reset();
                }
            }
#endif
            // Only evaluate the reference for unsupported jobs, on host
            // fallback and in check mode. Never use it to hide a mismatch.
            const auto original = [&](const Ray& r, Colour& t) {
                const LineSegment leaving{r.origin, r.direction, r.length, r.face, r.st};
                t = segment_transmittance(carrier, r.cell, leaving, r.target, r.source, r.key);
                return true;
            };
            long long jobs = 0, used = 0, completed = 0, blocked = 0, different = 0, wrong = 0;
            double worst = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : jobs, used, completed, blocked, different, wrong)         \
    reduction(max : worst)
            for (std::size_t i = 0; i < l.jobs.size(); ++i) {
                const Job& j = l.jobs[i];
                const auto count = calls(l, j);
                jobs += count;
                Result& result = l.results[i];
                if (!gpu) {
#ifdef BOLT_CUDA_READ
                    result = evaluate(j, l.rays.data(), l.values.data(), Visibility{scene->view()},
                                      check ? flags.data() : nullptr);
#else
                    result.blocked = -1;
#endif
                }
                if (result.blocked < 0) {
                    result = evaluate(j, l.rays.data(), l.values.data(), original, nullptr);
                } else {
                    used += count;
                    completed += j.end - j.first;
                    if (check) {
                        const auto cpu = evaluate(j, l.rays.data(), l.values.data(), original, ref.data());
                        for (auto k = j.first; k < j.end; ++k) {
                            different += flags[k] != ref[k];
                        }
                        bool bad = cpu.blocked != result.blocked;
                        for (int ch = 0; ch < 3; ++ch) {
                            const double d = std::fabs(static_cast<double>(cpu.light[ch]) - result.light[ch]);
                            bad |= !std::isfinite(d) || d != 0;
                            worst = std::max(worst, d);
                        }
                        wrong += bad;
                    }
                }
                blocked += result.blocked;
            }
            picture.stats.blocked += blocked;
            segments += l.rays.size();
            queued += jobs;
            fallback += jobs - used;
            device_calls += gpu ? used : 0;
            device_segments += gpu ? completed : 0;
            host_geometry += gpu ? 0 : used;
            checked += check ? completed : 0;
            bad_flags += different;
            bad_jobs += wrong;
            max_abs = std::max(max_abs, worst);
            apply_pixels(l, picture, inv_sub);
            l.jobs.clear();
            l.rays.clear();
            l.values.clear();
        }
    };

    Batch::Batch(const Carrier& carrier, int threads, bool check)
        : state_(std::make_unique<State>(carrier, threads, check)) {
    }
    Batch::~Batch() = default;
    Ledger* Batch::ledger(int thread) {
        return &state_->workers[thread];
    }

    void Batch::apply(LookupPicture& picture, Real inv_sub) {
        const auto start = Clock::now();
        for (auto& l : state_->workers) {
            state_->run(l, picture, inv_sub);
        }
        state_->seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }

    void Batch::report(const LookupPicture& picture) const {
        const auto& s = *state_;
        const long long candidates = s.slots + s.surface + s.field;
        std::printf("GPU_READ connect: candidates %lld slots %lld surface %lld field %lld area_skips %lld "
                    "queued %lld gpu_calls %lld host_geometry %lld fallback %lld segments %lld gpu_segments %lld "
                    "made %ld seconds %.6f bytes %lld\n",
                    candidates, s.slots, s.surface, s.field, s.skipped, s.queued, s.device_calls, s.host_geometry,
                    s.fallback, s.segments, s.device_segments, picture.stats.connections, s.seconds, s.bytes);
        if (s.check) {
            std::printf("GPU_READ_CHECK connect: checked_segments %lld visibility_mismatches %lld "
                        "job_mismatches %lld max_abs %.3e invalid_area_skips %lld\n",
                        s.checked, s.bad_flags, s.bad_jobs, s.max_abs, s.bad_skips);
        }
    }
}  // namespace bolt::read_connect
