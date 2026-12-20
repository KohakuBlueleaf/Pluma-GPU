// The sky's field form laid on the in-entries (the host's lay_sky of lamp_side.cpp). What costs is the mean radiance of each (cell, face,
// square) key: 32 x 32 directions looked up in the environments. It is the same in every pass of a lamp_side call, so it is found once, on the
// card from the environments' data (Source::sky_environments), or by the host's threads where a cell does not give that data; the laying and
// the sums of the lamp end's ledger keep the host's order.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bolt/core/squares.hpp"
#include "lamp_device.hpp"
#include "sky_device.hpp"

namespace bolt::lamp_device {

    namespace {
        constexpr int SKY_LATTICE = 32;
        struct Key {
            int cell, face, rev, K;
        };
        struct Item {
            std::size_t g;
            Real scale;
            std::size_t key;
        };
    }  // namespace

    struct SkyCache {
        const AssembledScene* scene = nullptr;
        std::size_t pieces = 0;
        std::vector<const std::function<Colour(Vec3)>*> skies;
        std::vector<Key> keys;
        std::vector<Item> items;
        std::vector<Colour> means;
    };

    namespace {
        thread_local CallScope* current_scope = nullptr;

        // The means by the host's threads (the host's own expressions, a key a thread).
        void means_by_threads(const std::vector<const std::function<Colour(Vec3)>*>& skies, const Interface& itf,
                              const std::vector<Key>& keys, std::vector<Colour>* means) {
            const Real weight = 1.0 / static_cast<Real>(SKY_LATTICE * SKY_LATTICE);
            means->assign(keys.size(), Colour{});
            const long count = static_cast<long>(keys.size());
#pragma omp parallel for schedule(dynamic, 4)
            for (long k = 0; k < count; ++k) {
                const Key& key = keys[static_cast<std::size_t>(k)];
                const Frame frame = itf.regions[static_cast<std::size_t>(key.cell)].frame(key.face);
                Colour mean{};
                for (int j = 0; j < SKY_LATTICE; ++j) {
                    for (int i = 0; i < SKY_LATTICE; ++i) {
                        const Vec2 u{Real((key.rev % key.K + (i + 0.5) / SKY_LATTICE) / key.K),
                                     Real((key.rev / key.K + (j + 0.5) / SKY_LATTICE) / key.K)};
                        const Vec3 direction = face_square_direction(frame, u, true);
                        for (const auto* sky : skies) {
                            mean = mean + (*sky)(direction);
                        }
                    }
                }
                (*means)[static_cast<std::size_t>(k)] = weight * mean;
            }
        }

        // The means on the card; false when a cell gives no environments or the job does not fit (the reason is said).
        bool means_on_card(const std::vector<const std::function<Colour(Vec3)>*>& skies, const Interface& itf,
                           const Carrier& carrier, const std::vector<SourceCarrier>& carriers, const std::vector<Key>& keys,
                           std::vector<Colour>* means) {
#ifdef BOLT_READ2_CUDA
            SkyJob job;
            std::size_t next = 0;
            std::map<const void*, std::size_t> pools;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (!carries_field(carriers[static_cast<std::size_t>(c)]) || !cell.source.sky) {
                    continue;
                }
                if (next >= skies.size() || skies[next] != &cell.source.sky) {
                    refuse("sky", "the cells' skies are not those the lamp end collected");
                    return false;
                }
                ++next;
                if (cell.source.sky_environments.empty()) {
                    refuse("sky", "a cell's sky gives no environments (Source::sky_environments is empty)");
                    return false;
                }
                SkyFunctionIn f;
                f.first = job.envs.size();
                for (const SkyEnvironment& e : cell.source.sky_environments) {
                    SkyEnvIn in;
                    in.kind = e.kind == SkyEnvironment::Kind::CONSTANT ? 0 : 1;
                    in.radiance[0] = e.radiance.x;
                    in.radiance[1] = e.radiance.y;
                    in.radiance[2] = e.radiance.z;
                    if (in.kind == 1) {
                        if (!e.pixels ||
                            e.pixels->size() != static_cast<std::size_t>(e.width) * static_cast<std::size_t>(e.height)) {
                            refuse("sky", "an environment's table does not hold width x height pixels");
                            return false;
                        }
                        in.width = e.width;
                        in.height = e.height;
                        const auto found = pools.find(e.pixels.get());
                        if (found == pools.end()) {
                            in.pixel_offset = job.pixels.size() / 3;
                            pools.emplace(e.pixels.get(), in.pixel_offset);
                            for (const Colour& p : *e.pixels) {
                                job.pixels.push_back(p.x);
                                job.pixels.push_back(p.y);
                                job.pixels.push_back(p.z);
                            }
                        } else {
                            in.pixel_offset = found->second;
                        }
                    }
                    job.envs.push_back(in);
                }
                f.count = job.envs.size() - f.first;
                job.functions.push_back(f);
            }
            if (next != skies.size()) {
                refuse("sky", "the cells' skies are not those the lamp end collected");
                return false;
            }
            for (const Key& key : keys) {
                const Frame frame = itf.regions[static_cast<std::size_t>(key.cell)].frame(key.face);
                SkyKeyIn k;
                k.K = key.K;
                k.rev = key.rev;
                k.t1[0] = frame.t1.x, k.t1[1] = frame.t1.y, k.t1[2] = frame.t1.z;
                k.t2[0] = frame.t2.x, k.t2[1] = frame.t2.y, k.t2[2] = frame.t2.z;
                k.m[0] = frame.m.x, k.m[1] = frame.m.y, k.m[2] = frame.m.z;
                job.keys.push_back(k);
            }
            std::vector<float> made;
            std::string why;
            if (!sky_means_device(job, budget_bytes(), &made, &why)) {
                refuse("sky", why);
                return false;
            }
            means->resize(keys.size());
            for (std::size_t k = 0; k < keys.size(); ++k) {
                (*means)[k] = Colour{made[3 * k], made[3 * k + 1], made[3 * k + 2]};
            }
            return true;
#else
            (void)skies, (void)itf, (void)carrier, (void)carriers, (void)keys, (void)means;
            return false;
#endif
        }
    }  // namespace

    CallScope::CallScope() {
        current_scope = this;
    }
    CallScope::~CallScope() {
        for (auto& f : pending) {
            f.wait();
        }
        current_scope = nullptr;
    }
    CallScope* CallScope::current() {
        return current_scope;
    }

    void lay_sky(const std::vector<const std::function<Colour(Vec3)>*>& skies, const AssembledScene& scene, LampSide* out,
                 const Carrier& carrier, const std::vector<SourceCarrier>& carriers) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const Interface& itf = scene.faces;
        CallScope* scope = CallScope::current();
        std::shared_ptr<SkyCache> cache = scope ? std::static_pointer_cast<SkyCache>(scope->sky) : nullptr;
        const bool reused = cache && cache->scene == &scene && cache->pieces == itf.pieces.size() && cache->skies == skies;
        double list_ms = 0, means_ms = 0;
        const char* where = "cached";
        if (!reused) {
            auto fresh = std::make_shared<SkyCache>();
            fresh->scene = &scene;
            fresh->pieces = itf.pieces.size();
            fresh->skies = skies;
            // The squares that receive light, in the host's order, and the distinct (cell, face, square) keys among them.
            std::map<std::array<int, 3>, std::size_t> seen;
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& piece = itf.pieces[p];
                if (itf.parts[static_cast<std::size_t>(piece.part)].shared) {
                    continue;
                }
                const int K = itf.K_of(piece.cell);
                for (int q = 0; q < K * K; ++q) {
                    const int rev = reversed_square(q, K);
                    const int in = itf.entry(static_cast<int>(p), SIDE_IN, q);
                    const auto& escape = scene.table.geometric_sink.empty() ? scene.table.sink : scene.table.geometric_sink;
                    const Real share = escape[static_cast<std::size_t>(itf.entry(static_cast<int>(p), SIDE_OUT, rev))];
                    if (!(share > 0.0)) {
                        continue;
                    }
                    const auto found = seen.try_emplace({piece.cell, piece.face, rev}, fresh->keys.size());
                    if (found.second) {
                        fresh->keys.push_back({piece.cell, piece.face, rev, K});
                    }
                    fresh->items.push_back({static_cast<std::size_t>(in), itf.measure(in) * share, found.first->second});
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            list_ms = ms(t0, t1);
            const char* setting = std::getenv("BOLT_LAMP_DEVICE_SKY");
            const bool host_only = setting && std::strcmp(setting, "host") == 0;
            where = "card";
            if (host_only || !means_on_card(skies, itf, carrier, carriers, fresh->keys, &fresh->means)) {
                where = "threads";
                means_by_threads(skies, itf, fresh->keys, &fresh->means);
            } else if (std::getenv("BOLT_LAMP_DEVICE_SKY_CHECK")) {
                // The host's means beside the card's: how many keys differ and by how much.
                std::vector<Colour> host;
                means_by_threads(skies, itf, fresh->keys, &host);
                std::size_t different = 0;
                double largest = 0;
                for (std::size_t k = 0; k < host.size(); ++k) {
                    const Colour a = host[k], b = fresh->means[k];
                    if (a.x != b.x || a.y != b.y || a.z != b.z) {
                        ++different;
                        for (auto pair : {std::pair<Real, Real>{a.x, b.x}, {a.y, b.y}, {a.z, b.z}}) {
                            const double scale = std::max(std::fabs(double(pair.first)), std::fabs(double(pair.second)));
                            if (scale > 0) {
                                largest = std::max(largest, std::fabs(double(pair.first) - double(pair.second)) / scale);
                            }
                        }
                    }
                }
                std::printf("LAMP_DEVICE_SKY_CHECK keys=%zu different=%zu largest_relative=%.3g\n", host.size(), different,
                            largest);
            }
            means_ms = ms(t1, std::chrono::steady_clock::now());
            cache = fresh;
            if (scope) {
                scope->sky = cache;
            }
        }
        for (const Item& item : cache->items) {
            const Colour flux = item.scale * cache->means[item.key];
            out->laid_in[item.g] = out->laid_in[item.g] + flux;
            if (!out->first_boundary.empty()) {
                out->first_boundary[item.g] = out->first_boundary[item.g] + flux;
            }
            out->ledger.laid_in = out->ledger.laid_in + flux;
            out->ledger.emitted = out->ledger.emitted + flux;
        }
        if (std::getenv("BOLT_LAMP_DEVICE_DETAIL")) {
            std::printf("LAMP_DEVICE_SKY by=%s squares=%zu keys=%zu list_ms=%.3f means_ms=%.3f lay_ms=%.3f\n", where,
                        cache->items.size(), cache->keys.size(), list_ms, means_ms,
                        ms(t0, std::chrono::steady_clock::now()) - list_ms - means_ms);
        }
    }

}  // namespace bolt::lamp_device
