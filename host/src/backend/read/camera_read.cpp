#ifdef BOLT_CUDA_READ
#include "wave.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#endif
#include "sample_cost.hpp"
#include "flight_samples.hpp"
#include "src/kept/maps/maps.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "site_batch.hpp"
#include "spatial/transport.hpp"
#include <cstdio>
#include "bolt/core/query_counts.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/polygon.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "bolt/backend/pencil/regions.hpp"

namespace bolt {

    namespace {

        constexpr Real INF = std::numeric_limits<Real>::infinity();

        // The first meeting of the line of lattice point `p` of the camera's map.
        FirstMeeting meeting_of(const Reader& reader, const Carrier& carrier, const PencilMap& map,
                                const std::vector<int>& field_only, const std::vector<RegionEntry>& entries, int p,
                                Vec3 o, Vec3 d) {
            FirstMeeting m;
            m.origin = o;
            m.direction = d;
            m.inside = map.origin_cell[0];
            const PencilHit& hit = map.hits[0][static_cast<std::size_t>(p)];
            RegionEntry entry;
            int cell = hit.kind == PencilHit::Kind::NONE ? -1 : hit.cell;
            if (map.mode == PencilMode::LINES) {
                // A table's ray answer need not stop at the face where the reader stops.
                Real best = cell < 0 ? INF : hit.distance;
                for (const int c : field_only) {
                    const RegionEntry x = region_entry(carrier, c, o, d);
                    if (x.distance > 0 && x.distance < best) {
                        best = x.distance;
                        cell = c;
                    }
                }
            } else if (!entries.empty()) {
                entry = entries[p];
                if (entry.cell >= 0) {
                    cell = entry.cell;
                }
            }
            m.cell = cell;
            if (cell < 0) {
                return m;
            }
            const UnifiedCell& cc = carrier.cell(cell);
            // A cell the line ends on (its faces are its visibility) and a cell met at its
            // face (it answers the line itself) are met where the line enters its region.
            if (reader.ends_on_faces(cell) || meets_at_face(cc)) {
                if (cell != m.inside && map.mode == PencilMode::LINES) {
                    entry = region_entry(carrier, cell, o, d);
                }
                if (cell != m.inside && entry.face >= 0) {
                    m.entered = true;
                    m.face = entry.face;
                    m.distance = entry.distance;
                    m.point = o + m.distance * d;
                    m.st = cc.geometry.faces[static_cast<std::size_t>(m.face)].coords(cc.placement.to_local(m.point));
                }
                return m;
            }
            // The face by which the line entered the cell it meets: the crossing of that
            // cell nearest the meeting (a convex region is entered once).
            const std::vector<int>& first = map.crossing_first[0];
            const std::vector<PencilCrossing>& list = map.crossing_list[0];
            Real gap = INF;
            for (int k = first[static_cast<std::size_t>(p)]; k < first[static_cast<std::size_t>(p) + 1]; ++k) {
                const PencilCrossing& x = list[static_cast<std::size_t>(k)];
                if (x.cell == cell && x.entering && std::fabs(x.distance - hit.distance) < gap) {
                    gap = std::fabs(x.distance - hit.distance);
                    m.face = x.face;
                }
            }
            // A crossing names the plane. Reconstruct the same entry for both maps:
            // small differences in interpolated coordinates can change a later branch.
            if (gap < INF) {
                const auto& face = cc.geometry.faces[static_cast<std::size_t>(m.face)];
                const Vec3 normal = face.normal();
                const Real dn = dot(cc.placement.to_local_direction(d), normal);
                if (auto* counts = query_counts()) {
                    ++counts->entry_plane.tests;
                }
                if (dn < 0) {
                    const Real t = dot(face.origin - cc.placement.to_local(o), normal) / dn;
                    if (t > 0 && std::isfinite(t)) {
                        const Vec3 point = o + t * d;
                        const Vec2 st = face.coords(cc.placement.to_local(point));
                        // The map and the reader round directions separately. A plane alone
                        // does not certify that the reader still enters through its polygon.
                        if (!(inside_margin(face.polygon, st) >= 0) ||
                            t - hit.distance > numerics().edge_depth_tolerance * std::max(t, hit.distance)) {
                            return m;
                        }
                        m.entered = true;
                        m.distance = t;
                        m.point = point;
                        m.st = st;
                        if (hit.cell == cell && hit.key_known && hit.kind == PencilHit::Kind::SURFACE) {
                            m.visibility_hint = hit.key;
                        }
                    }
                }
            }
            return m;
        }

        // A repetition is one spatial observation. Complete it before averaging subpixels or
        // updating the variance; a second repetition must never contribute to the first fit.
        void spatial_pass(const Reader& reader, const Carrier& carrier, const CarryCamera& fine,
                          const std::vector<int>& field_only, const std::vector<RegionEntry>& entries,
                          const Reader::SkyFirstEvents& sky, LookupPicture& out) {
            const int n = out.width * out.height, lat = out.lattice;
            const Real inv = Real(1) / (lat * lat), weight = inv / out.reps;
            std::vector<SpatialSample> samples(static_cast<std::size_t>(fine.width) * fine.height);
            // What a repeated read keeps of each camera line from its first repetition (none for one repetition).
            std::vector<Reader::FlightPrefix> kept;
            if (reader.split_flight() && out.reps > 1) {
                kept.resize(samples.size());
            }
            // The pitch and the barriers of the broad correction, made once for all repetitions.
            std::optional<BroadLayout> layout;
            if (reader.split_flight()) {
                layout.emplace(carrier);
            }
            const auto index = [&](int p, int u, int v) {
                return ((p / out.width) * lat + v) * fine.width + (p % out.width) * lat + u;
            };
            read2::CameraBatch batch;
            const bool grouped = read2::enabled() && reader.split_flight() && lat == 1;
            for (int rep = 0; rep < out.reps; ++rep) {
                read2::Timer sample_clock;
                bool project = false;
#ifdef BOLT_CUDA_READ
                project = grouped && out.reps == 1 && read2::flag("BOLT_READ2_WAVE") &&
                          !read2::flag("BOLT_READ2_HOST") && n > 0 && n <= 524288 && read2::flag("BOLT_READ2_ROOTS") &&
                          !read2::flag("BOLT_READ2_PRIMARY") && out.map.mode == PencilMode::RASTER &&
                          !out.map.crossing_first.empty() && out.map.crossing_first[0].size() == size_t(n + 1) &&
                          !out.map.crossing_list.empty();
#endif
                if (grouped && rep == 0 && !project) {
                    batch.prepare(n, carrier.count(), [&](int q) {
                        return meeting_of(reader, carrier, out.map, field_only, entries, q, fine.position,
                                          fine.direction(q % fine.width, q / fine.width));
                    });
                }
                ReadStats& stats = rep == 0 ? out.stats : out.repeated_stats;
#ifdef BOLT_CUDA_READ
                if (grouped && out.reps == 1 && gpu_default_on("BOLT_READ2_WAVE") && !read2::flag("BOLT_READ2_HOST") &&
                    n <= 524288) {
                    read2::Wave::sample(reader, batch, project ? &entries : nullptr, fine, sky, samples, out);
                } else
#endif
                {
                    const bool profile = read2::enabled() && read2::flag("BOLT_READ2_DETAIL");
                    read2::Costs total;
#pragma omp parallel
                    {
                        ReadStats local;
                        read2::Costs costs;
                        if (profile)
                            read2::costs = &costs;
                        read2::Tick elapsed;
#pragma omp for schedule(dynamic, 8)
                        for (int lane = 0; lane < n; ++lane) {
                            const int p = grouped ? batch.cell_order[lane] : lane;
                            const long lookups = local.lookup_events, fallbacks = local.fallback_events,
                                       faces = local.table_reads, walked = local.walked_from_camera;
                            auto& bits = out.path[p];
                            for (int v = 0; v < lat; ++v) {
                                for (int u = 0; u < lat; ++u) {
                                    const int q = index(p, u, v);
                                    auto& sample = samples[q];
                                    FirstMeeting m =
                                        grouped
                                            ? batch.get(q, fine.position, out.map.origin_cell[0])
                                            : meeting_of(reader, carrier, out.map, field_only, entries, q,
                                                         fine.position, fine.direction(q % fine.width, q / fine.width));
                                    m.sky = sky.event(q);
                                    if (u == 0 && v == 0) {
                                        out.cell[p] = m.cell;
                                    }
                                    sample.result = reader.sample_meeting(m, q, rep, &local, &sample.tally, nullptr,
                                                                          &sample, kept.empty() ? nullptr : &kept[q]);
                                }
                            }
                            bits |= local.lookup_events > lookups ? LookupPicture::LOOKUP : 0;
                            bits |= local.fallback_events > fallbacks ? LookupPicture::LINES : 0;
                            bits |= local.table_reads > faces ? LookupPicture::FACES : 0;
                            bits |= local.walked_from_camera > walked ? LookupPicture::WALKED : 0;
                        }
                        elapsed.charge(read2::OTHER);
                        read2::costs = nullptr;
#pragma omp critical
                        {
                            stats.add(local);
                            total.add(costs);
                        }
                    }
                    total.report();
                }
                (rep == 0 ? out.lines : out.repeated_lines) += static_cast<long>(samples.size());
                sample_clock.lap(read2::sampling_ms);
                const auto rejected = stats.spatial_rejected;
                if (reader.split_flight())
                    compose_broad(*layout, fine, samples, stats);
                else if (reader.chart_read() && reader.hybrid())
                    compose_mixed(reader, carrier, fine, samples, stats);
                else
                    compose_spatial(carrier, fine, reader.hybrid(), samples, stats);
                sample_clock.lap(read2::correction_ms);
                // A failed group cannot publish the reduced one-direction probe. Reuse the
                // primary map and key, not the probe's tally. Charge both walks.
                if (reader.hybrid() && stats.spatial_rejected > rejected) {
#pragma omp parallel
                    {
                        ReadStats local;
#pragma omp for schedule(dynamic, 64)
                        for (int q = 0; q < static_cast<int>(samples.size()); ++q) {
                            auto& sample = samples[q];
                            if (!sample.retry) {
                                continue;
                            }
                            FirstMeeting m = meeting_of(reader, carrier, out.map, field_only, entries, q, fine.position,
                                                        fine.direction(q % fine.width, q / fine.width));
                            m.sky = sky.event(q);
                            sample.tally = {};
                            sample.result = reader.sample_meeting(m, q, rep, &local, &sample.tally);
                        }
#pragma omp critical
                        {
                            stats.add(local);
                        }
                    }
                }
#pragma omp parallel for schedule(static)
                for (int p = 0; p < n; ++p) {
                    Colour sum{};
                    for (int v = 0; v < lat; ++v) {
                        for (int u = 0; u < lat; ++u) {
                            const auto& s = samples[index(p, u, v)];
                            sum = sum + s.result;
                            const auto& t = s.tally;
                            if (t.random) {
                                out.path[p] |= LookupPicture::RANDOM;
                            }
                            for (int c = 0; c < 3; ++c) {
                                const auto k = 3 * p + c;
                                out.delta[k] += weight * t.delta[c];
                                out.span[k] += weight * t.span[c];
                                out.value[k] += weight * t.value[c];
                                out.carried[k] += weight * t.carried[c];
                                out.row_sum[k] += weight * t.row_sum[c];
                            }
                        }
                    }
                    for (int c = 0; c < 3; ++c) {
                        const auto k = 3 * p + c;
                        const Real x = inv * sum[c], delta = x - out.mean[k];
                        out.mean[k] += delta / (rep + 1);
                        out.error[k] += delta * (x - out.mean[k]);
                        if (rep > 0 && rep + 1 == out.reps) {
                            out.error[k] = std::sqrt(std::max(Real(0), out.error[k]) / rep / out.reps);
                        }
                    }
                }
            }
        }

        // Keep at most one repetition's requests. Complete every indirect term before
        // updating the pixel's statistics; averaging sites across repetitions biases the SE.
        void shared_pass(const Reader& reader, const Carrier& carrier, const CarryCamera& fine,
                         const std::vector<int>& field_only, const std::vector<RegionEntry>& entries,
                         const Reader::SkyFirstEvents& sky, LookupPicture& out) {
            const int n = out.width * out.height, lat = out.lattice;
            const Real inv = Real(1) / (lat * lat);
            const int spacing = reader.spacing();
            std::vector<SitePixel> batches(n);
            std::vector<Colour> pixels(n);
            for (int rep = 0; rep < out.reps; ++rep) {
#pragma omp parallel
                {
                    ReadStats local;
#pragma omp for schedule(dynamic, 16)
                    for (int p = 0; p < n; ++p) {
                        SiteBatch batch{batches[p]};
                        batch.pixel.requests.clear();
                        batch.pixel.sites.clear();
                        if (batch.pixel.draws) {
                            batch.pixel.draws->clear();
                        }
                        pixels[p] = {};
                        auto& bits = out.path[p];
                        const long lookups = local.lookup_events, fallbacks = local.fallback_events,
                                   faces = local.table_reads, walked = local.walked_from_camera;
                        for (int b = 0; b < lat; ++b) {
                            for (int a = 0; a < lat; ++a) {
                                const int i = (p % out.width) * lat + a, j = (p / out.width) * lat + b,
                                          q = j * fine.width + i;
                                FirstMeeting hit = meeting_of(reader, carrier, out.map, field_only, entries, q,
                                                              fine.position, fine.direction(i, j));
                                hit.sky = sky.event(q);
                                if (!a && !b) {
                                    out.cell[p] = hit.cell;
                                }
                                const int dx = std::min(spacing, fine.width - (i - i % spacing));
                                const int dy = std::min(spacing, fine.height - (j - j % spacing));
                                batch.primary_site = (i % spacing == dx / 2 && j % spacing == dy / 2);
                                LookupTally t;
                                pixels[p] = pixels[p] + reader.sample_meeting(hit, static_cast<std::uint64_t>(q), rep,
                                                                              &local, &t, &batch);
                                if (t.random) {
                                    bits |= LookupPicture::RANDOM;
                                }
                                for (int c = 0; c < 3; ++c) {
                                    const std::size_t k = 3 * p + c;
                                    out.delta[k] += t.delta[c] * inv / out.reps;
                                    out.span[k] += t.span[c] * inv / out.reps;
                                    out.value[k] += t.value[c] * inv / out.reps;
                                    out.carried[k] += t.carried[c] * inv / out.reps;
                                    out.row_sum[k] += t.row_sum[c] * inv / out.reps;
                                }
                            }
                        }
                        bits |= local.lookup_events > lookups ? LookupPicture::LOOKUP : 0;
                        bits |= local.fallback_events > fallbacks ? LookupPicture::LINES : 0;
                        bits |= local.table_reads > faces ? LookupPicture::FACES : 0;
                        bits |= local.walked_from_camera > walked ? LookupPicture::WALKED : 0;
                    }
#pragma omp critical
                    {
                        (rep == 0 ? out.stats : out.repeated_stats).add(local);
                    }
                }
                (rep == 0 ? out.lines : out.repeated_lines) += static_cast<long>(n) * lat * lat;
                std::vector<SharedSite> sites;
                std::vector<std::span<const SiteDraw>> samples;
                std::size_t allocated = 0;
                for (const auto& b : batches) {
                    sites.insert(sites.end(), b.sites.begin(), b.sites.end());
                    if (b.draws) {
                        allocated += sizeof(*b.draws) + b.draws->capacity() * sizeof(SiteDraw);
                        if (!b.sites.empty()) {
                            const auto count = b.draws->size() / b.sites.size();
                            for (std::size_t i = 0; i < b.sites.size(); ++i) {
                                samples.emplace_back(std::span<const SiteDraw>(*b.draws).subspan(i * count, count));
                            }
                        }
                    }
                }
                const auto size = sites.size();
                SiteTree tree(std::move(sites));
                if (reader.exchange() && size) {
                    const auto counts = tree.exchange(samples);
                    if (query_counts()) {
                        std::fprintf(stderr,
                                     "EXCHANGE_COUNTS rep=%d draws=%zu visited=%ld used=%ld edges=%zu passes=8 "
                                     "draw_bytes=%zu scratch_bytes=%zu\n",
                                     rep, counts.draws, counts.visited, counts.used, counts.edges, allocated,
                                     counts.scratch_bytes + samples.capacity() * sizeof(samples[0]));
                    }
                }
                long visited = 0, used = 0, primary = 0, secondary = 0, miss = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : visited, used, primary, secondary, miss)
                for (int p = 0; p < n; ++p) {
                    auto& b = batches[p];
                    Colour value = pixels[p];
                    std::size_t index = 0;
                    for (const auto& term : b.requests) {
                        if (term.secondary) {
                            ++secondary;
                        } else {
                            ++primary;
                        }
                        const auto estimate = spacing == 1 ? std::optional<Colour>(b.sites[index++].value)
                                                           : tree.estimate(term.key, visited, used);
                        if (estimate) {
                            value = value + term.direct + term.weight * (*estimate);
                            for (int c = 0; c < 3; ++c) {
                                out.carried[3 * p + c] += term.direct[c] * inv / out.reps;
                            }
                        } else {
                            value = value + term.fallback;
                            ++miss;
                        }
                    }
                    for (int c = 0; c < 3; ++c) {
                        const auto k = 3 * p + c;
                        const Real v = value[c] * inv, step = v - out.mean[k];
                        out.mean[k] += step / (rep + 1);
                        out.error[k] += step * (v - out.mean[k]);
                        if (rep + 1 == out.reps && rep > 0) {
                            out.error[k] = std::sqrt(std::max(Real(0), out.error[k]) / rep / out.reps);
                        }
                    }
                }
                if (query_counts()) {
                    std::printf(
                        "SHARED_COUNTS rep=%d sites=%zu primary=%ld secondary=%ld fallback=%ld visited=%ld used=%ld\n",
                        rep, size, primary, secondary, miss, visited, used);
                }
            }
        }
    }  // namespace

    LookupPicture lookup_render(const Reader& reader, const Carrier& carrier, const CarryCamera& camera, int lattice,
                                int reps, PencilMode mode) {
        LookupPicture out;
        out.width = camera.width;
        out.height = camera.height;
        out.lattice = lattice;
        out.reps = reps;
        // The lattice of lines: the camera at `lattice` times the pixels, its pixel centres.
        CarryCamera fine = camera;
        fine.width = camera.width * lattice;
        fine.height = camera.height * lattice;
        std::vector<RegionEntry> entries;
        std::vector<int> field_only;
        read2::Timer camera_clock;
        if (mode == PencilMode::RASTER) {
            if (read2::enabled() && reader.split_flight()) {
                CameraRegions regions{fine, entries};
                out.map = read2::Raster{}.build(carrier, camera_pencil(fine), &out.map_counts, &regions);
            } else {
                out.map = raster_camera(carrier, fine, &out.map_counts, &entries);
            }
        } else {
            out.map = make_map(carrier, camera_pencil(fine), mode, &out.map_counts, true);
            for (int c = 0; c < carrier.count(); ++c) {
                if (carrier.cell(c).rays.present() && reader.ends_on_faces(c)) {
                    field_only.push_back(c);
                }
            }
        }
        camera_clock.lap(read2::camera_ms);
        report_queries("camera");
        out.stats.primary_walks += out.map_counts.traced_points + out.map_counts.merged_lines;
        const int n = camera.width * camera.height;
        const std::size_t cells = static_cast<std::size_t>(3 * n);
        out.mean.assign(cells, 0.0);
        out.error.assign(cells, 0.0);
        out.delta.assign(cells, 0.0);
        out.span.assign(cells, 0.0);
        out.path.assign(static_cast<std::size_t>(n), 0);
        out.cell.assign(static_cast<std::size_t>(n), -1);
        out.value.assign(cells, 0.0);
        out.carried.assign(cells, 0.0);
        out.row_sum.assign(cells, 0.0);
        // The sky's beams are proven in bulk for the lines' first events, before the lines are read (7.3).
        const Reader::SkyFirstEvents sky = reader.certify_first_events(
            fine.width * fine.height,
            [&](int q) {
                return meeting_of(reader, carrier, out.map, field_only, entries, q, fine.position,
                                  fine.direction(q % fine.width, q / fine.width));
            },
            &out.stats);
        if (reader.split_flight() || (reader.spatial() && (!reader.chart_read() || reader.hybrid()))) {
            spatial_pass(reader, carrier, fine, field_only, entries, sky, out);
            return out;
        }
        if (reader.shared()) {
            shared_pass(reader, carrier, fine, field_only, entries, sky, out);
            return out;
        }
        const int sub = lattice * lattice;
#pragma omp parallel
        {
            ReadStats local, repeated;
            long lines = 0, repeats = 0;
#pragma omp for schedule(dynamic, 8)
            for (int p = 0; p < n; ++p) {
                const int i = p % camera.width, j = p / camera.width;
                std::vector<Colour> by_rep(static_cast<std::size_t>(reps), Colour{});
                Colour delta{}, span{}, value{}, carried{}, row_sum{};
                bool random = false;
                const long used = local.observation_used;
                const long lookups = local.lookup_events, fallbacks = local.fallback_events, faces = local.table_reads,
                           walked = local.walked_from_camera;
                for (int b = 0; b < lattice; ++b) {
                    for (int a = 0; a < lattice; ++a) {
                        const int I = i * lattice + a, J = j * lattice + b;
                        const int q = J * fine.width + I;
                        const Vec3 d = fine.direction(I, J);
                        FirstMeeting m = meeting_of(reader, carrier, out.map, field_only, entries, q, fine.position, d);
                        m.sky = sky.event(q);
                        LookupTally t0;
                        const Colour v0 = reader.sample_meeting(m, static_cast<std::uint64_t>(q), 0, &local, &t0);
                        lines += 1;
                        if (a == 0 && b == 0) {
                            out.cell[static_cast<std::size_t>(p)] = m.cell;
                        }
                        by_rep[0] = by_rep[0] + v0;
                        // Decompose the same mean that the picture publishes. A deterministic
                        // line is reused by every repetition, so give it full weight once.
                        const Real share = t0.random ? Real(1) / reps : Real(1);
                        const auto record = [&](const LookupTally& t) {
                            delta = delta + share * t.delta;
                            span = span + share * t.span;
                            value = value + share * t.value;
                            carried = carried + share * t.carried;
                            row_sum = row_sum + share * t.row_sum;
                        };
                        record(t0);
                        random = random || t0.random;
                        for (int r = 1; r < reps; ++r) {
                            if (t0.random) {
                                LookupTally tr;
                                by_rep[static_cast<std::size_t>(r)] =
                                    by_rep[static_cast<std::size_t>(r)] +
                                    reader.sample_meeting(m, static_cast<std::uint64_t>(q), r, &repeated, &tr);
                                record(tr);
                                repeats += 1;
                            } else {
                                by_rep[static_cast<std::size_t>(r)] = by_rep[static_cast<std::size_t>(r)] + v0;
                            }
                        }
                    }
                }
                const Real inv = 1.0 / static_cast<Real>(sub);
                // Centred second moment. A shifted rule can return identical light on
                // every repetition; avoid subtracting two large, nearly equal moments.
                Colour mean{}, m2{};
                int count = 0;
                for (const Colour& c : by_rep) {
                    const Colour v = inv * c;
                    const Colour step = v - mean;
                    ++count;
                    mean = mean + (Real(1) / count) * step;
                    m2 = m2 + step * (v - mean);
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const std::size_t k = static_cast<std::size_t>(3 * p + ch);
                    Real se = 0.0;
                    if (random && reps > 1) {
                        const Real var = std::max<Real>(0.0, m2[ch] / (reps - 1));
                        se = std::sqrt(var / reps);
                    }
                    out.mean[k] = mean[ch];
                    out.error[k] = se;
                    out.delta[k] = inv * delta[ch];
                    out.span[k] = inv * span[ch];
                    out.value[k] = inv * value[ch];
                    out.carried[k] = inv * carried[ch];
                    out.row_sum[k] = inv * row_sum[ch];
                }
                std::uint8_t bits = 0;
                bits |= local.lookup_events > lookups ? LookupPicture::LOOKUP : 0;
                bits |= local.fallback_events > fallbacks ? LookupPicture::LINES : 0;
                bits |= local.table_reads > faces ? LookupPicture::FACES : 0;
                bits |= local.walked_from_camera > walked ? LookupPicture::WALKED : 0;
                bits |= random ? LookupPicture::RANDOM : 0;
                bits |= local.observation_used > used ? LookupPicture::PREDICTED : 0;
                out.path[static_cast<std::size_t>(p)] = bits;
            }
#pragma omp critical
            {
                out.stats.add(local);
                out.repeated_stats.add(repeated);
                out.lines += lines;
                out.repeated_lines += repeats;
            }
        }
        return out;
    }

}  // namespace bolt
