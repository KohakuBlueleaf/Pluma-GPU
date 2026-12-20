// Included after Reader::Packet and Reader::Run definitions. Save only the
// continuation stack, not a ReadStats or a callback closure per pixel.
void read2::Wave::sample(const Reader& reader, CameraBatch& camera, const std::vector<RegionEntry>* entries,
                         const CarryCamera& fine,
                         const Reader::SkyFirstEvents& sky, std::vector<SpatialSample>& samples, LookupPicture& out) {
    using Packet = Reader::Packet;
    using Run = Reader::Run;
    struct Pending : Lane {
        std::vector<Packet> stack;
        std::vector<Carrier::DirectionSample> directions;
        int excluded = -1;
        Vec3 origin{};
        int remaining = -1;
        bool predicted = false;
    };
    const int n = int(samples.size());
    auto& carrier = reader.carrier_;
    std::vector<Pending> pending(n);
    std::vector<kept_gpu::Query> queries(entries ? 0 : n);
    std::vector<Meeting> hits(n);
    std::vector<Seed> seeds(n);
    std::vector<Pixel> pixels(n);
    std::vector<int> offset(n + 1);
    Timer time;
    double setup = 0, root = 0, pack = 0, gpu = 0, tail = 0;
    auto device = make_wave(read_connect::Scene(carrier));
    if (entries) {
        std::vector<CameraRoot> projected(n);
        std::vector<unsigned char> faces(carrier.count());
        for (int c = 0; c < carrier.count(); ++c)
            faces[c] = reader.ends_on_faces(c) || meets_at_face(carrier.cell(c));
        camera_roots(device->geometry(), fine, out.map, *entries, faces, numerics().edge_depth_tolerance,
                     reader.options_.stream, projected.data(), hits.data(), seeds.data());
        camera.prepare(n, carrier.count(), [&](int i) {
            const auto& r = projected[i];
            out.cell[i] = r.cell;
            FirstMeeting m{fine.position, r.direction, r.cell, r.entered, r.face, r.st,
                           r.point, r.distance, out.map.origin_cell[0]};
            if (r.hinted) m.visibility_hint = out.map.hits[0][i].key;
            return m;
        });
    } else {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            out.cell[i] = camera.cell[i];
            if (camera.entered[i]) {
                auto& q = queries[i];
                q.cell = camera.cell[i];
                q.face = camera.face[i];
                q.st = camera.st[i];
                q.direction = carrier.cell(q.cell).placement.to_local_direction(camera.direction[i]);
            }
        }
        device->trace(queries.data(), n, hits.data(), seeds.data(), reader.options_.stream);
    }
#ifdef BOLT_READ2_RESIDENT
    const bool eligible = !answer_tap() && int(reader.flight_products_.size()) == carrier.count();
    const bool first = eligible && flag("BOLT_READ2_PRIMARY") && n && n <= 150000;
    std::vector<TailCell> tables;
    const bool use_tails =
        gpu_default_on("BOLT_READ2_TAIL") && eligible && reader.box_value_.empty() && reader.aniso_box_.empty();
    const bool compact = use_tails && gpu_default_on("BOLT_READ2_PIPE");
    std::future<std::vector<TailCell>> transfer;
    if (compact && !first)
        transfer = stage_radiance(carrier, reader.flight_products_);
    const bool area = compact && gpu_default_on("BOLT_READ2_AREA");
    const bool rough = area && gpu_default_on("BOLT_READ2_ROUGH");
    std::vector<AreaEvent> events(area ? n : 0);
    std::vector<Primary> roots;
    if (first) {
        tables = export_radiance(carrier, reader.flight_products_);
        roots.resize(n);
        primary_wave(tables, queries.data(), n, reader.options_.stream, reader.options_.shell > 1, roots.data());
    }
    int answered = 0, drawn = 0;
#endif
    time.lap(setup);
    if (entries)
        std::printf("READ2_ROOTS n=%d entered=%ld setup_ms=%.3f\n", n,
                    long(std::count(camera.entered.begin(), camera.entered.end(), 1)), setup);
    const auto record = [&](int i, ReadStats& stats, auto task) {
        const long lookups = stats.lookup_events, fallbacks = stats.fallback_events, faces = stats.table_reads,
                   walked = stats.walked_from_camera, draws = stats.area_draws;
        auto& s = samples[i];
        auto m = camera.get(i, fine.position, out.map.origin_cell[0]);
        m.sky = sky.event(i);
        Run r;
        r.receiver = &s;
        r.stats = &stats;
        r.lookup = true;
        r.meeting = &m;
        r.sky = m.sky.present() ? &m.sky : nullptr;
        r.tally = &s.tally;
        r.stream = seeds[i].stream;
        task(r, m, s, pending[i]);
        if (draws != stats.area_draws)
            s.tally.random = true;
        if (stats.lookup_events > lookups)
            out.path[i] |= LookupPicture::LOOKUP;
        if (stats.fallback_events > fallbacks)
            out.path[i] |= LookupPicture::LINES;
        if (stats.table_reads > faces)
            out.path[i] |= LookupPicture::FACES;
        if (stats.walked_from_camera > walked)
            out.path[i] |= LookupPicture::WALKED;
    };
    const bool detail = flag("BOLT_READ2_DETAIL");
    Costs before, after;
    int primary = 0;
#ifdef BOLT_READ2_RESIDENT
#pragma omp parallel reduction(+ : primary, answered, drawn)
#else
#pragma omp parallel reduction(+ : primary)
#endif
    {
        ReadStats local;
        Costs work;
        if (detail)
            costs = &work;
        Tick elapsed;
#pragma omp for schedule(dynamic, 16)
        for (int lane = 0; lane < n; ++lane) {
            int i = camera.cell_order[lane];
            record(i, local, [&](Run& r, const FirstMeeting& m, SpatialSample& s, Pending& p) {
                Packet q = reader.meeting_packet(m, r, &local);
                q.key = seeds[i].key;
                r.seed = &seeds[i];
                r.area = &p;
#ifdef BOLT_READ2_RESIDENT
                if (area) {
                    p.event = &events[i];
                    p.event->lines = int(rough);
                    p.pixel = i;
                }
#endif
                if (hits[i].valid) {
                    r.cached = &hits[i].value;
                    ++primary;
                }
#ifdef BOLT_READ2_RESIDENT
                if (first && roots[i].size)
                    r.primary = &roots[i];
#endif
                s.result = reader.run(q, r, false);
#ifdef BOLT_READ2_RESIDENT
                answered += r.primary_used;
                drawn += r.primary_draws;
#endif
                p.stack = std::move(r.stack);
                p.directions = std::move(r.directions);
                p.excluded = r.excluded;
                p.origin = r.origin;
            });
        }
        elapsed.charge(OTHER);
        costs = nullptr;
#pragma omp critical
        {
            out.stats.add(local);
            if (detail)
                before.add(work);
        }
    }
    time.lap(root);
    before.wave("root", root);
#ifdef BOLT_READ2_RESIDENT
    if (first && detail) {
        int reasons[7]{};
        for (const auto& row : roots)
            if (row.size)
                ++reasons[row.reason];
        std::printf("READ2_DRAWS decoded_no=%d handle=%d other_law=%d coated=%d shaded=%d retry=%d generated=%d\n",
                    reasons[0], reasons[1], reasons[2], reasons[3], reasons[4], reasons[5], reasons[6]);
    }
    if (first)
        std::printf("READ2_PRIMARY n=%d answers=%d draws=%d\n", n, answered, drawn);
#endif
    int pairs = 0;
    for (int i = 0; i < n; ++i) {
        offset[i + 1] = offset[i] + int(pending[i].stack.size());
        pixels[i] = {pairs, pairs + int(pending[i].pairs.size()), pending[i].after};
        pairs = pixels[i].end;
    }
    std::vector<Pair> draws(pairs);
    std::vector<signed char> pass(pairs);
    std::vector<Term> direct(n);
#ifndef BOLT_READ2_RESIDENT
    constexpr bool compact = false;
#endif
    queries.clear();
    if (!compact) {
        queries.resize(offset.back());
        hits.resize(offset.back());
    }
#ifdef BOLT_READ2_RESIDENT
    std::vector<Tail> tails;
    if (use_tails)
        tails.resize(offset.back());
    const bool rows = use_tails && flag("BOLT_READ2_ROWS") && !reader.options_.observation;
    const auto tail_of = [&](const Packet& child) {
        const bool field = rows && !child.ray_only && child.reader && child.pushes >= reader.options_.push;
        if (child.at == Packet::At::LEAVE && (child.ray_only || field) && !child.slots_only && !child.shell_pending &&
            !child.handle.collision && child.events < reader.options_.max_events &&
            largest(child.weight) > numerics().walk_cut_weight) {
            return Tail{child.point,
                        child.direction,
                        child.weight,
                        child.key,
                        child.handle.word[0],
                        child.cell,
                        reader.options_.max_steps - child.steps,
                        child.observe_broad > 0,
                        reader.empty_ < 0 || !carrier.cell(reader.empty_).rays.present() ||
                            !reader.counted(child, reader.empty_) ||
                            (child.mapped_taken && reader.lights_.mapped(reader.empty_)), field, child.connected};
        }
        return Tail{};
    };
#endif
    const auto make_query = [&](const Packet& child, kept_gpu::Query& q) {
        const auto& c = carrier.cell(child.cell);
        const int piece = c.rays.trace_start ? c.rays.trace_start(child.handle) : -1;
        if (piece < 0)
            return;
        q.cell = child.cell;
        q.piece = piece;
        q.point = c.placement.to_local(child.point);
        q.direction = c.placement.to_local_direction(child.direction);
    };
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        auto& p = pending[i];
        std::copy(p.pairs.begin(), p.pairs.end(), draws.begin() + pixels[i].first);
        // The packed array also supplies the rare host visibility replay.
        if (compact)
            std::vector<Pair>().swap(p.pairs);
        for (int k = offset[i]; k < offset[i + 1]; ++k) {
            const auto& child = p.stack[k - offset[i]];
            if (child.at != Packet::At::LEAVE)
                continue;
#ifdef BOLT_READ2_RESIDENT
            if (!tails.empty())
                tails[k] = tail_of(child);
#endif
            if (!compact)
                make_query(child, queries[k]);
        }
    }
    time.lap(pack);
#ifdef BOLT_READ2_RESIDENT
    if (transfer.valid())
        tables = transfer.get();
    if (tables.empty() && !tails.empty())
        tables = export_radiance(carrier, reader.flight_products_);
    if (rows)
        for (size_t i = 0; i < tables.size(); ++i) {
            const auto& names = reader.product_names_[i];
            const auto found = std::find(names.begin(), names.end(), ARRIVAL_FIELD);
            if (found != names.end())
                tables[i].arrival = int(found - names.begin());
        }
    const auto results = dispatch_tails(tables, device->geometry(), tails);
    // An ordinal stays associated with its LIFO position even when we
    // omit completed slots from the second geometry transfer.
    std::vector<int> slot;
    if (compact) {
        slot.resize(results.size());
        for (int i = 0; i < n; ++i) {
            for (int k = offset[i]; k < offset[i + 1]; ++k) {
                if (results[k].status == TailResult::Done)
                    continue;
                slot[k] = int(queries.size());
                const auto& child = pending[i].stack[k - offset[i]];
                auto& query = queries.emplace_back();
                if (child.at == Packet::At::LEAVE)
                    make_query(child, query);
            }
        }
        hits.resize(queries.size());
        std::printf("READ2_PIPE geometry=%zu/%zu\n", queries.size(), results.size());
    } else {
        for (int k = 0; k < int(results.size()); ++k)
            if (results[k].status == TailResult::Done)
                queries[k].cell = -1;
    }
#endif
    if (!queries.empty())
        device->trace(queries.data(), int(queries.size()), hits.data(), nullptr, 0);
    std::function<void(Pair*)> generate;
#ifdef BOLT_READ2_RESIDENT
    if (area) {
        generate = [&](Pair* buffer) { area_wave(device->geometry(), tables, events, buffer, pairs); };
        if (detail)
            std::printf("READ2_AREA deferred=%ld pairs=%d\n",
                        long(std::count_if(draws.begin(), draws.end(), [](const Pair& p){ return p.small < 0; })), pairs);
    }
#endif
    device->direct(draws.data(), pairs, pixels.data(), n, direct.data(), pass.data(), generate);
    time.lap(gpu);
    int children = 0, fallback = 0;
    // A sharp first response can resolve to a new camera event.
    // Suspend once at its first new ray lattice, preserving the original
    // stack underneath. Only that snapshot may consume the second wave.
#ifdef BOLT_READ2_RESIDENT
    const bool again = rows || (use_tails && !reader.options_.observation && flag("BOLT_READ2_DESCEND"));
    std::vector<int> extra_offset;
    std::vector<TailResult> extra;
#else
    constexpr bool again = false;
#endif
    for (int pass_index = 0; pass_index <= int(again); ++pass_index) {
        if (pass_index) {
#ifdef BOLT_READ2_RESIDENT
            extra_offset.resize(n + 1);
            tails.clear();
            for (int i = 0; i < n; ++i) {
                const auto& p = pending[i];
                if (p.remaining >= 0)
                    for (int k = p.remaining; k < int(p.stack.size()); ++k)
                        tails.push_back(tail_of(p.stack[k]));
                extra_offset[i + 1] = int(tails.size());
            }
            if (tails.empty())
                break;
            extra = dispatch_tails(tables, device->geometry(), tails);
#endif
        }
#pragma omp parallel reduction(+ : children, fallback)
        {
            ReadStats local;
            Costs work;
            if (detail)
                costs = &work;
            Tick elapsed;
#pragma omp for schedule(dynamic, 8)
            for (int lane = 0; lane < n; ++lane) {
                int i = camera.cell_order[lane];
                if (pass_index && pending[i].remaining < 0)
                    continue;
                record(i, local, [&](Run& r, const FirstMeeting&, SpatialSample& s, Pending& p) {
                    if (!pass_index && pixels[i].first != pixels[i].end) {
                        Colour light = direct[i].light;
                        if (direct[i].fallback) {
                            fallback += direct[i].fallback;
                            light = {};
                            for (int k = pixels[i].first; k < pixels[i].end; ++k) {
                                auto a = draws[k];
#ifdef BOLT_READ2_RESIDENT
                                if (a.small < 0) {
                                    Handle handle{};
                                    handle.lines = events[i].lines;
                                    std::copy_n(events[i].word, 4, handle.word.begin());
                                    const auto& cell = carrier.cell(a.cell);
                                    if (!sample_bin(a, [&](Vec3 point) {
                                            return cell.rays.kernel(handle, Toward{true, cell.placement.to_local(point)}).value;
                                        })) {
                                        light = light + a.before;
                                        continue;
                                    }
                                }
#endif
                                int choice = a.choose();
                                const Colour t = pass[k] < 0
                                                     ? general_transmittance(carrier, a.cell, a.origin,
                                                                             a.target[choice], a.target_cell, a.seed)
                                                     : Real(pass[k]) * Colour{1, 1, 1};
                                light = light + a.before;
                                light = light + a.contribution(choice) * t;
                            }
                            light = light + p.after;
                        }
                        s.result = s.result + light;
                        s.tally.carried = s.tally.carried + light;
                    }
                    r.stack = std::move(p.stack);
                    r.directions = std::move(p.directions);
                    r.origin = p.origin;
                    r.excluded = p.excluded;
                    int next = pass_index ? p.remaining : int(r.stack.size());
                    r.predicted = p.predicted;
#ifdef BOLT_READ2_RESIDENT
                    int saved = int(r.stack.size());
                    Part cause = UNKNOWN;
#endif
                    while (!r.stack.empty()) {
                        Packet q = r.stack.back();
                        const int depth = int(r.stack.size());
                        const int ordinal = depth == next ? offset[i] + --next : -1;
#ifdef BOLT_READ2_RESIDENT
                        if (again && !pass_index && ordinal < 0 && (q.ray_only || (rows && q.reader)) && q.at == Packet::At::LEAVE) {
                            p.stack = std::move(r.stack);
                            p.directions = std::move(r.directions);
                            p.origin = r.origin;
                            p.excluded = r.excluded;
                            p.predicted = r.predicted;
                            p.remaining = next;
                            break;
                        }
                        const TailResult* answer = nullptr;
                        if (ordinal >= 0 && !results.empty())
                            answer = &results[ordinal];
                        else if (pass_index && depth == saved && depth > p.remaining)
                            answer = &extra[extra_offset[i] + --saved - p.remaining];
                        if (answer && answer->status == TailResult::Done) {
                            const auto& t = *answer;
                            ++local.outgoing_walks;
                            local.steps += t.steps;
                            if (q.ray_only)
                                local.tail_steps += t.steps;
                            local.empty_stretches += t.empty;
                            if (t.items) {
                                if (q.ray_only) {
                                    s.continuation = s.continuation + (q.share * q.observe_broad) * t.value;
                                } else {
                                    ++local.reader_events;
                                    s.result = s.result + q.share * t.value;
                                    s.tally.row_sum = s.tally.row_sum + q.share * t.arrival;
                                    s.tally.span = s.tally.span + q.share * t.span;
                                }
                                ++local.lookup_events;
                                local.row_entries += t.items;
                                bump(local.lookup_by_cell, t.cell, carrier.count());
                            }
                            r.stack.pop_back();
                            continue;
                        }
#endif
                        if (ordinal >= 0) {
#ifdef BOLT_READ2_RESIDENT
                            if (detail && answer) {
                                cause = answer->status == TailResult::Skip ? (!q.ray_only ? SKIP_CAMERA : SKIP_OTHER)
                                      : answer->status == TailResult::Piece ? Part(int(PIECE) + int(tables.at(answer->cell).reason))
                                      : answer->status == TailResult::Branch ? BRANCH : UNKNOWN;
                            }
                            const auto& hit = hits[compact ? slot[ordinal] : ordinal];
#else
                        const auto& hit = hits[ordinal];
#endif
                            if (hit.valid) {
                                r.cached = &hit.value;
                                ++children;
                            }
                        }
                        r.stack.pop_back();
                        Tick child;
                        s.result = s.result + reader.run(q, r, false);
                        child.charge(CHILD);
#ifdef BOLT_READ2_RESIDENT
                        child.charge(cause);
#endif
                    }
                });
            }
            elapsed.charge(OTHER);
            costs = nullptr;
#pragma omp critical
            {
                out.stats.add(local);
                if (detail)
                    after.add(work);
            }
        }
    }
    time.lap(tail);
    after.wave("resume", tail);
    std::printf("READ2_WAVE pixels=%d root_geometry=%d children=%d child_geometry=%d direct=%d fallback=%d "
                "setup_ms=%.3f root_ms=%.3f pack_ms=%.3f gpu_ms=%.3f resume_ms=%.3f\n",
                n, primary, offset.back(), children, pairs, fallback, setup, root, pack, gpu, tail);
}
