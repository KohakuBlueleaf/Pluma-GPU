#pragma once
#include "resident.hpp"
#include "templates.hpp"

namespace bolt::assembly2 {
    struct TableRows : Resident {
        bool active = false, direct = false;
        std::vector<int> starts;
        bool done(int p, int k) const { return active && answers[starts[p] + k].count >= 0; }

        // The host emulator uses the same projection and ordered summation
        // code, so it can check a snapshot on a machine without CUDA.
        void emulate(Scene scene, View v) {
            std::vector<std::vector<Line>> columns(answers.size());
#pragma omp parallel for schedule(dynamic)
            for (int sq = 0; sq < int(answers.size()); ++sq) {
                int begin = v.offsets[sq], end = v.offsets[sq + 1], count = end - begin;
                std::vector<LeafResult> results(count);
                std::vector<Group> groups(classes * count);
                std::vector<Block> blocks(8 * count);
                int used = 0;
                auto src = v.senders[v.roots[sq].piece];
                auto range = v.lists[sq];
                Hit tmp[hits];
                int links[hits];
                for (int i = 0; i < count; ++i) {
                    auto& result = results[i];
                    auto& r = result.r;
                    r.groupStart = i * classes;
                    const auto& a = v.patterns[(~v.items[begin + i].patch) / 2];
                    Query q{rotate(src.frame, a.local), range.first, range.first + range.count};
                    HitList h{tmp, tmp + HitList::common, 1, nullptr, 0, {}};
                    if (!evaluate(scene, src, q, v.faces, r, h, groups.data() + r.groupStart) ||
                        !project_terms(v, a, src.frame, q.d, tmp, result, {blocks.data(), &used, int(blocks.size())},
                                       links))
                        r.count = -1;
                }
                Line table[hashSize];
                for (auto& line : table)
                    line.key = -1;
                auto& out = answers[sq];
                if (!finish_column(v, sq, begin, results.data(), groups.data(), blocks.data(), table, out))
                    out.count = -1;
                else
                    for (auto line : table)
                        if (line.key >= 0)
                            columns[sq].push_back(line);
            }
            for (int sq = 0; sq < int(answers.size()); ++sq) {
                if (gpu_default_on("BOLT_GPU_ASSEMBLY2_ORDERED"))
                    std::sort(columns[sq].begin(), columns[sq].end(),
                              [](const Line& x, const Line& y) { return x.key < y.key; });
                answers[sq].start = int(lines.size());
                lines.insert(lines.end(), columns[sq].begin(), columns[sq].end());
            }
            if (gpu_default_on("BOLT_GPU_ASSEMBLY2_ORDERED") && !lines.empty()) {
                ordered = std::shared_ptr<Line>(lines.data(), [](Line*) {});
                orderedCount = int(lines.size());
            }
        }

        template <class Templates, class Median, class Centroid>
        void run(Context& ctx, const Interface& itf, Templates& wave, int s, Median median, Centroid centroid) {
            if (!wave.active || !gpu_default_on("BOLT_GPU_ASSEMBLY2_ROWS"))
                return;
            for (int r = 0; r < int(itf.regions.size()); ++r)
                if (itf.K_of(r) != 4 || itf.n_of(r) > 8) {
                    std::fprintf(stderr, "ASSEMBLY2_ROWS fallback=projection_reuse\n");
                    return;
                }
            auto start = Context::Clock::now();
            auto& w = wave.w;
            starts = wave.starts;
            boundary = numerics().square_boundary;
            for (int r = 0; r < int(itf.regions.size()); ++r)
                for (int f = 0; f < itf.face_count(r); ++f)
                    frames.push_back(itf.regions[r].frame(f));
            int P = int(itf.pieces.size());
            senders.resize(P);
            targets.resize(P);
            lists.swap(wave.ranges);
            auto& staging = wave.staging;
#pragma omp parallel for schedule(dynamic)
            for (int p = 0; p < P; ++p) {
                const auto& piece = itf.pieces[p];
                int face = itf.face_index(piece.cell, piece.face);
                targets[p] = {itf.piece_entry_start[p], face};
                if (starts[p] == starts[p + 1])
                    continue;
                Vec2 centre{};
                Real total = 0;
                for (const auto& poly : piece.polygons) {
                    Vec2 c;
                    auto a = centroid(poly, &c);
                    total += a;
                    centre = centre + a * c;
                }
                if (total > 0)
                    centre = (1.f / total) * centre;
                senders[p] = {p, face, centre, median(piece.polygons), frames[face], numerics().channel_pad};
            }
            std::size_t faceCount = 0;
            for (auto& part : staging)
                faceCount += part.size();
            faces.reserve(faceCount);
            for (int p = 0; p < P; ++p) {
                for (int i = starts[p]; i < starts[p + 1]; ++i)
                    lists[i].first += int(faces.size());
                faces.insert(faces.end(), staging[p].begin(), staging[p].end());
            }
            staging.clear();
            // Projection directions depend only on the local template. Host
            // libm supplies the exact same sine and cosine as the reference.
            patterns.resize(wave.records.size());
            for (int i = 0; i < int(w.leafCount()); ++i)
                patterns[w.code(i) / 2].count = 1;
            Real keep = 1.f - numerics().strata_count_tie;
            auto cells = [&](Real width) { return std::max(1, int(std::ceil(s * width * 4 * keep))); };
            int total = 0;
            for (int i = 0; i < int(patterns.size()); ++i) {
                auto& a = patterns[i];
                if (!a.count)
                    continue;
                const auto& r = wave.records[i];
                a.first = total;
                a.local = r.geometry.local[0];
                a.weight = r.weight;
                a.divided = r.node.divided;
                for (int j = 0; j < r.geometry.n; ++j) {
                    auto rect = r.geometry.rects[j];
                    total += cells(rect.x1 - rect.x0) * cells(rect.y1 - rect.y0);
                }
                a.count = total - a.first;
            }
            samples.resize(total);
#pragma omp parallel for schedule(dynamic, 256)
            for (int i = 0; i < int(patterns.size()); ++i) {
                auto& a = patterns[i];
                if (!a.count)
                    continue;
                const auto& r = wave.records[i];
                Vec2 centre{Real((r.square % 4 + .5f) / 4), Real((r.square / 4 + .5f) / 4)};
                int next = a.first;
                for (int j = 0; j < r.geometry.n; ++j) {
                    auto rect = r.geometry.rects[j];
                    int nx = cells(rect.x1 - rect.x0), ny = cells(rect.y1 - rect.y0);
                    for (int y = 0; y < ny; ++y)
                        for (int x = 0; x < nx; ++x) {
                            Vec2 u{rect.x0 + (rect.x1 - rect.x0) * (x + .5f) / nx,
                                   rect.y0 + (rect.y1 - rect.y0) * (y + .5f) / ny};
                            Real weight = rect.share / Real(nx * ny);
                            auto d = square_to_disc(u);
                            samples[next++] = {{d.x, d.y, std::sqrt(std::max<Real>(0, 1 - d.x * d.x - d.y * d.y))},
                                               weight,
                                               u - centre};
                            a.moment = a.moment + weight * (u - centre);
                        }
                }
            }
            answers.resize(w.roots.size());
            auto ready = Context::Clock::now();
#ifdef BOLT_CUDA_ASSEMBLY
            if (ctx.device)
                rows(ctx.device.get(), w, wave.positions, *this);
            else
#endif
                emulate(ctx.geometry->view(), view(w, wave.positions));
            auto ended = Context::Clock::now();
            active = true;
            direct = ordered && gpu_default_on("BOLT_GPU_ASSEMBLY2_DIRECT");
            // Tiny exceptional batches have too little parallel work for
            // one launch per source. Use the shared ordered CPU evaluator.
            ctx.residual = gpu_default_on("BOLT_GPU_ASSEMBLY2_COMPACT");
            int fallback = 0, leaves = 0;
            for (int i = 0; i < int(answers.size()); ++i) {
                if (!w.invalid.empty() && w.invalid[i])
                    answers[i].count = -1;
                if (answers[i].count < 0) {
                    ++fallback;
                    leaves += wave.positions[i + 1] - wave.positions[i];
                }
            }
            ctx.queries += long(w.leafCount()) - leaves;
            ctx.batches += batches;
            std::fprintf(stderr,
                         "ASSEMBLY2_ROWS squares=%zu fallback=%d fallback_leaves=%d edges=%zu samples=%zu "
                         "stage_ms=%.3f run_ms=%.3f\n",
                         answers.size(), fallback, leaves, ordered ? size_t(orderedCount) : lines.size(),
                         samples.size(), std::chrono::duration<double, std::milli>(ready - start).count(),
                         std::chrono::duration<double, std::milli>(ended - ready).count());
        }

        // Entirely resident pieces need only the diagnostics and column
        // summaries. No second candidate query or leaf materialisation.
        template <class Templates, class Entries, class Moments>
        bool complete(int p, const Interface& itf, EmptyTable& t, EmptyTable::Counts& n, const Templates& wave,
                      Entries& edges, Moments& moments) {
            if (!direct)
                return false;
            for (int i = starts[p]; i < starts[p + 1]; ++i)
                if (answers[i].count < 0)
                    return false;
            for (int i = starts[p]; i < starts[p + 1]; ++i) {
                const auto& stats = wave.w.stats[i];
                n.visits += stats.visits;
                n.decision_lines += stats.lines;
                n.decision_finds += stats.finds;
                for (int j = wave.positions[i]; j < wave.positions[i + 1]; ++j) {
                    int code = wave.w.code(j);
                    if (code & 1) {
                        ++n.at_cap;
                        n.cap_weight += wave.records[code / 2].weight;
                    }
                }
                int k = i - starts[p];
                emit(p, k, itf.entry(p, SIDE_OUT, k), t, n, edges, moments, wave.positions[i + 1] - wave.positions[i]);
            }
            n.decision_centroids = n.decision_lines != 0;
            return true;
        }

        // One final layout conversion, in piece and square order. Only
        // exceptional columns have records in the host triplet vectors.
        template <class Edges, class Moments>
        void merge(const Interface& itf, EmptyTable& t, const Edges& edges, const Moments& moments) const {
            std::vector<size_t> offsets(starts.size());
            for (int p = 0; p < int(edges.size()); ++p) {
                size_t n = edges[p].vals.size();
                for (int i = starts[p]; i < starts[p + 1]; ++i)
                    n += std::max(answers[i].count, 0);
                offsets[p + 1] = offsets[p] + n;
            }
            t.G.rows.resize(offsets.back());
            t.G.cols.resize(offsets.back());
            t.G.vals.resize(offsets.back());
            t.M.resize(offsets.back());
#pragma omp parallel for schedule(static)
            for (int p = 0; p < int(edges.size()); ++p) {
                size_t pos = offsets[p], j = 0;
                const auto& b = edges[p];
                for (int i = starts[p]; i < starts[p + 1]; ++i) {
                    int col = itf.entry(p, SIDE_OUT, i - starts[p]);
                    const auto& a = answers[i];
                    if (a.count < 0) {
                        while (j < b.cols.size() && b.cols[j] == col) {
                            t.G.rows[pos] = b.rows[j];
                            t.G.cols[pos] = col;
                            t.G.vals[pos] = b.vals[j];
                            t.M[pos++] = moments[p][j++];
                        }
                        continue;
                    }
                    for (int k = 0; k < a.count; ++k) {
                        const auto& line = ordered.get()[a.start + k];
                        t.G.rows[pos] = line.key;
                        t.G.cols[pos] = col;
                        t.G.vals[pos] = line.v[0];
                        t.M[pos++] = {line.v[1], line.v[2], line.v[3], line.v[4]};
                    }
                }
            }
        }

        template <class Entries>
        bool emit(int p, int k, int col, EmptyTable& t, EmptyTable::Counts& n, Entries& edges,
                  std::vector<std::array<Real, 4>>& moments, int count) {
            if (!done(p, k))
                return false;
            const auto& a = answers[starts[p] + k];
            n.directions += count;
            n.strata += a.strata;
            n.strata_samples += a.strata != 0;
            n.faces_tested += a.tested;
            n.receivers += a.receivers;
            n.receivers_idle += a.idle;
            n.splits += a.splits;
            n.splits_idle += a.empty;
            n.piece_tests += a.tests;
            n.sub_directions += a.lookups;
            t.sink[col] = a.sink;
            t.lost[col] = a.lost;
            t.distance[col] = a.distance;
            t.spread[col] = a.spread;
            std::copy_n(a.sink_m, 4, t.sink_moment[col].begin());
            std::copy_n(a.lost_m, 4, t.lost_moment[col].begin());
            if (direct || !a.count)
                return true;
            auto first = (ordered ? ordered.get() : lines.data()) + a.start;
            if (!ordered)
                std::sort(first, first + a.count, [](auto& x, auto& y) { return x.key < y.key; });
            for (int i = 0; i < a.count; ++i) {
                auto& line = first[i];
                edges.rows.push_back(line.key);
                edges.cols.push_back(col);
                edges.vals.push_back(line.v[0]);
                moments.push_back({line.v[1], line.v[2], line.v[3], line.v[4]});
            }
            return true;
        }
    };
}  // namespace bolt::assembly2
