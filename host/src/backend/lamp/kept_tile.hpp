#pragma once

#include "kept_wave.hpp"

namespace bolt::lamp_detail {
    struct Split {
        std::vector<HomeExit> pass;
        std::vector<Packet> first;
        Colour through{};
    };

    // A bounded block of columns. Consume the ENTER frontier before forming
    // the LEAVE frontier, whose flux depends on all siblings of the split.
    class SplitTile {
        Wave wave;
#ifdef BOLT_CUDA_KEPT
        std::unique_ptr<kept_gpu::Batch> geometry;
        std::vector<kept_gpu::Hit> home_hits, child_hits;
        std::vector<int> slots;
        size_t home_index = 0;
#endif
        std::vector<Split> splits;
        std::vector<size_t> start;
        std::vector<Seed> seeds;
        std::vector<const Packet*> children;
        std::vector<Colour> weights;
        size_t base = 0, next = 0, child_base = 0;
        size_t origin_base = 0, origin_step = 1;
        // Interleave spatially adjacent origins across blocks: a single
        // glossy patch can generate most of a cell's descendants.
        size_t origin(size_t slot) const { return origin_base + (slot - base) * origin_step; }
        static constexpr size_t limit = 16384;
        void load_children(int cell, const UnifiedCell& c) {
            child_base = next;
            wave.fill(cell, std::min(limit, children.size() - next), [&](int i) {
                const auto& p = *children[next + i];
                Line l;
                l.start = Line::Start::LEAVE;
                l.direction = c.placement.to_local_direction(p.direction);
                l.origin = c.placement.to_local(p.point);
                l.weight = weights[next + i];
                l.handle = p.handle;
                l.key = Follower::step_key(p.key, cell);
                return l;
            });
#ifdef BOLT_CUDA_KEPT
            if (geometry)
                wave.trace(c, next, children, *geometry, child_hits, slots);
#endif
        }

    public:
        SplitTile(WaveTables& t, const Carrier& carrier, const Channels& channels) : wave(t) {
            (void)carrier;
            (void)channels;
#ifdef BOLT_CUDA_KEPT
            if (t.geometry)
                geometry = std::make_unique<kept_gpu::Batch>(t.geometry.get(), carrier, channels);
#endif
        }
        bool enabled(int c) const { return wave.enabled(c); }
        Split& at(size_t w) { return splits[w - base]; }

        template <class Origins, class Columns, class Generate, class Survey>
        void prepare(Follower& f, int cell, const UnifiedCell& c, size_t begin, size_t end, size_t first, size_t step,
                     const Origins& origins, const Columns& columns, const std::vector<Colour>& tails,
                     Generate generate, Survey& survey, bool pilot, long& lines, long& answers, long long& dispatches) {
            splits.resize(end - begin);
            start.resize(end - begin + 1);
            base = begin;
            origin_base = first;
            origin_step = step;
            seeds.clear();
            children.clear();
            weights.clear();
            f.path = nullptr;
            long long reused = 0;
            for (size_t w = begin; w < end; ++w) {
                const auto& o = origins[origin(w)];
                auto& prefix = at(w);
                prefix.pass.clear();
                prefix.first.clear();
                prefix.through = {};
                start[w - begin] = seeds.size();
                if (o.set >= 0 || (!pilot && !survey.output.complete.empty() && survey.output.complete[origin(w)]))
                    continue;
                const Colour tail = tails[o.local];
                if (columns[o.local].empty() && tail.x == 0 && tail.y == 0 && tail.z == 0)
                    continue;
                if (!pilot && !survey.entries.empty() && survey.entries[o.global]) {
                    prefix = std::move(*survey.entries[o.global]);
                    survey.entries[o.global].reset();
                    ++reused;
                } else {
                    generate(o, [&](const Seed& x) { seeds.push_back(x); });
                }
            }
            survey.waves.reused += reused;
            start.back() = seeds.size();
            lines += static_cast<long>(seeds.size());
            for (size_t w = begin; w < end; ++w) {
                const auto& o = origins[origin(w)];
                if (o.set >= 0 || (!pilot && !survey.output.complete.empty() && survey.output.complete[origin(w)]))
                    continue;
                auto& prefix = at(w);
                if (start[w - begin] != start[w - begin + 1]) {
                    f.collect_home(&prefix.pass, &prefix.first);
                    for (size_t j = start[w - begin]; j < start[w - begin + 1]; ++j) {
                        if (j % limit == 0) {
                            wave.finish(f);
                            wave.fill(cell, std::min(limit, seeds.size() - j), [&](int i) {
                                const auto& seed = seeds[j + i];
                                Line l;
                                l.key = Follower::step_key(seed.key, cell);
                                l.face = seed.face;
                                l.st = seed.st;
                                l.direction =
                                    c.placement.to_local_direction(c.placement.to_world_direction(seed.direction));
                                l.weight = seed.weight;
                                return l;
                            });
                        }
                        const auto& seed = seeds[j];
                        wave.select(f, j % limit);
                        f.follow_enter(cell, seed.face, seed.st, seed.direction, seed.weight, seed.key);
                    }
                    prefix.through = f.take_kept_exit();
                    f.take_dropped();
                    if (pilot)
                        survey.save(o.global, prefix.pass, prefix.first, prefix.through);
                }
#ifdef BOLT_CUDA_KEPT
                if (geometry) {
                    for (const auto& x : prefix.pass) {
                        const auto d = x.turns ? c.placement.to_world_direction(x.local_direction) : x.p.direction;
                        geometry->channel(cell, x.face, x.st, x.p.point, d, x.p.key);
                    }
                }
#endif
                Colour sum{};
                for (const auto& p : prefix.first)
                    sum = sum + p.weight;
                for (const auto& p : prefix.first) {
                    children.push_back(&p);
                    const auto v = p.weight;
                    const Colour fraction{sum.x > 0 ? v.x / sum.x : Real(0), sum.y > 0 ? v.y / sum.y : Real(0),
                                          sum.z > 0 ? v.z / sum.z : Real(0)};
                    weights.push_back(tails[o.local] * fraction);
                }
            }
            wave.finish(f);
            f.collect_home(nullptr);
            const auto probes = f.take_ledger();
            dispatches += probes.dispatched;
            answers += probes.steps;
            next = 0;
#ifdef BOLT_CUDA_KEPT
            home_index = 0;
            if (geometry)
                geometry->run(home_hits);
#endif
        }

        void resume_home(Follower& f, const HomeExit& rec, Colour weight) {
#ifdef BOLT_CUDA_KEPT
            if (geometry)
                f.crossing = &home_hits.at(home_index++);
#endif
            f.resume_home(rec, weight);
#ifdef BOLT_CUDA_KEPT
            f.crossing = nullptr;
            f.meeting = nullptr;
#endif
        }

        void resume(Follower& f, int cell, const UnifiedCell& c, const Packet& child) {
            if (next % limit == 0) {
                wave.finish(f);
                load_children(cell, c);
            }
            if (children.at(next) != &child)
                throw std::logic_error("GPU_KEPT2 child order");
            wave.select(f, next - child_base);
#ifdef BOLT_CUDA_KEPT
            if (geometry && slots[next - child_base] >= 0)
                f.crossing = &child_hits.at(slots[next - child_base]);
#endif
            f.resume_first(child, weights[next++]);
#ifdef BOLT_CUDA_KEPT
            f.crossing = nullptr;
            f.meeting = nullptr;
#endif
            f.prepared = nullptr;  // the original cut can reject a prepared line
        }
        void finish(Follower& f) {
            wave.finish(f);
            if (next != children.size())
                throw std::logic_error("GPU_KEPT2 unfinished tile");
        }
    };
}  // namespace bolt::lamp_detail
