#include "bolt/backend/solve/dark.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <vector>

#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    namespace {

        bool lit_colour(const Colour& c) {
            return c.x != 0.0 || c.y != 0.0 || c.z != 0.0;
        }

        // The global unknown of an element of a set of a cell.
        int unknown_of(const EntryNumbering& num, std::size_t cell, SetId set, int i) {
            switch (set.kind) {
                case SetKind::IN:
                    return num.in_global[cell][static_cast<std::size_t>(i)];
                case SetKind::OUT:
                    return num.out_global[cell][static_cast<std::size_t>(i)];
                default:
                    return num.private_first[cell][static_cast<std::size_t>(set.index)] + i;
            }
        }

        bool feeds(const Block& blk) {
            return blk.from.kind != SetKind::PRODUCT && blk.to.kind != SetKind::PRODUCT &&
                   blk.from.kind != SetKind::OUT && blk.to.kind != SetKind::IN;
        }

        // Whether a block of cell c is an edge set of the structure (a chosen cell's KEPT in-entry
        // blocks are the relation's).
        bool block_counts(const Block& blk, std::size_t c, const EntryRelation* relation) {
            return feeds(blk) &&
                   !(relation && relation->chosen(c) && blk.arrival == Arrival::KEPT && blk.from.kind == SetKind::IN);
        }

        // Calls edge(from, to) for every edge the cell's blocks hold (an APPLY block is one
        // `virtual` node, numbered from `next_virtual`: edges from each unknown it reads to it, and
        // from it to each unknown it writes).
        template <class Edge>
        void cell_edges(const Operators& ops, const EntryNumbering& num, const EntryRelation* relation, std::size_t c,
                        int next_virtual, Edge&& edge) {
            // Whether the cell is chosen does not change across its blocks: read it once.
            const bool chosen = relation && relation->chosen(c);
            for (const Block& blk : ops.parts[c]->blocks) {
                if (!feeds(blk) || (chosen && blk.arrival == Arrival::KEPT && blk.from.kind == SetKind::IN)) {
                    continue;
                }
                if (blk.format() == BlockFormat::APPLY) {
                    const int v = num.unknown_count + next_virtual++;
                    const auto count_of = [&](SetId s) {
                        return s.kind == SetKind::IN    ? static_cast<int>(num.in_global[c].size())
                               : s.kind == SetKind::OUT ? static_cast<int>(num.out_global[c].size())
                                                        : ops.parts[c]->sets[static_cast<std::size_t>(s.index)].count;
                    };
                    const int from_count = count_of(blk.from);
                    const int to_count = count_of(blk.to);
                    for (int i = 0; i < from_count; ++i) {
                        edge(unknown_of(num, c, blk.from, i), v);
                    }
                    for (int i = 0; i < to_count; ++i) {
                        edge(v, unknown_of(num, c, blk.to, i));
                    }
                    continue;
                }
                const bool private_exit = chosen && blk.from.kind == SetKind::PRIVATE && blk.to.kind == SetKind::OUT;
                const auto read = [&](const SparseBlock& t) {
                    for (std::size_t k = 0; k < t.vals.size(); ++k) {
                        const int to = unknown_of(num, c, blk.to, t.rows[k]);
                        // A chosen cell's exit of its private light that goes wholly on as lines
                        // (r = 1) leaves no field edge to the out-entry (H's rows stand for it).
                        if (private_exit && !(relation->scale_of(to) > 0.0)) {
                            continue;
                        }
                        if (lit_colour(t.vals[k])) {
                            edge(unknown_of(num, c, blk.from, t.cols[k]), to);
                        }
                    }
                };
                if (blk.format() == BlockFormat::SPARSE) {
                    read(std::get<SparseBlock>(blk.payload));
                } else {
                    read(triplets_of(blk));
                }
            }
        }

        // A graph by source node: start (nodes + 1 places) and the targets.
        struct Adjacency {
            std::vector<std::int64_t> start;
            std::vector<int> to;
        };

        // Counts, then fills (in parallel over `parts`, the targets of a node in any order): the
        // graph of the edges for_part(p, edge) calls for every part p.
        template <class ForPart> Adjacency adjacency(std::size_t nodes, int parts, ForPart&& for_part) {
            // Converting a dense or low-rank block to triplets can allocate. Catch
            // inside the OpenMP loop so the setup future can carry the failure.
            const auto visit_parts = [&](auto edge) {
                std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
                for (int p = 0; p < parts; ++p) {
                    try {
                        for_part(p, edge);
                    } catch (...) {
#pragma omp critical(bolt_dark_failure)
                        if (!failure) {
                            failure = std::current_exception();
                        }
                    }
                }
                if (failure) {
                    std::rethrow_exception(failure);
                }
            };
            Adjacency a;
            a.start.assign(nodes + 1, 0);
            visit_parts([&](int from, int) {
                std::atomic_ref<std::int64_t>(a.start[static_cast<std::size_t>(from) + 1])
                    .fetch_add(1, std::memory_order_relaxed);
            });
            for (std::size_t i = 0; i < nodes; ++i) {
                a.start[i + 1] += a.start[i];
            }
            a.to.resize(static_cast<std::size_t>(a.start[nodes]));
            std::vector<std::int64_t> fill(a.start.begin(), a.start.end() - 1);
            visit_parts([&](int from, int dst) {
                const std::int64_t at = std::atomic_ref<std::int64_t>(fill[static_cast<std::size_t>(from)])
                                            .fetch_add(1, std::memory_order_relaxed);
                a.to[static_cast<std::size_t>(at)] = dst;
            });
            return a;
        }

    }  // namespace

    struct DarkGraph {
        std::size_t nodes = 0;
        Adjacency blocks, transport;
        long edges = 0;
        double graph_ms = 0.0;
    };

    std::shared_ptr<const DarkGraph> dark_graph(const Operators& ops, const AssembledScene& scene,
                                                const EntryRelation* relation) {
        auto g = std::make_shared<DarkGraph>();
        const EntryNumbering& num = scene.numbering;
        const std::size_t unknowns = static_cast<std::size_t>(num.unknown_count);
        const int cells = static_cast<int>(ops.parts.size());
        const auto t_graph = std::chrono::steady_clock::now();
        // The virtual nodes of the APPLY blocks, numbered a cell after another.
        std::vector<int> virtual_first(static_cast<std::size_t>(cells) + 1, 0);
        for (int c = 0; c < cells; ++c) {
            int v = 0;
            if (ops.parts[static_cast<std::size_t>(c)]) {
                for (const Block& blk : ops.parts[static_cast<std::size_t>(c)]->blocks) {
                    v += block_counts(blk, static_cast<std::size_t>(c), relation) && blk.format() == BlockFormat::APPLY
                             ? 1
                             : 0;
                }
            }
            virtual_first[static_cast<std::size_t>(c) + 1] = virtual_first[static_cast<std::size_t>(c)] + v;
        }
        const std::size_t nodes = unknowns + static_cast<std::size_t>(virtual_first.back());
        // The cells' blocks by source; the relation is read by its rows (already by source); the
        // transport (the hand-over and the table) by its out-entry.
        g->blocks = adjacency(nodes, cells, [&](int c, auto&& edge) {
            if (ops.parts[static_cast<std::size_t>(c)]) {
                cell_edges(ops, num, relation, static_cast<std::size_t>(c), virtual_first[static_cast<std::size_t>(c)],
                           edge);
            }
        });
        const Triplets* tables[2] = {&scene.handover, &scene.table.G};
        constexpr int CHUNK = 1 << 16;
        std::vector<std::array<std::size_t, 3>> chunks;  // (table, begin, end)
        for (int t = 0; t < 2; ++t) {
            for (std::size_t b = 0; b < tables[t]->vals.size(); b += CHUNK) {
                chunks.push_back({static_cast<std::size_t>(t), b, std::min(tables[t]->vals.size(), b + CHUNK)});
            }
        }
        g->transport = adjacency(nodes, static_cast<int>(chunks.size()), [&](int p, auto&& edge) {
            const auto& [t, b, e] = chunks[static_cast<std::size_t>(p)];
            const Triplets& tr = *tables[t];
            for (std::size_t k = b; k < e; ++k) {
                if (tr.vals[k] != 0.0) {
                    edge(tr.cols[k], tr.rows[k]);
                }
            }
        });
        long edges = static_cast<long>(g->blocks.to.size() + g->transport.to.size());
        const int relation_rows = relation ? relation->unknowns : 0;
        if (relation) {
#pragma omp parallel for schedule(static) reduction(+ : edges)
            for (int in = 0; in < relation_rows; ++in) {
                for (int k = relation->row_start[static_cast<std::size_t>(in)];
                     k < relation->row_start[static_cast<std::size_t>(in) + 1]; ++k) {
                    edges += lit_colour(relation->row_weight[static_cast<std::size_t>(k)]) ? 1 : 0;
                }
            }
        }
        g->nodes = nodes;
        g->edges = edges;
        g->graph_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_graph).count();
        return g;
    }

    DarkSet dark_unknowns(const Operators& ops, const AssembledScene& scene, const std::vector<Colour>& rhs,
                          const std::vector<Colour>& laid_in, const EntryRelation* relation) {
        return dark_unknowns(*dark_graph(ops, scene, relation), ops, scene, rhs, laid_in, relation);
    }

    DarkSet dark_unknowns(const DarkGraph& graph, const Operators&, const AssembledScene& scene,
                          const std::vector<Colour>& rhs, const std::vector<Colour>& laid_in,
                          const EntryRelation* relation) {
        const EntryNumbering& num = scene.numbering;
        const std::size_t unknowns = static_cast<std::size_t>(num.unknown_count);
        const std::size_t nodes = graph.nodes;
        const Adjacency& blocks = graph.blocks;
        const Adjacency& transport = graph.transport;
        const long edges = graph.edges;
        const int relation_rows = relation ? relation->unknowns : 0;
        // The reachability from the sources, a level at a time (the set reached is the same in any
        // order).
        std::vector<char> lit(nodes, 0);
        std::vector<int> frontier;
        for (std::size_t k = 0; k < unknowns; ++k) {
            if (lit_colour(rhs[k]) || lit_colour(laid_in[k])) {
                lit[k] = 1;
                frontier.push_back(static_cast<int>(k));
            }
        }
        const auto visit = [&](int n, auto&& light) {
            const std::size_t i = static_cast<std::size_t>(n);
            for (std::int64_t k = blocks.start[i]; k < blocks.start[i + 1]; ++k) {
                light(blocks.to[static_cast<std::size_t>(k)]);
            }
            for (std::int64_t k = transport.start[i]; k < transport.start[i + 1]; ++k) {
                light(transport.to[static_cast<std::size_t>(k)]);
            }
            if (n < relation_rows) {
                for (int k = relation->row_start[i]; k < relation->row_start[i + 1]; ++k) {
                    if (lit_colour(relation->row_weight[static_cast<std::size_t>(k)])) {
                        light(relation->row_out[static_cast<std::size_t>(k)]);
                    }
                }
            }
        };
        const auto t_walk = std::chrono::steady_clock::now();
        std::vector<int> next;
        int levels = 0;
        while (!frontier.empty()) {
            next.clear();
            ++levels;
            if (frontier.size() < 32768) {
                for (const int n : frontier) {
                    visit(n, [&](int t) {
                        if (!lit[static_cast<std::size_t>(t)]) {
                            lit[static_cast<std::size_t>(t)] = 1;
                            next.push_back(t);
                        }
                    });
                }
            } else {
                std::exception_ptr failure;
#pragma omp parallel
                {
                    std::vector<int> mine;
                    std::exception_ptr local_failure;
#pragma omp for schedule(dynamic, 256) nowait
                    for (std::size_t f = 0; f < frontier.size(); ++f) {
                        if (local_failure) {
                            continue;
                        }
                        try {
                            visit(frontier[f], [&](int t) {
                                char& l = lit[static_cast<std::size_t>(t)];
                                if (!std::atomic_ref<char>(l).load(std::memory_order_relaxed) &&
                                    !std::atomic_ref<char>(l).exchange(1, std::memory_order_relaxed)) {
                                    mine.push_back(t);
                                }
                            });
                        } catch (...) {
                            local_failure = std::current_exception();
                        }
                    }
#pragma omp critical(bolt_dark_frontier)
                    {
                        if (!failure) {
                            failure = local_failure;
                        }
                        if (!failure) {
                            try {
                                next.insert(next.end(), mine.begin(), mine.end());
                            } catch (...) {
                                failure = std::current_exception();
                            }
                        }
                    }
                }
                if (failure) {
                    std::rethrow_exception(failure);
                }
            }
            frontier.swap(next);
        }
        {
            const auto now = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::printf("DARK_TIMES graph_ms=%.1f walk_ms=%.1f levels=%d edges=%ld\n", graph.graph_ms, ms(t_walk, now),
                        levels, edges);
        }
        DarkSet out;
        out.edges = edges;
        out.dark.assign(unknowns, 0);
        const std::size_t entries = static_cast<std::size_t>(num.entry_count);
        for (std::size_t k = 0; k < unknowns; ++k) {
            out.dark[k] = lit[k] ? 0 : 1;
            if (out.dark[k]) {
                (k < entries ? out.dark_entries : out.dark_private) += 1;
            }
        }
        return out;
    }

}  // namespace bolt
