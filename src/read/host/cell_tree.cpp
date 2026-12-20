#include "src/read/host/cell_tree.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <thread>

#include "src/read/host/scene_view.hpp"

namespace bcu {

    namespace {

        constexpr int LEAF_SIZE = 4;

        struct Builder {
            const float* p;  // the triangles of the cell, 9 floats a piece
            std::vector<int>* order;
            std::vector<float>* box;
            std::vector<int>* node;
            int order_base, node_base;
            std::vector<int> items;  // the piece numbers (in the cell) being split

            // The node over items[begin, end); returns its number in the cell.
            int make(int begin, int end) {
                const int id = static_cast<int>(node->size() / 4) - node_base;
                node->insert(node->end(), {-1, -1, 0, 0});
                box->insert(box->end(), 6, 0.0f);
                float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
                float clo[3] = {1e30f, 1e30f, 1e30f}, chi[3] = {-1e30f, -1e30f, -1e30f};
                for (int k = begin; k < end; ++k) {
                    const float* t = p + 9 * static_cast<std::size_t>(items[static_cast<std::size_t>(k)]);
                    float c[3] = {0.0f, 0.0f, 0.0f};
                    for (int v = 0; v < 3; ++v) {
                        for (int a = 0; a < 3; ++a) {
                            lo[a] = std::min(lo[a], t[3 * v + a]);
                            hi[a] = std::max(hi[a], t[3 * v + a]);
                            c[a] += t[3 * v + a];
                        }
                    }
                    for (int a = 0; a < 3; ++a) {
                        clo[a] = std::min(clo[a], c[a]);
                        chi[a] = std::max(chi[a], c[a]);
                    }
                }
                const std::size_t at = static_cast<std::size_t>(node_base + id);
                for (int a = 0; a < 3; ++a) {
                    (*box)[6 * at + static_cast<std::size_t>(a)] = lo[a];
                    (*box)[6 * at + 3 + static_cast<std::size_t>(a)] = hi[a];
                }
                if (end - begin <= LEAF_SIZE) {
                    (*node)[4 * at + 2] = static_cast<int>(order->size()) - order_base;
                    (*node)[4 * at + 3] = end - begin;
                    for (int k = begin; k < end; ++k) {
                        order->push_back(items[static_cast<std::size_t>(k)]);
                    }
                    return id;
                }
                // Split the triangles by their centres at the median of the longest side of the centres' box.
                int axis = 0;
                for (int a = 1; a < 3; ++a) {
                    if (chi[a] - clo[a] > chi[axis] - clo[axis]) {
                        axis = a;
                    }
                }
                const auto centre = [&](int piece) {
                    const float* t = p + 9 * static_cast<std::size_t>(piece);
                    return t[axis] + t[3 + axis] + t[6 + axis];
                };
                const int middle = begin + (end - begin) / 2;
                std::nth_element(items.begin() + begin, items.begin() + middle, items.begin() + end, [&](int a, int b) {
                    const float ca = centre(a), cb = centre(b);
                    return ca != cb ? ca < cb : a < b;
                });
                const int left = make(begin, middle);
                const int right = make(middle, end);
                (*node)[4 * at] = left;
                (*node)[4 * at + 1] = right;
                return id;
            }
        };

        // A big cell is built by tasks: the top of the tree (the splits of the ranges larger than TASK_ITEMS, made as the recursion makes them, the two halves of a split
        // beside each other once the range is large), then each range of TASK_ITEMS or fewer pieces, a subtree of its own, by the threads; the subtrees are put into the
        // cell's arrays in the order the recursion would have made them (a subtree's numbers shifted by what came before), so the tree is the one the recursion makes.
        constexpr int TASK_ITEMS = 8192;
        
        struct Top {
            float lo[3], hi[3];
            std::unique_ptr<Top> left, right;
            int begin = 0, end = 0;  // a subtree's range (no children)
            CellTreeData tree;       // ... and the subtree, numbered from 0
        };

        // The cells' pieces and their subtrees, kept while the threads make the subtrees of all the big cells together.
        struct BigCell {
            const float* p = nullptr;
            std::vector<int> items;
            std::unique_ptr<Top> root;
            std::vector<Top*> tasks;  // the subtrees, in the recursion's order
        };

        // The top of the tree of one big cell (one thread a cell), and its list of subtrees.
        void prepare_big_cell(BigCell* cell) {
            const float* p = cell->p;
            std::vector<int>& items = cell->items;
            std::function<std::unique_ptr<Top>(int, int)> split = [&](int begin, int end) -> std::unique_ptr<Top> {
                auto node = std::make_unique<Top>();
                node->begin = begin;
                node->end = end;
                if (end - begin <= TASK_ITEMS) {
                    return node;
                }
                float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
                float clo[3] = {1e30f, 1e30f, 1e30f}, chi[3] = {-1e30f, -1e30f, -1e30f};
                for (int k = begin; k < end; ++k) {
                    const float* t = p + 9 * static_cast<std::size_t>(items[static_cast<std::size_t>(k)]);
                    float c[3] = {0.0f, 0.0f, 0.0f};
                    for (int v = 0; v < 3; ++v) {
                        for (int a = 0; a < 3; ++a) {
                            lo[a] = std::min(lo[a], t[3 * v + a]);
                            hi[a] = std::max(hi[a], t[3 * v + a]);
                            c[a] += t[3 * v + a];
                        }
                    }
                    for (int a = 0; a < 3; ++a) {
                        clo[a] = std::min(clo[a], c[a]);
                        chi[a] = std::max(chi[a], c[a]);
                    }
                }
                int axis = 0;
                for (int a = 1; a < 3; ++a) {
                    if (chi[a] - clo[a] > chi[axis] - clo[axis]) {
                        axis = a;
                    }
                }
                const int middle = begin + (end - begin) / 2;
                {
                    // (the centres once, in a run of memory: the same order of comparisons, so the same arrangement)
                    std::vector<std::pair<float, int>> keyed(static_cast<std::size_t>(end - begin));
                    for (int k = begin; k < end; ++k) {
                        const int piece = items[static_cast<std::size_t>(k)];
                        const float* t = p + 9 * static_cast<std::size_t>(piece);
                        keyed[static_cast<std::size_t>(k - begin)] = {t[axis] + t[3 + axis] + t[6 + axis], piece};
                    }
                    std::nth_element(keyed.begin(), keyed.begin() + (middle - begin), keyed.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                        return a.first != b.first ? a.first < b.first : a.second < b.second;
                    });
                    for (int k = begin; k < end; ++k) {
                        items[static_cast<std::size_t>(k)] = keyed[static_cast<std::size_t>(k - begin)].second;
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    node->lo[a] = lo[a];
                    node->hi[a] = hi[a];
                }
                node->left = split(begin, middle);
                node->right = split(middle, end);
                return node;
            };
            cell->root = split(0, static_cast<int>(items.size()));
            std::function<void(Top*)> collect = [&](Top* n) {
                if (!n->left) {
                    cell->tasks.push_back(n);
                    return;
                }
                collect(n->left.get());
                collect(n->right.get());
            };
            collect(cell->root.get());
        }

        void build_subtree(const BigCell& cell, Top& t) {
            Builder b{cell.p, &t.tree.order, &t.tree.box, &t.tree.node, 0, 0, std::vector<int>(cell.items.begin() + t.begin, cell.items.begin() + t.end)};
            b.make(0, t.end - t.begin);
        }

        // The arrays of the cell in the recursion's order: a node, its left subtree, its right subtree.
        void assemble_big_cell(const BigCell& cell, CellTreeData* out) {
            std::function<int(const Top&)> put = [&](const Top& n) -> int {
                if (!n.left) {
                    const CellTreeData& t = n.tree;
                    const int node_base = static_cast<int>(out->node.size() / 4), order_base = static_cast<int>(out->order.size());
                    for (std::size_t k = 0; k < t.node.size() / 4; ++k) {
                        int rec[4] = {t.node[4 * k], t.node[4 * k + 1], t.node[4 * k + 2], t.node[4 * k + 3]};
                        if (rec[0] >= 0) {
                            rec[0] += node_base;
                            rec[1] += node_base;
                        } else {
                            rec[2] += order_base;  // (a leaf: its first place in the order)
                        }
                        out->node.insert(out->node.end(), rec, rec + 4);
                    }
                    out->box.insert(out->box.end(), t.box.begin(), t.box.end());
                    out->order.insert(out->order.end(), t.order.begin(), t.order.end());
                    return node_base;
                }
                const int id = static_cast<int>(out->node.size() / 4);
                out->node.insert(out->node.end(), {-1, -1, 0, 0});
                out->box.insert(out->box.end(), {n.lo[0], n.lo[1], n.lo[2], n.hi[0], n.hi[1], n.hi[2]});
                const int left = put(*n.left);
                const int right = put(*n.right);
                out->node[4 * static_cast<std::size_t>(id)] = left;
                out->node[4 * static_cast<std::size_t>(id) + 1] = right;
                return id;
            };
            put(*cell.root);
        }

    }  // namespace

    namespace {
    CellTreeData build_with(const DeviceContainer& c, const Sink* host, unsigned max_threads) {
        CellTreeData out;
        const auto T0 = std::chrono::steady_clock::now();
        // The three sections, from the host's own sections where the container was made from them (a sink), else brought down from the card.
        const auto host_of = [&](const char* name) -> const Buf* {
            if (host == nullptr) {
                return nullptr;
            }
            for (const auto& b : host->all()) {
                if (b->name == name) {
                    return b.get();
                }
            }
            return nullptr;
        };
        const Buf* first_host = host_of("piece.first");
        const Buf* corners_host = host_of("piece.p");
        const Buf* partial_host = host_of("piece.partial");
        const std::vector<int> first_down = first_host ? std::vector<int>() : download_ints(c, "piece.first");
        const std::vector<float> corners_down = corners_host ? std::vector<float>() : download_floats(c, "piece.p");
        const std::vector<std::uint8_t> partial_down = partial_host ? std::vector<std::uint8_t>() : download_section(c, c.by_name.at("piece.partial"));
        const int* first_ptr = first_host ? reinterpret_cast<const int*>(first_host->data()) : first_down.data();
        const std::size_t first_count = first_host ? first_host->size_bytes() / sizeof(int) : first_down.size();
        const float* corners_ptr = corners_host ? reinterpret_cast<const float*>(corners_host->data()) : corners_down.data();
        const std::uint8_t* partial_ptr = partial_host ? partial_host->data() : partial_down.data();
        struct FirstView { const int* p; std::size_t n; const int& operator[](std::size_t i) const { return p[i]; } std::size_t size() const { return n; } } first{first_ptr, first_count};
        struct Corners { const float* p; const float* data() const { return p; } } corners{corners_ptr};
        struct Partial { const std::uint8_t* p; const std::uint8_t& operator[](std::size_t i) const { return p[i]; } } partial{partial_ptr};
        const auto T1 = std::chrono::steady_clock::now();
        const std::size_t cells = first.size() - 1;
        out.first.assign(1, 0);
        out.order_first.assign(1, 0);
        // The cells are independent: each is built alone (its numbers are its own) by a few threads, and the pieces are joined in the order of the cells.
        std::vector<CellTreeData> per_cell(cells);
        const unsigned count = std::max(1u, std::min(max_threads, std::thread::hardware_concurrency()));
        // Runs fn(0 .. n-1) on the threads.
        const auto parallel = [&](std::size_t n, const std::function<void(std::size_t)>& fn) {
            std::atomic<std::size_t> next{0};
            const auto work = [&] {
                for (std::size_t k = next++; k < n; k = next++) {
                    fn(k);
                }
            };
            std::vector<std::thread> threads;
            for (unsigned i = 1; i < std::min<std::size_t>(count, n); ++i) {
                threads.emplace_back(work);
            }
            work();
            for (std::thread& t : threads) {
                t.join();
            }
        };
        const auto items_of = [&](std::size_t cell) {
            std::vector<int> items;
            for (int q = 0; q < first[cell + 1] - first[cell]; ++q) {
                if (partial[static_cast<std::size_t>(first[cell] + q)] == 0) {
                    items.push_back(q);
                }
            }
            return items;
        };
        // The big cells are built by tasks, the subtrees of all of them together; the others a thread each.
        std::vector<std::size_t> big, small;
        for (std::size_t cell = 0; cell < cells; ++cell) {
            (count > 1 && static_cast<std::size_t>(first[cell + 1] - first[cell]) > 4u * TASK_ITEMS ? big : small).push_back(cell);
        }
        std::vector<BigCell> big_cells(big.size());
        parallel(big.size(), [&](std::size_t k) {
            BigCell& b = big_cells[k];
            b.p = corners.data() + 9 * static_cast<std::size_t>(first[big[k]]);
            b.items = items_of(big[k]);
            if (!b.items.empty()) {
                prepare_big_cell(&b);
            }
        });
        std::vector<std::pair<std::size_t, Top*>> subtrees;
        for (std::size_t k = 0; k < big_cells.size(); ++k) {
            for (Top* t : big_cells[k].tasks) {
                subtrees.push_back({k, t});
            }
        }
        std::atomic<std::size_t> small_next{0};
        parallel(subtrees.size() + small.size(), [&](std::size_t k) {
            if (k < subtrees.size()) {
                build_subtree(big_cells[subtrees[k].first], *subtrees[k].second);
                return;
            }
            const std::size_t cell = small[k - subtrees.size()];
            CellTreeData& t = per_cell[cell];
            Builder b{corners.data() + 9 * static_cast<std::size_t>(first[cell]), &t.order, &t.box, &t.node, 0, 0, items_of(cell)};
            if (!b.items.empty()) {
                b.make(0, static_cast<int>(b.items.size()));
            }
        });
        parallel(big.size(), [&](std::size_t k) {
            if (!big_cells[k].items.empty()) {
                assemble_big_cell(big_cells[k], &per_cell[big[k]]);
            }
        });
        const auto T2 = std::chrono::steady_clock::now();
        if (std::getenv("BCU_CELL_TREE_CHECK") != nullptr) std::printf("CELL_TREE_PHASES download %.1f ms, build %.1f ms\n", std::chrono::duration<float, std::milli>(T1 - T0).count(), std::chrono::duration<float, std::milli>(T2 - T1).count());
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const CellTreeData& t = per_cell[cell];
            out.order.insert(out.order.end(), t.order.begin(), t.order.end());
            out.box.insert(out.box.end(), t.box.begin(), t.box.end());
            out.node.insert(out.node.end(), t.node.begin(), t.node.end());
            out.first.push_back(static_cast<int>(out.node.size() / 4));
            out.order_first.push_back(static_cast<int>(out.order.size()));
        }
        return out;
    }
    }  // namespace

    CellTreeData build_cell_tree(const DeviceContainer& c, const Sink* host) {
        const auto t0 = std::chrono::steady_clock::now();
        CellTreeData out = build_with(c, host, 16);
        const auto t1 = std::chrono::steady_clock::now();
        if (std::getenv("BCU_CELL_TREE_CHECK") != nullptr) {
            // The tree by tasks against the one the recursion makes on one thread.
            const CellTreeData one = build_with(c, host, 1);
            std::printf("CELL_TREE_TIMES by tasks %.1f ms, by one thread per cell %.1f ms\n", std::chrono::duration<float, std::milli>(t1 - t0).count(), std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t1).count());
            const bool same = one.order == out.order && one.box == out.box && one.node == out.node && one.first == out.first && one.order_first == out.order_first;
            std::printf("CELL_TREE_CHECK %zu nodes, %zu ordered pieces: %s\n", out.node.size() / 4, out.order.size(), same ? "identical" : "DIFFERENT");
        }
        return out;
    }

}  // namespace bcu
