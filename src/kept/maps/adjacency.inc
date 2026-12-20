// Group edges by an unordered pair of endpoints. Slots contain edge numbers
// only. Full coordinate equality resolves collisions and non-manifold edges.
// Signed zeros must reach the same bucket.
Adjacency parallel_adjacency(const std::vector<Flat>& triangles) {
    const int n = int(triangles.size()) * 3;
    Adjacency out;
    out.neighbour.resize(triangles.size(), {-1, -1, -1});
    const auto hash = [](Vec3 p) {
        const auto word = [](Real x) {
            using Bits = std::conditional_t<sizeof(Real) == 4, uint32_t, uint64_t>;
            return x == 0 ? uint64_t(0) : uint64_t(std::bit_cast<Bits>(x));
        };
        return mix64(word(p.x) ^ mix64(word(p.y) ^ mix64(word(p.z))));
    };
    const auto vertex = [&](int e, int k) { return triangles[e / 3].w[(e % 3 + k) % 3]; };
    const size_t capacity = std::bit_ceil(size_t(n) + 1);
    std::vector<int> head(capacity, -1), next(n), bucket(n);
    long edges = 0, shared = 0;
#pragma omp parallel for schedule(static) reduction(+ : edges)
    for (int e = 0; e < n; ++e) {
        Vec3 a = vertex(e, 0), b = vertex(e, 1);
        if (same(a, b)) {
            bucket[e] = -1;
            continue;
        }
        ++edges;
        int slot = int((hash(a) ^ hash(b)) & (capacity - 1));
        bucket[e] = slot;
        next[e] = std::atomic_ref<int>(head[slot]).exchange(e, std::memory_order_relaxed);
    }
#pragma omp parallel for schedule(static) reduction(+ : shared)
    for (int e = 0; e < n; ++e) {
        if (bucket[e] < 0)
            continue;
        Vec3 a = vertex(e, 0), b = vertex(e, 1);
        int other = -1;
        for (int h = head[bucket[e]]; h >= 0; h = next[h]) {
            if (h == e)
                continue;
            Vec3 x = vertex(h, 0), y = vertex(h, 1);
            if (same(a, x) && same(b, y)) {
                other = -1;
                break;
            }
            if (same(a, y) && same(b, x)) {
                if (other != -1) {
                    other = -1;
                    break;
                }
                other = h / 3;
            }
        }
        if (other >= 0) {
            out.neighbour[e / 3][e % 3] = other;
            ++shared;
        }
    }
    out.edges = edges;
    out.shared = shared;
    return out;
}
