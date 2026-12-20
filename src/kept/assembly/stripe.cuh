// Each lane owns one column of the short-hit arrays. Long lists grow
// geometrically in the same arrays. Their links are private to that lane.
struct Stripes {
    int *pieces, *links;
    Real *mass, *x, *y;
    int slots;
};
struct Stripe {
    static constexpr int head = 16;
    Stripes s;
    int lane, stride;
    int* allocated;
    int block[8]; // 16,32,...,2048
    static_assert(hits == head << 8);
    BOLT_HOST_DEVICE static int level(int i) {
#ifdef __CUDA_ARCH__
        return 31 - __clz(i);
#else
        int k = 0;
        while (i >>= 1) ++k;
        return k;
#endif
    }
    BOLT_HOST_DEVICE int index(int i) const {
        return i < head ? lane + stride * i : block[level(i) - 4] + i;
    }
    BOLT_HOST_DEVICE Hit load(int i) const {
        int j = index(i);
        return {s.pieces[j], s.mass[j], {s.x[j], s.y[j]}};
    }
    BOLT_HOST_DEVICE void store(int i, Hit h) {
        int j = index(i);
        s.pieces[j] = h.piece;
        s.mass[j] = h.mass;
        s.x[j] = h.offset.x;
        s.y[j] = h.offset.y;
    }
    BOLT_HOST_DEVICE int& link(int i) const { return s.links[index(i)]; }
    BOLT_HOST_DEVICE bool push(int i, Hit h) {
        if (i == hits) return false;
        if (i >= head && !(i & (i - 1))) {
#ifdef __CUDA_ARCH__
            int base = stride * head + atomicAdd(allocated, i);
            if (base + i > s.slots) return false;
            block[level(i) - 4] = base - i;
#else
            return false;
#endif
        }
        store(i, h);
        return true;
    }
};
