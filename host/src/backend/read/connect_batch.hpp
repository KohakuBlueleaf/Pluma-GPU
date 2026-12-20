// Per-thread connection inputs for lookup_render's current block. The row
// summer does not own or read these records.
#pragma once

#include <memory>

#include "bolt/backend/carry/carrier.hpp"
#include "src/kept/field_read/connect_types.hpp"

namespace bolt {
    struct LookupPicture;
}

namespace bolt::read_connect {

    struct Ledger : Records {
        const std::vector<char>* area_only = nullptr;
        int pixel = -1;
        bool check = false;
        long long bad_skips = 0;
        long long slots = 0, area_skips = 0, surface = 0, field = 0;

        // A resumed walk can change threads. Record on the sample and
        // append once in pixel order when its row ledger is collected.
        Ledger sample(int p) const {
            Ledger s;
            s.area_only = area_only;
            s.check = check;
            s.pixel = p;
            return s;
        }
        void append(const Ledger& other);

        void segment(int cell, const LineSegment& l, Vec3 target, int source, std::uint64_t key, Real scale,
                     Colour radiance) {
            const auto first = static_cast<std::int64_t>(values.size());
            rays.push_back({l.origin, l.direction, l.length, l.face, l.st, target, cell, source, scale, radiance, key,
                            first, first});
        }

        void add(Colour k) {
            Ray& r = rays.back();
            // Repeated narrow-lobe slots are identical. Encode the run without
            // turning repeated floating-point additions into a multiply.
            if (r.first < r.end) {
                Value& last = values.back();
                if (last.kernel.x == k.x && last.kernel.y == k.y && last.kernel.z == k.z) {
                    ++last.count;
                    return;
                }
            }
            values.push_back({k, 1});
            ++r.end;
        }

        void finish(std::size_t first, Kind kind, Colour weight, Real share, Real factor, bool carried) {
            if (first != rays.size()) {
                jobs.push_back({static_cast<std::int64_t>(first), static_cast<std::int64_t>(rays.size()), weight, share,
                                factor, kind, pixel, carried});
            }
        }
    };

    class Batch {
    public:
        Batch(const Carrier& carrier, int threads, bool check);
        ~Batch();
        Ledger* ledger(int thread);
        void apply(LookupPicture& picture, Real inv_sub);
        void report(const LookupPicture& picture) const;

    private:
        struct State;
        std::unique_ptr<State> state_;
    };

}  // namespace bolt::read_connect
