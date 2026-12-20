// One observation per fine-lattice point. Its ordinal fixes the order of
// deposits, independent of OpenMP scheduling or device hash-table placement.
#pragma once
#include "bolt/core/colour.hpp"
#include <cmath>
#include <cstdint>

namespace bolt::read2 {
    struct Observation {
        int cell = -1, chart = -1;
        int base[3]{};
        Vec3 fraction{};
        Real area = 0;
        Colour continuation{}, field{};
    };
    struct NodeKey {
        int cell, chart, x, y, z;
        BOLT_HOST_DEVICE bool operator==(const NodeKey& b) const {
            return cell == b.cell && chart == b.chart && x == b.x && y == b.y && z == b.z;
        }
        BOLT_HOST_DEVICE unsigned hash() const {
            unsigned h = unsigned(cell) * 2654435761u + unsigned(chart);
            h = (h * 2246822519u + unsigned(x)) * 3266489917u + unsigned(y);
            h = h * 2654435761u + unsigned(z);
            h ^= h >> 16;
            h *= 2246822519u;
            return h ^ (h >> 13);
        }
    };
    BOLT_HOST_DEVICE inline NodeKey key(const Observation& a, int k) {
        return {a.cell, a.chart, a.base[0] + (k & 1), a.base[1] + ((k >> 1) & 1), a.base[2] + ((k >> 2) & 1)};
    }
    BOLT_HOST_DEVICE inline Real weight(const Observation& a, int k) {
        Real w = 1;
        for (int d = 0; d < 3; ++d)
            w *= (k & (1 << d)) ? a.fraction[d] : 1 - a.fraction[d];
        return w;
    }
    // Same compensated recurrence as core/sum.hpp, without a host-only wrapper.
    struct Sum {
        Real total = 0, error = 0;
        BOLT_HOST_DEVICE void add(Real x) {
            const Real t = total + x;
            error += std::abs(total) >= std::abs(x) ? (total - t) + x : (x - t) + total;
            total = t;
        }
        BOLT_HOST_DEVICE Real value() const { return total + error; }
    };
    struct Moment {
        Sum mass, mass2, field[3], difference[3], square[3];
        BOLT_HOST_DEVICE void deposit(const Observation& a, Real w) {
            Real m = a.area * w;
            mass.add(m);
            mass2.add(m * m);
            for (int d = 0; d < 3; ++d) {
                field[d].add(m * a.field[d]);
                Real x = m * (a.continuation[d] - a.field[d]);
                difference[d].add(x);
                square[d].add(x * x);
            }
        }
        BOLT_HOST_DEVICE Colour response() const {
            Real power = 0, noise = 0;
            for (int d = 0; d < 3; ++d) {
                Real x = difference[d].value();
                power += x * x;
                noise += square[d].value();
            }
            Real trust = power > noise && mass.value() * mass.value() > mass2.value() ? (power - noise) / power : 0;
            Colour result{};
            Real values[3]{};
            for (int d = 0; d < 3; ++d)
                if (field[d].value() > 0)
                    values[d] = trust * difference[d].value() / field[d].value();
            result = {values[0], values[1], values[2]};
            return result;
        }
    };
    struct Counts {
        int links = 0, nodes = 0;
    };
#ifdef BOLT_READ2_CUDA
    Counts correct_device(const Observation*, int, Colour*);
#endif
}  // namespace bolt::read2
