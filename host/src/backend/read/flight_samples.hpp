#pragma once

#include "bolt/backend/read/reader.hpp"

namespace bolt::read2 {
    // A lane is indexed by its camera ordinal. cell_order controls execution
    // only. Keys, sky certificates, output channels and the later compensated
    // projection all retain the original camera ordinal.
    struct CameraBatch {
        std::vector<int> cell_order, cell, face;
        std::vector<Vec3> direction, point;
        std::vector<Vec2> st;
        std::vector<Real> distance;
        std::vector<std::optional<std::uint64_t>> hint;
        std::vector<unsigned char> entered;

        template <class Meeting> void prepare(int n, int cells, Meeting meeting) {
            cell_order.resize(n);
            cell.resize(n);
            face.resize(n);
            direction.resize(n);
            point.resize(n);
            st.resize(n);
            distance.resize(n);
            hint.resize(n);
            entered.resize(n);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                auto m = meeting(i);
                cell[i] = m.cell;
                face[i] = m.face;
                direction[i] = m.direction;
                point[i] = m.point;
                st[i] = m.st;
                distance[i] = m.distance;
                hint[i] = m.visibility_hint;
                entered[i] = m.entered;
            }
            // Stable counting sort, including a bucket for misses.
            std::vector<int> start(cells + 2);
            for (int c : cell)
                ++start[c + 2];
            for (int c = 1; c <= cells; ++c)
                start[c] += start[c - 1];
            for (int i = 0; i < n; ++i)
                cell_order[start[cell[i] + 1]++] = i;
        }
        FirstMeeting get(int i, Vec3 origin, int inside) const {
            return {origin,   direction[i], cell[i], bool(entered[i]), face[i], st[i],
                    point[i], distance[i],  inside,  hint[i],          {}};
        }
    };

    // A ray-only child outside the broad observation never consumes a row.
    // Keep Line::rows set so medium transport, branch selection and collision
    // semantics are unchanged. A projected directional row is complete here
    // because the linear functional being evaluated on that row is zero.
    class IgnoredRow final : public Receiver {
    public:
        void add(const Unknown&, Colour) override {}
        void add_scaled(SetId, const std::vector<std::pair<int, Real>>&, Colour) override {}
        bool project(int, Vec3, Vec3, Colour, std::span<const WideTerm>) override { return true; }
    };

    using Tables = std::vector<const std::vector<Colour>*>;
    template <class Items> bool observe(const Tables& table, const Items& row, Colour& result) {
        Colour sum{};
        for (const auto& item : row) {
            const auto& u = item.unknown;
            if (u.set.kind != SetKind::PRODUCT || size_t(u.set.index) >= table.size())
                return false;
            const auto* values = table[u.set.index];
            if (!values || size_t(u.index) >= values->size())
                return false;
            sum = sum + item.weight * (*values)[u.index];
        }
        result = sum;
        return true;
    }
}  // namespace bolt::read2
