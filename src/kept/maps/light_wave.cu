#include "light_wave.hpp"
#include "src/kept/relation/continuation.cuh"
#include "map_stream.cuh"

namespace bolt::read2 {
    namespace {
        // The initial ENTER carries a footprint. Request the existing BEAM
        // refusal on uniform patches, never substitute a point deposit.
        __global__ void probe(const answer_kernel::View* views, const LightInput* input, int n,
                              resident::AnswerSlot* output) {
            const int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= n)
                return;
            const auto& q = input[i];
            auto& a = output[i];
            if (q.cell < 0) {
                a.status = int(AnswerStatus::HOST);
                a.kind = int(AnswerHost::CELL);
                return;
            }
            resident::Packet p{};
            p.face = q.face;
            p.st = q.st;
            p.w = q.power;
            a.query(views[q.cell], p, q.direction, {}, q.key, {}, std::uint8_t(Line::Carries::LIGHT), 1);
        }
    }
    void light_wave(const LightTables& tables, const std::vector<LightInput>& input, AnswerBatchOut& out) {
        MapStream stream;
        MapBuffer<answer_kernel::View> v(stream);
        MapBuffer<LightInput> in(stream);
        MapBuffer<resident::AnswerSlot> slots(stream);
        const int n = int(input.size());
        std::vector<answer_kernel::View> views(tables.size());
        for (size_t c = 0; c < tables.size(); ++c)
            if (tables[c])
                views[c] = answer_device_view(*tables[c]);
        std::vector<resident::AnswerSlot> result(n);
        v.upload(views.data(), views.size());
        in.upload(input.data(), n);
        slots.reserve(n);
        probe<<<(n + 127) / 128, 128, 0, stream.stream>>>(v.p, in.p, n, slots.p);
        check(cudaGetLastError());
        slots.download(result.data(), n);
        stream.sync();
        out.resize(n);
        out.resize_rows(resident::width);
        for (int i = 0; i < n; ++i) {
            const auto& a = result[i];
            out.kind[i] = a.kind;
            // Only use first events which terminate the centre probe.
            // Other answers can require a turn or a channel lookup.
            if (a.status || a.kind != int(Answer::Kind::EVENT) || !a.items || a.calls[0] != int(AnswerItem::ADD))
                continue;
            out.status[i] = a.status;
            out.distance[i] = a.distance;
            out.point_x[i] = a.point.x;
            out.point_y[i] = a.point.y;
            out.point_z[i] = a.point.z;
            out.word0[i] = a.word[0];
            out.word1[i] = a.word[1];
            out.word2[i] = a.word[2];
            out.word3[i] = a.word[3];
            out.handle_lines[i] = a.handle;
            out.lines[i] = a.lines;
            out.narrow[i] = a.narrow;
            out.lattice[i] = a.lattice;
            if (a.narrow) {
                out.shift_x[i] = a.shift.x;
                out.shift_y[i] = a.shift.y;
            }
            out.normal_x[i] = a.normal.x;
            out.normal_y[i] = a.normal.y;
            out.normal_z[i] = a.normal.z;
            out.side[i] = a.side;
            out.key[i] = a.piece;
            out.items[i] = a.items;
            for (int j = 0; j < a.items; ++j) {
                const int s = i * resident::width + j;
                out.item_call[s] = a.calls[j];
                out.item_set_kind[s] = a.sets[j];
                out.item_set_index[s] = a.group[j];
                out.item_index[s] = a.index[j];
                out.item_x[s] = a.x[j];
                out.item_y[s] = a.y[j];
                out.item_z[s] = a.z[j];
            }
        }
    }
}
