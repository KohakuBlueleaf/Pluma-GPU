#pragma once
#include "src/kept/relation/geometry.hpp"
#include "bolt/unified/answer_batch.hpp"

namespace bolt::read2 {
    struct TailCell {
        std::shared_ptr<DeviceAnswerTables> answer, connected_answer;
        std::vector<const std::vector<Colour>*> products;
        int arrival = -1;
        enum Reason { Other, Emitter, Mask, Glass } reason = Other;
    };
    struct AreaEvent;
    struct Pair;
    void area_wave(kept_gpu::Geometry, const std::vector<TailCell>&, const std::vector<AreaEvent>&, Pair*, int);
    struct Primary {
        // Only clean first events with no sharp slots are replayable.
        RepeatedEvent hit;
        WideTerm law[32];
        int size = 0;
        int product[3], index[3];
        Colour weight[3];
        Vec2 u[4];
        LineDraw child[4];
        bool draws = false;
        unsigned char reason = 0;
    };
    void primary_wave(const std::vector<TailCell>&, const kept_gpu::Query*, int, uint64_t, bool, Primary*);
    struct Tail {
        Vec3 point, direction;
        Colour weight;
        std::uint64_t key, word;
        int cell = -1, remaining = 0;
        bool observe = false, black_escape = false, read_row = false, connected = false;
    };
    struct TailResult {
        Colour value{}, span{}, arrival{};
        int steps = 0, empty = 0, items = 0, cell = -1;
        enum Status { Done, Skip, Cell, Piece, Law, Branch, Escape, Product, Limit } status = Skip;
    };
    void ray_tails(kept_gpu::Geometry, const std::vector<TailCell>&, const Tail*, int, TailResult*);
}  // namespace bolt::read2
