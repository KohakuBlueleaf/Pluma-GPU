#pragma once
#include <memory>
#include <vector>
struct CUstream_st;
namespace bolt {
    class SceneImage;
    struct DepositPlan;
    namespace deposit {
        struct Piece {
            int out, K, begin, end;
            float rx, ry;
        };
        struct Offset {
            int out;
            float x, y;
        };
        struct Description {
            std::vector<Piece> pieces;
            std::vector<Offset> offsets;
            std::vector<float> areas;
        };
        std::shared_ptr<DepositPlan> reserve(SceneImage&, Description, int n, int edges, const int* owner,
                                             const float* retained, const void* shift, const int* rows, const int* cols,
                                             const float* weights, const void* moments);
        void submit(DepositPlan&, CUstream_st*);
        std::shared_ptr<DepositPlan> prepare(int n, int edges, int pieces, int offsets, const Piece*, const Offset*,
                                             const int* owner, const float* mass, const float* retained,
                                             const void* shift, const int* rows, const int* cols, const float* weights,
                                             const void* moments);
        void apply(DepositPlan&, const void* flux, const void* residual, const char* dark, int dark_size, void* full,
                   void* rest, double& slopes_ms, double& deposit_ms);
        const void* apply_device(DepositPlan&, const void* field, void* stream, int entries);
        void download(DepositPlan&, void* slopes);
    }  // namespace deposit
}  // namespace bolt
