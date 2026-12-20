// Pre-included (nvcc --pre-include) by tools/make_export.sh when the CUDA toolkit is older than 13: the pinned solve code calls
// cudaGraphAddNode with the CUDA 13 form (edge data between the dependencies and their count), which CUDA 12 names cudaGraphAddNode_v2.
#include <cuda_runtime_api.h>
#define cudaGraphAddNode cudaGraphAddNode_v2
