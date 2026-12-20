#pragma once

#ifdef __CUDACC__
#define BOLT_HOST_DEVICE __host__ __device__
#else
#define BOLT_HOST_DEVICE
#endif
