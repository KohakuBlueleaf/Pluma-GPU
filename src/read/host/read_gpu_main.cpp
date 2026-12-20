// read_gpu CONTAINER [W H] ...: see read_gpu.cpp.
#include "src/read/host/read_gpu.hpp"

int main(int argc, char** argv) {
    return read_gpu_main(argc, argv, nullptr);
}
