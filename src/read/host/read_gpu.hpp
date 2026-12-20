// The GPU read as a function: the program's main (read_gpu_main.cpp) and the exporter's entrance in a program that has made the frame itself (export/tree_hook.cpp).
#pragma once
#include <cstddef>
#include <cstdint>

#include "src/read/bcu/sink.hpp"

// read_gpu's command line (argv[0] a name; the first positional the container's path, ignored where `sink` is given: the container is then the sink's sections, uploaded from memory).
int read_gpu_main(int argc, char** argv, bcu::Sink* sink);

// The device memory the read asks for above its context (the container, the structures for `pieces` pieces, the buffers of a frame of width x height, CUDA's and OptiX's own).
std::size_t read_gpu_need_bytes(std::uint64_t container_bytes, std::uint64_t pieces, int width, int height, int reader_g);

// Starts, on a thread of its own, what the read can make before it has a container (the OptiX context and the walk's pipeline) on `device`; read_gpu_main joins it.
void read_gpu_preload(int device);
