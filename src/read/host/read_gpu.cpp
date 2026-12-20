// read_gpu CONTAINER [W H] [--device=N] [--preset=lowest|P1..P9|R1..R8] [--profile] [--budget-mb=N] [--first-events=FILE] [--picture=FILE] [--direct=FILE]: the GPU read of
// a container. The picture is read in batches of lines whose buffers (lines, events, queues, the direct stage's events) fit one budget.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/read/bcu/loader.hpp"
#include "src/read/physics/patch.cuh"
#include "src/read/physics/tile_order.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/host/long_lines.hpp"
#include "src/read/host/optix_walk.hpp"
#include "src/read/host/profile.hpp"
#include "src/read/host/cell_tree.hpp"
#include "src/read/host/piece_keys.hpp"
#include "src/read/host/face_tables.hpp"
#include "src/read/host/read_gpu.hpp"
#include "src/read/host/scene_view.hpp"
#include "src/read/stages/stages.hpp"

namespace {


    using bcu::device_array;

    // The record of the first-events file the CPU exporter writes too (export/first_events.hpp): 40 bytes.
    struct FirstEvent {
        std::int32_t kind, cell, piece, side;
        float distance, point[3];
        std::int32_t passes, face;
    };

    template <typename T>
    std::vector<T> download(const T* d, std::size_t n) {
        std::vector<T> v(n);
        cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }

    std::FILE* open_output(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("cannot write " + path);
        }
        return f;
    }

    // The bytes a line of a batch holds in the buffers the batch's kernels use (lines, events, queues with the sort's storage, the
    // directional queue's arrays, the direct stage's events); `count_work` adds the 12 counts an event of a comparison.
    std::size_t bytes_a_line(bool direct, bool count_work, int fan, int surface_sources, bool slots_apart) {
        const std::size_t lines = 16 + 8 + 8 + 4 + 16 + 16 + 4 * 7 + 16 + 4 + 4 + 4 + 4 + 4, events = 8 * 4 + 16 + 16 + 8 + 12 + 8, queues = 6 * 4 + 8, directional = 9 * 16 + 4 + 8 + 4, read = 4 + 4 * 4 + (slots_apart ? bcu::corners_bytes() + bcu::rough_prepared_bytes() : 0);  // (the prepared law and the corners: a place a slot, in the scratch memory unless the scene has none)
        const std::size_t sort = bcu::sort_storage_bytes(1 << 20) / (1 << 20) + 1;
        const std::size_t staged = direct ? (directional + 16 + 16 + 8 + 8 + 4 + 4 * 4 + 16 + 16 + (count_work ? 4 * bcu::WORK_ROW : 0)) : 0;
        const std::size_t pool = static_cast<std::size_t>(fan) * sizeof(bcu::Packet), picture = 16 + 16 + 4;
        // (a surface source asks one lamp connection of a line at most: a segment with its contribution)
        const std::size_t split = static_cast<std::size_t>(surface_sources) * (16 + 16 + 4 + 4 + 8 + 4 + 16 + 4);
        return lines + events + queues + directional + read + sort + staged + pool + picture + split;
    }

}  // namespace

namespace {
    // (made once and never destroyed: a program that stops early, a refused frame, must not tear OptiX down after the card's context is gone)
    // (functions, so that they exist whichever static initializer asks for them first)
    std::unique_ptr<bcu::WalkPipeline>& pipeline_slot() {
        static auto* slot = new std::unique_ptr<bcu::WalkPipeline>();
        return *slot;
    }
    std::thread& preload_thread() {
        static auto* thread = new std::thread();
        return *thread;
    }
}  // namespace

void read_gpu_preload(int device) {
    // OptiX's context and the pipeline built from the walk's PTX do not depend on the container: a thread makes them while the program makes its frame.
    preload_thread() = std::thread([device] {
        try {
            cudaSetDevice(device);
            pipeline_slot() = std::make_unique<bcu::WalkPipeline>(BCU_WALK_PTX);
        } catch (const std::exception&) {
            pipeline_slot().reset();  // (the read makes it itself, and says why it cannot)
        }
    });
}

std::size_t read_gpu_need_bytes(std::uint64_t container_bytes, std::uint64_t pieces, int width, int height, int reader_g) {
    // What the read holds on the device above its context, as the profile prints it (container, acceleration structures, buffers of the frame, CUDA's and OptiX's own):
    // the structures ~128 bytes a piece; the frame's buffers ~8 KB a line (the largest measured, workshop), at most the budget (2048 MB, 4096 at g of 2 and above); the rest 400 MB.
    const std::uint64_t lines = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    const std::uint64_t budget = (reader_g >= 2 ? 4096ull : 2048ull) << 20;
    const std::uint64_t frame = std::min<std::uint64_t>(budget, lines * 8192ull);
    return static_cast<std::size_t>(container_bytes + 128ull * pieces + frame + (400ull << 20));
}

int read_gpu_main(int argc, char** argv, bcu::Sink* sink) {
    // The kernels' code is loaded with the context (the loading), not at the first launch of each one (which would be time of the read).
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    const auto main_start = std::chrono::steady_clock::now();
    try {
        std::string path, first_events_path, picture_path, direct_path, npy_path, direct_npy_path, png_path;
        int device = 0, width = 0, height = 0;
        std::size_t budget_mb = 0;  // the frame's buffers: 0 is the default by g (2048 at g = 1, 4096 at g of 2 and above)
        std::string preset;  // empty: the reader's own (Flight P5, Ray R3, Field none)
        bool g_given = false;
        int max_events_option = 8;  // --max-events=N: a path has at most N events, what it would have carried is lost (the device's default is 8, by decision: the trial's table, cap-1); 0 is no cap, the container's own bound
#ifdef BCU_TAIL_COUNTERS
        int tail_mode = 0;
        std::string tail_record_prefix;
#endif
        bool pre_reading = true;  // the filled slots are read before the last lines are walked, where they owe lattices (--read-before-tail=0: the tail first, as before)
        bool sky_given = false;
        int pool_fan_option = 0;
        int repetitions = 1, first_repetition = 0, reader_g = 2, shell = 0, sky_draws = bcu::SKY_DRAWS_DEFAULT, pass_bound = bcu::SMOOTH_PASSES, tail_most = bcu::LAST_LINES_MOST, tail_lines = bcu::TAIL_EVENTS, walk_run = bcu::WALK_RUN, walk_threads = bcu::WALK_THREADS, carry_option = 1, open_option = 2, key_gd = 0, key_gs = 0, key_dq = 0, key_lobes = -1;
        std::string reader = "field", line_launches_path, long_lines_prefix;
        std::vector<int> follow_pixels;
        bool profile = false, no_direct = false;
        std::vector<std::string> positional;
        for (int k = 1; k < argc; ++k) {
            const std::string a = argv[k];
            if (a.rfind("--device=", 0) == 0) {
                device = std::atoi(a.c_str() + 9);
            } else if (a == "--profile") {
                profile = true;
            } else if (a.rfind("--line-launches=", 0) == 0) {
                line_launches_path = a.substr(16);  // (counting build: the launches' time against their lines)
            } else if (a == "--no-direct") {
                no_direct = true;  // the row alone: the field stage's comparison with the CPU's dump of the look-up part
            } else if (a.rfind("--pool-fan=", 0) == 0) {
                pool_fan_option = std::atoi(a.c_str() + 11);  // the places of the pool a slot has (the soft capacity is this times the batch; 0: the paths a line gives at most, fan)
            } else if (a.rfind("--budget-mb=", 0) == 0) {
                budget_mb = static_cast<std::size_t>(std::atoll(a.c_str() + 12));
            } else if (a.rfind("--picture=", 0) == 0) {
                picture_path = a.substr(10);
            } else if (a.rfind("--reader=", 0) == 0) {
                reader = a.substr(9);
            } else if (a.rfind("--max-events=", 0) == 0) {
                max_events_option = std::atoi(a.c_str() + 13);
            } else if (a.rfind("--preset=", 0) == 0) {
                preset = a.substr(9);  // lowest, P1 to P9 (Flight's searched settings), R1 to R8 (Ray's): g, gd, gs, dq, lobes and the sky's draws; a knob given on the line overrides it
            } else if (a.rfind("--g=", 0) == 0) {
                reader_g = std::atoi(a.c_str() + 4);
                g_given = true;
            } else if (a.rfind("--sky=", 0) == 0) {
                sky_draws = std::atoi(a.c_str() + 6);  // the draws an event takes of the sky's broad part (a quality knob)
                sky_given = true;
                if (!bcu::sky_draws_valid(sky_draws)) {
                    throw std::runtime_error("--sky=N: the draws of the sky an event takes are a power of two from 4 to 256");
                }
            } else if (a.rfind("--walk=", 0) == 0) {
                // the steps' walk by threads that take lines: --walk=RUN:THREADS, a thread takes RUN lines at a time, THREADS threads an SM are launched (0: a thread a line; default WALK_RUN:WALK_THREADS)
                const std::size_t colon = a.find(':');
                walk_run = std::atoi(a.c_str() + 7);
                walk_threads = colon == std::string::npos ? 0 : std::atoi(a.c_str() + colon + 1);
            } else if (a.rfind("--gd=", 0) == 0) {
                key_gd = std::atoi(a.c_str() + 5);  // the local quality keys of the CPU program (the container's own where not given): gd, gs, dq, lobes
            } else if (a.rfind("--gs=", 0) == 0) {
                key_gs = std::atoi(a.c_str() + 5);
            } else if (a.rfind("--dq=", 0) == 0) {
                key_dq = std::atoi(a.c_str() + 5);
            } else if (a.rfind("--lobes=", 0) == 0) {
                key_lobes = std::atoi(a.c_str() + 8);
            } else if (a.rfind("--carry=", 0) == 0) {
                carry_option = std::atoi(a.c_str() + 8);  // 0: every repetition is read to its end (its tail, its calibration) before the next one begins; 1: the lines a repetition has left go on in the next one's steps
            } else if (a.rfind("--open=", 0) == 0) {
                open_option = std::atoi(a.c_str() + 7);  // the repetitions open together at most (2: the order's; each has its own pixels and calibration samples)
            } else if (a.rfind("--shell=", 0) == 0) {
                shell = std::atoi(a.c_str() + 8);
            } else if (a.rfind("--long-lines=", 0) == 0) {
                long_lines_prefix = a.substr(13);  // (counting build: the record of the long lines, written to PREFIX_lines.csv)
            } else if (a.rfind("--follow=", 0) == 0) {
                for (std::size_t from = 9; from < a.size();) {
                    follow_pixels.push_back(std::atoi(a.c_str() + from));  // (counting build: the pixels whose deep lines are followed step by step, three at most)
                    const std::size_t comma = a.find(',', from);
                    from = comma == std::string::npos ? a.size() : comma + 1;
                }
            } else if (a.rfind("--tail=", 0) == 0) {
                tail_most = std::atoi(a.c_str() + 7);  // the most paths the pool holds when the last lines are walked in one launch (0: the steps walk them)
            } else if (a.rfind("--read-before-tail=", 0) == 0) {
                pre_reading = std::atoi(a.c_str() + 19) != 0;
#ifdef BCU_TAIL_COUNTERS
            } else if (a.rfind("--tail-mode=", 0) == 0) {
                tail_mode = std::atoi(a.c_str() + 12);  // (the tail's counting build) 0: as it is, 3: one path a warp, 4: the events that are not smooth are not handled
            } else if (a.rfind("--tail-record=", 0) == 0) {
                tail_record_prefix = a.substr(14);  // (the tail's counting build) PREFIX.N.csv: a row a thread of the Nth tail launch
#endif
            } else if (a.rfind("--tail-lines=", 0) == 0) {
                tail_lines = std::atoi(a.c_str() + 13);  // the most lines a thread of that launch walks
            } else if (a.rfind("--passes=", 0) == 0) {
                pass_bound = std::atoi(a.c_str() + 9);  // the most smooth events a line goes on past in a launch
            } else if (a.rfind("--first-sample=", 0) == 0) {
                first_repetition = std::atoi(a.c_str() + 15);
            } else if (a.rfind("--reps=", 0) == 0) {
                repetitions = std::atoi(a.c_str() + 7);
            } else if (a.rfind("--npy-camera=", 0) == 0) {
                direct_npy_path = a.substr(13);
            } else if (a.rfind("--png=", 0) == 0) {
                png_path = a.substr(6);  // the picture as a PNG, made on the card (the 8-bit rows, the stored blocks, the two checksums) and written by the host
            } else if (a.rfind("--npy=", 0) == 0) {
                npy_path = a.substr(6);
            } else if (a.rfind("--direct=", 0) == 0) {
                direct_path = a.substr(9);
            } else if (a.rfind("--first-events=", 0) == 0) {
                first_events_path = a.substr(15);
            } else {
                positional.push_back(a);
            }
        }
        // The presets (docs/design.md): the knobs not given on the command line take the preset's values; the searches' names (P1 to P9 of Flight's path, R1 to R8 of Ray's) and "lowest" (the CPU's
        // defaults, the rounds' old setting) are settings of knobs that any reader may be given. With none given Flight reads P5, Ray R3 and Field its container's keys.
        struct Preset {
            const char* name;
            int g, gd, gs, dq, lobes, sky;
        };
        static const Preset presets[] = {{"lowest", 1, 1, 1, 1, 1, 16}, {"cpu", 2, 1, 1, 1, 1, 16}, {"P1", 1, 1, 1, 1, 1, 4}, {"P2", 1, 2, 1, 2, 1, 16}, {"P3", 1, 2, 1, 2, 2, 32}, {"P4", 1, 4, 1, 2, 2, 64},
                                         {"P5", 1, 4, 1, 4, 4, 64}, {"P6", 1, 4, 1, 4, 8, 128}, {"P7", 2, 4, 1, 4, 8, 128}, {"P8", 2, 4, 1, 8, 16, 128}, {"P9", 4, 4, 1, 16, 16, 256},
                                         {"R1", 1, 1, 1, 1, 1, 4}, {"R2", 2, 1, 1, 1, 1, 8}, {"R3", 2, 2, 1, 2, 1, 32}, {"R4", 4, 2, 1, 2, 1, 32}, {"R5", 4, 4, 1, 4, 2, 128},
                                         {"R6", 4, 4, 1, 16, 8, 128}, {"R7", 8, 2, 1, 2, 1, 32}, {"R8", 8, 4, 1, 4, 2, 128}};
        if (preset.empty() && (reader == "flight" || reader == "ray")) {
            preset = reader == "flight" ? "P5" : "R3";
        }
        if (!preset.empty()) {
            const Preset* chosen = nullptr;
            for (const Preset& pr : presets) {
                if (preset == pr.name) {
                    chosen = &pr;
                }
            }
            if (chosen == nullptr) {
                throw std::runtime_error("refused: --preset is lowest, cpu, P1 to P9 or R1 to R8");
            }
            if (!g_given) {
                reader_g = chosen->g;
            }
            key_gd = key_gd > 0 ? key_gd : chosen->gd;
            key_gs = key_gs > 0 ? key_gs : chosen->gs;
            key_dq = key_dq > 0 ? key_dq : chosen->dq;
            key_lobes = key_lobes >= 0 ? key_lobes : chosen->lobes;
            if (!sky_given && chosen->sky != bcu::SKY_DRAWS_DEFAULT) {
                sky_draws = chosen->sky;
                sky_given = true;
            }
        }
        if (positional.size() != 1 && positional.size() != 3) {
            std::fprintf(stderr,
                         "usage: read_gpu CONTAINER [WIDTH HEIGHT] [--device=N] [--profile] [--budget-mb=N] [--first-events=FILE] "
                         "[--picture=FILE] [--direct=FILE]\n");
            return 2;
        }
        path = positional[0];
        width = positional.size() == 3 ? std::atoi(positional[1].c_str()) : 480;
        height = positional.size() == 3 ? std::atoi(positional[2].c_str()) : 270;
        if (cudaSetDevice(device) != cudaSuccess) {
            throw std::runtime_error("cannot use device " + std::to_string(device));
        }
        cudaSetDeviceFlags(cudaDeviceLmemResizeToMax);
        cudaFree(nullptr);
        std::size_t free_start = 0, total_bytes = 0;
        cudaMemGetInfo(&free_start, &total_bytes);
        const std::size_t used_start = total_bytes - free_start;

        const auto wall_start = std::chrono::steady_clock::now();
        bcu::DeviceContainer container;
        if (sink != nullptr) {
            bcu::load_container_from_sink(*sink, device, &container);  // (the sections are in memory: the container is not a file)
        } else {
            bcu::load_container(path, device, &container);
        }
        const auto container_loaded = std::chrono::steady_clock::now();
        // (the keys the device assumes the value of: a container made with another is refused by name, whatever the reader)
        bcu::refuse_unassumed_keys(container, sky_given, sky_draws);
        bcu::SceneView scene = bcu::make_scene_view(container);
        const auto view_made = std::chrono::steady_clock::now();
        // The read's options: the reader (field: the row of the camera's event; ray and flight: the weight is pushed through it by g x g lines), its lattice
        // and the shell of the lines' reads.
        if (reader != "field" && reader != "ray" && reader != "flight") {
            throw std::runtime_error("refused: the reader is field, ray or flight");
        }
        const bool flight = reader == "flight";
        scene.reader_flight = flight ? 1 : 0;
        scene.reader_push = reader == "field" ? 0 : 1;
        scene.reader_g = reader_g;
        if (max_events_option > 0) {
            scene.max_events = std::min(scene.max_events, max_events_option);  // (the walk's own bound: a line is not continued when its path has this many events)
        }
        scene.shell = shell > 0 ? shell : 1;  // (Flight's CPU default; the device's Ray default too, by decision: the CPU's is 2, `--shell=2`)
        if (scene.shell < 1 || scene.shell > 16) {
            throw std::runtime_error("refused: the shell control is a count from 1 to 16");
        }
        if (scene.shell > 1) {
            bcu::refuse_cells_that_are_not_boxes(container);  // (the first crossing is found by the cell's box)
        }
        // The local quality keys (the CPU's gd, gs, dq and lobes: the container's values, or the options of the command line): more points, draws and lines where one kind of noise is.
        if (key_gd > 0) {
            scene.g_direct = key_gd;
        }
        if (key_gs > 0) {
            scene.g_surface = key_gs;
        }
        if (key_dq > 0) {
            scene.direct_queries = key_dq;
        }
        if (key_lobes >= 0) {
            scene.lobes = key_lobes;
        }
        if (scene.g_direct < 1 || scene.g_direct > bcu::KEY_COUNT_MAX || scene.g_surface < 1 || scene.g_surface > bcu::KEY_COUNT_MAX || scene.direct_queries < 1 || scene.direct_queries > bcu::KEY_COUNT_MAX || scene.lobes < 0) {
            throw std::runtime_error("refused: the keys gd, gs and dq are counts of 1 to " + std::to_string(bcu::KEY_COUNT_MAX) + " here, lobes a count of 0 or more");
        }
        // The slots an event's lattice goes on as at most (reader.cpp, the lines that go on): the lines of the stratification's groups (lobes), or every line of the lattice (lobes = 0, or
        // a lattice of no more lines than lobes); a lattice has at most three narrow lobes' draws of the cell's side squared.
        const int in_lattice_most = 3 * scene.largest_draw_side * scene.largest_draw_side;
        const int lobe_slots = scene.lobes > 0 ? std::min(scene.lobes, in_lattice_most) : in_lattice_most;
        if (lobe_slots > bcu::LOBE_SLOTS_MAX) {
            throw std::runtime_error("refused: the key lobes would give an event more than " + std::to_string(bcu::LOBE_SLOTS_MAX) + " lines of a lattice (lobes at most that, or the lattice that few lines)");
        }
        const int spawn_fan = lobe_slots > 1 ? bcu::LOBE_RECORDS_MAX : 1;  // (the records an event makes: a narrow lobe each)
        // The lamp connections an event asks at most: gs x gs points of each surface source at each of its lines that go on, and a point of each connector source of the empty space.
        const int split_per_event = scene.surface_count * scene.g_surface * scene.g_surface * lobe_slots + scene.connector_count;
        // (a line's event gives at most fan_a paths of its layout (the lines of its lattice's slots among them) and, in a read that pushes the weight through lines, a lattice of fan_b lines)
        const int fan_a = bcu::PATH_FAN + lobe_slots - 1, fan_b = scene.reader_push > 0 ? reader_g * reader_g : 0;
        const int fan = fan_a + fan_b;
        const int pool_fan = pool_fan_option > 0 ? pool_fan_option : fan;
        const std::string keys = bcu::section_text(container, "meta.keys");
        const std::uint64_t stream = static_cast<std::uint64_t>(bcu::key_value(keys, "stream") + 7919 * bcu::key_value(keys, "batch"));
        const int max_steps = static_cast<int>(bcu::key_value(keys, "steps"));
        if (bcu::key_value(keys, "lat") != 1) {
            throw std::runtime_error("refused: a lattice of more than one line a pixel (lat) is not read yet");
        }

        cudaStream_t stream_cuda;
        cudaStreamCreate(&stream_cuda);
        bcu::Profile prof;
        prof.enable(profile);

        // (the pipeline, made apart before when a program that makes the frame asked for it: read_gpu_preload)
        if (preload_thread().joinable()) {
            preload_thread().join();
        }
        if (!pipeline_slot()) {
            pipeline_slot() = std::make_unique<bcu::WalkPipeline>(BCU_WALK_PTX);
        }
        bcu::WalkPipeline& pipeline = *pipeline_slot();
        std::uint64_t structure_bytes = 0;
        const auto t0 = prof.begin(stream_cuda);
        const OptixTraversableHandle world = pipeline.build_world(container, &scene, &structure_bytes);
        prof.end(t0, stream_cuda, "build structures", scene.cells);
        const auto structures_built = std::chrono::steady_clock::now();
        if (profile) {
            std::printf("build structures laps:");
            for (const auto& l : pipeline.build_laps()) {
                std::printf(" %s %s ms;", l.first.c_str(), bcu::Profile::fixed(1000.0f * l.second, 2).c_str());
            }
            std::printf(" (%d pieces, %d triangles in the structure)\n", pipeline.build_pieces(), pipeline.build_triangles());
        }
        std::printf("%s: %d cells, acceleration structures %s MB\n", path.c_str(), scene.cells,
                    bcu::Profile::fixed(static_cast<float>(structure_bytes) / 1048576.0f, 1).c_str());

        // What is done once a scene is the preparation (the pitches and the tree of the cells, the distance levels, the uploads, the buffers); the read of a frame
        // begins where the steps do. Laps of the preparation are printed with the profile.
        const auto prepare_start = std::chrono::steady_clock::now();  // the container and the acceleration structures are loaded
        auto lap_at = prepare_start;
        // The local memory is reserved here, once, at the largest frame of the direct stage's kernels: the driver otherwise enlarges it inside the read, at the first launch
        // of a kernel with a larger frame than any before (1 to 2 ms each time), and the flag above keeps it from being given back.
        cudaDeviceSetLimit(cudaLimitStackSize, bcu::direct_largest_frame());
        cudaDeviceSynchronize();
        std::vector<std::pair<std::string, float>> laps;
        const auto lap = [&](const char* what) {
            const auto now = std::chrono::steady_clock::now();
            laps.emplace_back(what, std::chrono::duration<float>(now - lap_at).count());
            lap_at = now;
        };
        const int total = width * height;
        const bool run_direct = !no_direct || !direct_path.empty();  // the direct term is part of every picture, unless the row alone is asked
        const bool count_work = !direct_path.empty();

        // The frame's buffers have a fixed budget (`--budget-mb`; default 2048 at g = 1 and 4096 at g of 2 and above), never a share of the free memory: half goes to the
        // lines' buffers, half to the direct stage's pairs, and what does not fit is read in batches (8 GB in all at 1920 x 1080).
        const std::size_t budget = (budget_mb > 0 ? budget_mb : (reader != "field" && reader_g >= 2 ? 4096 : 2048)) << 20;
        const std::size_t lines_budget = run_direct ? budget / 2 : budget;
        // The slots' prepared law and chart corners are kept in the memory the direct stage and the calibration use in turn (the stage is idle while a step runs, and makes its
        // own laws); a scene without that stage keeps them apart.
        const bool scratch_holds_slots = run_direct && bcu::direct_scratch_bytes(scene, 1, budget - lines_budget) > 0;
        const int batch = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(total),
                                                                 std::max<std::size_t>(1, lines_budget / bytes_a_line(run_direct, count_work, pool_fan, split_per_event, !scratch_holds_slots))));
        if (scene.cells >= (1 << 20)) {
            throw std::runtime_error("the sort key holds 2^20 cells at most");
        }

        // The picture of the frame is the one array of its size (the pixels' sums and the class of each pixel's first event); the slots of lines have
        // their own picture, a batch long.
        float4* pixels = device_array<float4>(total);
        float4* host_pixels = nullptr;  // (pinned, taken in the preparation: the picture comes to the host at the speed of the bus)
        cudaMallocHost(reinterpret_cast<void**>(&host_pixels), static_cast<std::size_t>(total) * sizeof(float4));
        // The Flight reader's repetition: the pixels of the repetition (the calibration corrects them before they join the mean) and the samples of the
        // calibration, a buffer of the picture's size every repetition reuses. The other readers add to the pixels as they go.
        float4* repetition_pixels = flight ? device_array<float4>(total) : nullptr;
        bcu::Samples samples{};
        if (flight) {
            samples.set[0].cell = device_array<int>(total);
            samples.set[0].chart = device_array<int>(total);
            samples.set[0].local = device_array<float4>(total);
            samples.set[0].field = device_array<float4>(total);
            samples.set[0].continuation = device_array<float4>(total);
            lap("buffers");
            const std::vector<float> pitch = bcu::cell_pitches(container);
            float* d_pitch = device_array<float>(pitch.size());
            cudaMemcpy(d_pitch, pitch.data(), pitch.size() * sizeof(float), cudaMemcpyHostToDevice);
            scene.cell_pitch = d_pitch;
        }
        // The fixed part of a repeated Flight read: what the first repetition keeps of each camera line's first event (device/lines.cuh Kept); nothing for one repetition.
        bcu::Kept kept{};
        if (flight && repetitions > 1) {
            kept.field = device_array<float4>(total);
            kept.chart = device_array<int>(total);
            cudaMemset(kept.field, 0, static_cast<std::size_t>(total) * sizeof(float4));
        }
        lap("cell pitches");
        const bcu::CellTreeData tree = bcu::build_cell_tree(container, sink);
        lap("cell tree");
        const auto upload = [](const auto& v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            T* d = device_array<T>(std::max<std::size_t>(1, v.size()));
            cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
            return d;
        };
        scene.ctree_first = upload(tree.first);
        scene.ctree_box = upload(tree.box);
        scene.ctree_node = upload(tree.node);
        scene.ctree_order_first = upload(tree.order_first);
        scene.ctree_order = upload(tree.order);
        lap("uploads");
        bcu::build_face_tables(container, &scene);
        bcu::build_piece_keys(container, &scene);
        lap("face tables");
        {
            const auto t_levels = prof.begin(stream_cuda);
            const std::size_t level_bytes = bcu::build_distance_levels(&scene, bcu::download_ints(container, "lview.i"), bcu::download_ints(container, "lhit.cell.first"));
            prof.end(t_levels, stream_cuda, "build distance levels", static_cast<long long>(level_bytes));
        }
        lap("distance levels");
        bcu::build_beam_table(&scene, static_cast<int>(bcu::download_ints(container, "lview.i").size() / 5));
        lap("table of the beams");
        bcu::build_scene_needs(&scene, static_cast<int>(container.entries[static_cast<std::size_t>(container.by_name.at("piece.mat"))].rows),
                               static_cast<int>(bcu::download_ints(container, "patch.i").size() / bcu::patch_col::I));
        {
            const std::vector<int> partial = bcu::download_ints_of_bytes(container, "piece.partial");
            bcu::build_sky_broad(&scene, sky_draws, std::any_of(partial.begin(), partial.end(), [](int v) { return v != 0; }));
        }
        bcu::build_chart_views(&scene);
        // The mapped light of the camera's first events, kept by the first repetition where the CPU's rule holds (one colour a pixel; none for one repetition).
        if (kept.field != nullptr && scene.fixed_direct_possible != 0) {
            kept.direct = device_array<float4>(total);
            cudaMemset(kept.direct, 0, static_cast<std::size_t>(total) * sizeof(float4));
        }
        lap("what the scene can have");
        // What the statistics and the files keep of the first events (only when asked for): the class of each pixel's first event, its direct term and its cell, and the
        // counts of the kinds of the events.
        const bool want_stats = profile || !picture_path.empty() || !first_events_path.empty() || !direct_path.empty() || !direct_npy_path.empty();
        int* frame_klass = want_stats ? device_array<int>(total) : nullptr;
        float4* frame_direct = direct_npy_path.empty() ? nullptr : device_array<float4>(total);
        int* frame_cell = picture_path.empty() ? nullptr : device_array<int>(total);
        unsigned long long* d_stats = want_stats ? device_array<unsigned long long>(24) : nullptr;
#ifdef BCU_CENSUS
        unsigned long long* d_census = device_array<unsigned long long>(11 * 10);
        cudaMemset(d_census, 0, 11 * 10 * sizeof(unsigned long long));
#endif
        if (want_stats) {
            cudaMemset(d_stats, 0, 24 * sizeof(unsigned long long));
        }
        if (frame_cell != nullptr) {
            cudaMemset(frame_cell, 0xff, static_cast<std::size_t>(total) * sizeof(int));
        }
        int* d_wave = device_array<int>(bcu::W_COUNT);  // the slots in hand and the counts of the frame (Lines::wave); what the host reads of it and of the pool after a step:
        // The numbers of two steps (a slot each, read one step late) and the event that tells a slot is written.
        constexpr int POOL_AT = static_cast<int>(bcu::W_COUNT);  // (the pool's numbers follow the slots' in a report)
        constexpr int REPORT_INTS = POOL_AT + static_cast<int>(bcu::PP_COUNT);
        int* host_report = nullptr;
        cudaMallocHost(reinterpret_cast<void**>(&host_report), 2 * REPORT_INTS * sizeof(int));
        cudaEvent_t report_done[2];
        cudaEventCreate(&report_done[0]);
        cudaEventCreate(&report_done[1]);
        const bool eager = profile || !first_events_path.empty() || !direct_path.empty();
        const std::size_t camera_storage_bytes = bcu::camera_list_bytes(total);
        char* const camera_storage = static_cast<char*>(bcu::device_alloc(camera_storage_bytes));
        cudaMemset(pixels, 0, static_cast<std::size_t>(total) * sizeof(float4));
        bcu::Picture picture{device_array<float4>(batch), device_array<float4>(batch), device_array<int>(batch)};
        // The paths waiting: a line's event gives fan paths at most (the layout's lines and a lattice). The pool holds fan x batch paths in all: a step takes lines only
        // while what they and the lattices still owed may give fits (docs/design.md, the steps), and when the room is under one line's worth the chain goes on one line at
        // a time, which grows the pool by (fan - 1) a level at most, as deep as the events a path may have (max_events): that depth is the room kept besides.
        const int soft_capacity = pool_fan * batch;
        const int depth_room = (fan - 1) * (scene.max_events + 2) + fan;
        bcu::PathPool pool{device_array<bcu::Packet>(static_cast<std::size_t>(soft_capacity) + static_cast<std::size_t>(depth_room)), device_array<int>(bcu::PP_COUNT),
                           soft_capacity + depth_room, fan};

        // The memory the direct stage and the calibration use in turn, taken once: nothing is allocated inside the frame.
        const std::size_t law_bytes = static_cast<std::size_t>(batch) * bcu::rough_prepared_bytes(), corner_bytes = static_cast<std::size_t>(batch) * bcu::corners_bytes();
        // The spawn's records (device/spawn_lines.cuh SpawnRecord) are made a batch of events at a time in the room the scratch memory has left after the slots' laws and corners
        // (at least SPAWN_BATCH_LEAST events: the scratch memory grows to hold them where it would not); a scene whose scratch memory holds no slots keeps them apart.
        if (scene.largest_draw_side > bcu::LATTICE_SIDE_MAX) {
            throw std::runtime_error("refused: a lobe's lattice has more draws a side than the spawn's draw kernels are made for");
        }
        const std::size_t event_bytes = spawn_fan * (bcu::spawn_record_bytes() + sizeof(int) * (1 + bcu::LATTICE_SIDE_MAX)), slots_bytes = ((law_bytes + 15) & ~std::size_t(15)) + corner_bytes;
        const std::size_t records_at = (slots_bytes + 255) & ~std::size_t(255);
        constexpr int SPAWN_BATCH_LEAST = 16384;
        const std::size_t scratch_bytes = std::max({run_direct ? bcu::direct_scratch_bytes(scene, batch, budget - lines_budget) : std::size_t(0),
                                                    flight ? bcu::calibration_scratch_bytes(total) : std::size_t(0),
                                                    scratch_holds_slots ? records_at + 1024 + event_bytes * static_cast<std::size_t>(std::min(batch, SPAWN_BATCH_LEAST)) : std::size_t(0)});
        char* const scratch = scratch_bytes > 0 ? static_cast<char*>(bcu::device_alloc(scratch_bytes)) : nullptr;
        bcu::SpawnWork spawn_work{};
        {
            char* where = nullptr;
            std::size_t room = 0;
            if (scratch_holds_slots) {
                where = scratch + records_at;
                room = scratch_bytes - records_at;
            } else {
                room = 1024 + event_bytes * static_cast<std::size_t>(std::min(batch, 65536));
                where = static_cast<char*>(bcu::device_alloc(room));
            }
            spawn_work.capacity = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(batch), (room - 1024) / event_bytes));
            const std::size_t capacity = static_cast<std::size_t>(spawn_work.capacity);
            spawn_work.record = reinterpret_cast<bcu::SpawnRecord*>(where);
            spawn_work.fan = spawn_fan;
            std::size_t at = (capacity * spawn_fan * bcu::spawn_record_bytes() + 255) & ~std::size_t(255);
            spawn_work.counts = reinterpret_cast<int*>(where + at);
            at += ((bcu::SW_COUNT * sizeof(int)) + 255) & ~std::size_t(255);
            spawn_work.floors = reinterpret_cast<int*>(where + at);
            at += capacity * spawn_fan * sizeof(int);
            spawn_work.draws = reinterpret_cast<int*>(where + at);
        }

        lap("pool and scratch");
        bcu::WalkParams params{};
        params.scene = scene;
        params.world = world;
        params.max_steps = max_steps;
        params.pool = pool;
        params.lines.count = batch;
        params.lines.wave = d_wave;
        params.lines.direction = device_array<float4>(batch);
        params.lines.origin = device_array<float4>(batch);
        params.lines.start_cell = device_array<int>(batch);
        params.lines.start_piece = device_array<int>(batch);
        params.lines.mode = device_array<int>(batch);
        params.lines.steps = device_array<int>(batch);
        params.lines.chain = device_array<int>(batch);
        params.lines.weight = device_array<float4>(batch);
        params.lines.extra = device_array<float4>(batch);
        params.lines.shell_stats = device_array<int>(bcu::SS_COUNT);
        params.lines.shell_list = device_array<int>(scene.shell > 1 ? batch : 1);  // (the lines the walk lists for the rule: none where there is none)
        cudaMemset(params.lines.shell_stats, 0, bcu::SS_COUNT * sizeof(int));
        params.lines.share = device_array<float>(batch);
        params.lines.events = device_array<int>(batch);
        params.lines.flags = device_array<int>(batch);
        params.lines.pushes = device_array<int>(batch);
        params.lines.hit_share = device_array<float>(batch);
        params.lines.branch_gain = device_array<float>(batch);
        params.lines.key = device_array<std::uint64_t>(batch);
        params.lines.stream = device_array<std::uint64_t>(batch);
        params.lines.pixel = device_array<int>(batch);
        params.lines.rep = device_array<int>(batch);
        // The repetitions of a Flight read may overlap: the lines a repetition has left when its camera's lines are used up go on in the steps of the next (a line carries its repetition), and
        // only the last repetition has a tail. Two are open at most (`--open`), each with its own pixels and calibration samples (a line's are those of its repetition % the sets). Not for a read whose
        // first events go to files, and not where a batch could hold the same pixel of two repetitions (the first repetition keeps the row of a camera line that a later one takes).
        const bool carry = carry_option != 0 && tail_most > 0 && flight && repetitions > 1 && repetitions <= 100000 && first_events_path.empty() && direct_path.empty() && (kept.field == nullptr || static_cast<long long>(total) >= 2LL * batch);
        bcu::Targets targets{};
        targets.pixels[0] = flight ? repetition_pixels : pixels;
        targets.continuation[0] = flight ? samples.set[0].continuation : nullptr;
        const int open_most = carry ? std::max(2, std::min(open_option, bcu::OPEN_MOST)) : 1;
        params.lines.sets = open_most;
        for (int k = 1; k < open_most; ++k) {
            targets.pixels[k] = device_array<float4>(total);
            samples.set[k].cell = device_array<int>(total);
            samples.set[k].chart = device_array<int>(total);
            samples.set[k].local = device_array<float4>(total);
            samples.set[k].field = device_array<float4>(total);
            samples.set[k].continuation = device_array<float4>(total);
            targets.continuation[k] = samples.set[k].continuation;
        }
        bcu::Events& e = params.events;
        // The first hits of the picture (device/first_hits.cuh): one line a pixel, traced once below.
        params.first_hits = bcu::FirstHits{device_array<int>(total), device_array<float>(total), device_array<int>(total), width, height};
#ifdef BCU_WALK_COUNTERS
        walk_threads = 0;  // (the counting build's record is a line a launch index)
#endif
        params.pass_bound = std::max(0, pass_bound);
        params.walk_run = walk_threads > 0 ? std::max(0, walk_run) : 0;
        int walk_sms = 1;
        cudaDeviceGetAttribute(&walk_sms, cudaDevAttrMultiProcessorCount, device);
#ifdef BCU_WALK_COUNTERS
        tail_most = 0;  // (the counting build records the lines of the steps' walk)
#endif
        params.tail_events = std::max(1, tail_lines);
#ifdef BCU_TAIL_COUNTERS
        params.tail_mode = tail_mode;
        const std::size_t tail_slots = static_cast<std::size_t>(std::max(1, tail_most)) * (tail_mode == 3 ? 32 : 1);
        params.tail_record = device_array<bcu::TailRecord>(tail_slots);
        long long tail_seq = 0;
#endif
        bcu::LongLinesRecord long_record;
        const bool long_active = !long_lines_prefix.empty();
        if (long_active) {
            long_record.begin(params, batch, follow_pixels);
        }
        e.kind = device_array<int>(batch);
        e.cell = device_array<int>(batch);
        e.piece = device_array<int>(batch);
        e.back = device_array<int>(batch);
        e.steps = device_array<int>(batch);
        e.chain = device_array<int>(batch);
        e.length = device_array<float>(batch);
        e.rough = device_array<int>(batch);
        e.ready = device_array<int>(batch);
        e.chart = device_array<int>(batch);
        e.given = device_array<int>(batch);
        e.point = device_array<float4>(batch);
        e.world = device_array<float4>(batch);
        e.key = device_array<std::uint64_t>(batch);
        bcu::Queues queues{device_array<int>(batch), device_array<int>(batch), device_array<unsigned>(batch), device_array<int>(batch),
                           device_array<int>(bcu::Q_COUNT + 1), device_array<int>(2 * bcu::Q_COUNT), device_array<int>(batch), device_array<unsigned>(batch), nullptr,
                           bcu::sort_storage_bytes(batch)};
        queues.sort_storage = device_array<char>(queues.sort_bytes);
        params.queue_of = queues.queue_of;
        bcu::Directional prepared{device_array<float4>(batch), device_array<float4>(batch), device_array<float4>(batch),
                                  device_array<float4>(batch), device_array<float4>(batch), device_array<float4>(batch),
                                  device_array<float4>(batch), device_array<float4>(batch), device_array<float4>(batch),
                                  device_array<float>(batch), device_array<std::uint64_t>(batch), device_array<int>(batch),
                                  reinterpret_cast<bcu::RoughPrepared*>(scratch_holds_slots ? scratch : device_array<char>(law_bytes))};
        const bcu::DirectionalRead directional_read{device_array<int>(batch), device_array<int>(10), device_array<int>(batch), device_array<int>(batch), device_array<int>(batch), device_array<int>(batch), batch,
                                                    reinterpret_cast<bcu::Corners*>(scratch_holds_slots ? scratch + ((law_bytes + 15) & ~std::size_t(15)) : device_array<char>(corner_bytes))};
        bcu::DirectEvents direct{};
        if (run_direct) {
            direct.surface = bcu::Directional{device_array<float4>(batch), device_array<float4>(batch), device_array<float4>(batch),
                                              device_array<float4>(batch), device_array<float4>(batch), device_array<float4>(batch),
                                              device_array<float4>(batch), device_array<float4>(batch), device_array<float4>(batch),
                                              device_array<float>(batch), device_array<std::uint64_t>(batch), device_array<int>(batch), nullptr};
            direct.world = device_array<float4>(batch);
            direct.weight = device_array<float4>(batch);
            direct.key = device_array<std::uint64_t>(batch);
            direct.stream = device_array<std::uint64_t>(batch);
            direct.cover = device_array<float>(batch);
            direct.kind = device_array<int>(batch);
            direct.origin = device_array<int>(batch);
            direct.line = device_array<int>(batch);
            direct.cell = device_array<int>(batch);
            direct.mapped = device_array<float4>(batch);
            direct.counts = device_array<int4>(batch);
            direct.work = count_work ? device_array<int>(static_cast<std::size_t>(batch) * bcu::WORK_ROW) : nullptr;
            direct.queued = device_array<int>(1);
            direct.rank = device_array<int>(static_cast<std::size_t>(batch) + 1);
            direct.scan_bytes = bcu::direct_scan_bytes(batch);
            direct.scan_storage = device_array<char>(direct.scan_bytes);
        }

        // The lamp connections of the narrow lobes' lines (Reader::run split_surface): asked by the spawn, traced, added to the lines.
        bcu::SplitRequests split{};
        split.capacity = split_per_event * batch;
        if (split_per_event > 0) {
            split.segments = bcu::Segments{nullptr, split.capacity, device_array<float4>(split.capacity), device_array<float4>(split.capacity), device_array<float>(split.capacity)};
            split.contribution = device_array<float4>(split.capacity);
            split.line = device_array<int>(split.capacity);
        }
        split.count = device_array<int>(1);
        split.segments.count = split.count;
        params.split = split;

        const bcu::TraceFn trace = [&](const bcu::Segments& segments, int n, cudaStream_t cuda) {
            params.segments = segments;
            pipeline.launch_transmittance(params, n, cuda);
        };
        const bcu::SkyFn sky = [&](const bcu::SkyDraws& draws, int n, cudaStream_t cuda) {
            params.sky = draws;
            pipeline.launch_sky(params, n, cuda);
        };

        std::vector<float> camera(13);
        cudaMemcpy(camera.data(), scene.camera, 13 * sizeof(float), cudaMemcpyDeviceToHost);
        params.eye = make_float3(camera[0], camera[1], camera[2]);
        const float camera_length = std::sqrt(camera[3] * camera[3] + camera[4] * camera[4] + camera[5] * camera[5]);
        const float3 camera_forward = make_float3((1.0f / camera_length) * camera[3], (1.0f / camera_length) * camera[4], (1.0f / camera_length) * camera[5]);

        lap("lines, events, queues");
        std::FILE* first_file = nullptr;
        std::FILE* direct_file = nullptr;
        if (!first_events_path.empty()) {
            first_file = open_output(first_events_path);
            const std::int32_t head[2] = {width, height};
            std::fwrite(head, sizeof head, 1, first_file);
        }
        if (!direct_path.empty()) {
            direct_file = open_output(direct_path);
            const std::int64_t n = total;
            std::fwrite(&n, sizeof n, 1, direct_file);
        }

        long long lattices_owed = 0, lattices_early = 0, lattices_late = 0;
        long long calibrated_samples = 0, calibrated_nodes = 0, mixture_refused = 0, staged = 0, pending = 0, unread = 0, path_lines = 0, pool_peak = 0, passed = 0, last_most_passed = 0, counted_steps = 0, small_steps = 0;
        float steps_ms = 0.0f, small_ms = 0.0f, tail_ms = 0.0f, tail_longest_ms = 0.0f;
        long long tail_launches_seen = 0, tail_account[6] = {}, pre_readings = 0;
        long long queue_total[bcu::Q_COUNT] = {};

        // A step of the slots (docs/design.md, the steps): the next lines (the paths from the pool's top, then the camera's) into the free slots, walked, their events found
        // and classified, and the paths the layout of their events lets go on put in the pool. `bound`: the slots free at least (a launch's size). Nothing here waits for the
        // device but the profile's timers; the numbers of the step are copied once, to be read when it is done.
        long long step_seq = 0;
        const auto step_origin = std::chrono::steady_clock::now();  // (the profile's clock for the steps' starts)
        const auto run_step = [&](int bound, int path_bound) {
            const auto t2 = prof.begin(stream_cuda);
            bcu::launch_take(pool, d_wave, directional_read.counts, total, batch, soft_capacity, fan_a, fan_b, bcu::PASS_ROOM, bound, stream_cuda);
            bcu::launch_start(scene, width, height, stream, params.max_steps, params.first_hits, pool, params.lines, e, bound, stream_cuda);
            int n = bound;  // (what the profile counts: the lines the step takes, known where the profile reads them)
            bool last = false;  // (a step of the last lines: the walk goes on past smooth events)
            std::vector<int> events_before;
            int at = 0;
            if (profile) {
                cudaStreamSynchronize(stream_cuda);
                int w[bcu::W_COUNT] = {};
                cudaMemcpy(w, d_wave, sizeof w, cudaMemcpyDeviceToHost);
                n = w[bcu::W_STEP];
                last = w[bcu::W_LAST] != 0;
                at = w[bcu::W_AT];
                if (last) {
                    // (the events each line has had: after the walk the difference is what it went on past)
                    events_before.resize(static_cast<std::size_t>(n));
                    cudaMemcpy(events_before.data(), params.lines.events + at, events_before.size() * sizeof(int), cudaMemcpyDeviceToHost);
                }
            }
            float step_ms = prof.end(t2, stream_cuda, "step lines", n);
            const float step_start_ms = profile ? std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - step_origin).count() : 0.0f;
            const auto t3 = prof.begin(stream_cuda);
            if (params.walk_run > 0) {
                cudaMemsetAsync(pool.count + bcu::PP_WALK_TAKE, 0, sizeof(int), stream_cuda);
            }
            if (scene.shell > 1) {
                cudaMemsetAsync(params.lines.shell_stats + bcu::SS_LISTED, 0, sizeof(int), stream_cuda);  // (the lines this step's walk lists for the rule)
            }
            pipeline.launch(params, params.walk_run > 0 ? std::min(path_bound, walk_threads * walk_sms) : path_bound, stream_cuda);
            const float walk_ms = prof.end(t3, stream_cuda, "walk", n, last ? "  of it, the last lines' steps" : nullptr);
            step_ms += walk_ms;
            if (scene.shell > 1) {
                // The shell control, decided for the lines that leave their cell by a face, before any answer of the step is read.
                const auto t_shell = prof.begin(stream_cuda);
                bcu::launch_shell(scene, params.lines, e, bound, stream_cuda);
                step_ms += prof.end(t_shell, stream_cuda, "shell rule", n);
            }
            if (last) {
                std::vector<int> after(events_before.size());
                cudaMemcpy(after.data(), params.lines.events + at, after.size() * sizeof(int), cudaMemcpyDeviceToHost);
                for (std::size_t i = 0; i < after.size(); ++i) {
                    last_most_passed = std::max<long long>(last_most_passed, after[i] - events_before[i]);
                }
            }
            const auto t4 = prof.begin(stream_cuda);
            bcu::launch_classify(scene, params.lines, e, picture, queues, pool, directional_read, bound, stream_cuda);
            step_ms += prof.end(t4, stream_cuda, "classify", n);
            const auto t5 = prof.begin(stream_cuda);
            bcu::launch_prepare(scene, params.lines, e, picture, queues, prepared, directional_read, kept, bound, false, 0, stream_cuda);
            step_ms += prof.end(t5, stream_cuda, "prepare and mask", n);
            const auto t6 = prof.begin(stream_cuda);
            bcu::launch_spawn(scene, params.lines, e, pool, split, directional_read, prepared, spawn_work, bound, stream_cuda);
            step_ms += prof.end(t6, stream_cuda, "spawn layout", n);
            if (profile && last) {
                // (for the launches of the last lines: where each started, its lines, its walk and the step's time; the host waits at every stage of a profile run)
                std::printf("last lines' step %lld: start %s ms, %d lines, walk %s ms, step %s ms\n", step_seq, bcu::Profile::fixed(step_start_ms, 3).c_str(), n, bcu::Profile::fixed(walk_ms, 3).c_str(),
                            bcu::Profile::fixed(step_ms, 3).c_str());
            }
            if (profile) {
                ++counted_steps;
                steps_ms += step_ms;
                if (n < 1024) {
                    ++small_steps;
                    small_ms += step_ms;
                }
            }
            int* const report = host_report + (step_seq % 2) * REPORT_INTS;
            cudaMemcpyAsync(report, d_wave, bcu::W_COUNT * sizeof(int), cudaMemcpyDeviceToHost, stream_cuda);
            cudaMemcpyAsync(report + bcu::W_COUNT, pool.count, bcu::PP_COUNT * sizeof(int), cudaMemcpyDeviceToHost, stream_cuda);
            cudaEventRecord(report_done[step_seq % 2], stream_cuda);
        };

        // What the device's take_kernel takes of a step of `bound` lines from the state a report gives (the same arithmetic; used to know that the slots will be full, nothing depends on it being exact:
        // a step taken for nothing, or a reading of slots not full, is a loss of time and no more).
        const auto predicted_take = [&](const int* report, int bound) {
            const long long n0 = report[POOL_AT + bcu::PP_TOP], n1 = report[POOL_AT + bcu::PP_TOP1], mixed = std::min<long long>(report[POOL_AT + bcu::PP_MIXED], n0), owed = report[POOL_AT + bcu::PP_OWED];
            const long long filled = report[bcu::W_FILLED], remaining = total - static_cast<long long>(report[bcu::W_NEXT]), free_slots = std::min<long long>(batch - filled, bound);
            const long long u0 = fan_a - 1 + bcu::PASS_ROOM, u1 = u0 + fan_b, uc = fan_a + fan_b;
            const long long room = static_cast<long long>(soft_capacity) - n0 - n1 - static_cast<long long>(fan_b) * owed, clean = n0 - mixed;
            long long pc = std::min(std::min(clean, free_slots), room > 0 ? room / u0 : 0LL), pm = 0, p1 = 0, rest = room - u0 * pc;
            if (pc == clean) {
                pm = std::min(std::min(mixed, free_slots - pc), rest > 0 ? rest / u1 : 0LL);
                rest -= u1 * pm;
            }
            p1 = std::min(std::min(n1, free_slots - pc - pm), rest > 0 ? rest / u1 : 0LL);
            rest -= u1 * p1;
            if (pc + pm + p1 == 0 && n0 + n1 > 0 && free_slots > 0 && owed == 0) {
                pc = clean > 0 ? 1 : 0;
                pm = clean == 0 && mixed > 0 ? 1 : 0;
                p1 = clean == 0 && mixed == 0 ? 1 : 0;
                rest = room - u0 * pc - u1 * (pm + p1);
            }
            const long long paths = pc + pm + p1;
            return paths + std::max(0LL, std::min(std::min(remaining, free_slots - paths), rest / uc));
        };
        // A step the host knows takes nothing (the slots are full after the step before it): its stages are not launched, only the numbers it would report.
        const auto run_idle_step = [&]() {
            bcu::launch_idle_step(d_wave, stream_cuda);
            int* const report = host_report + (step_seq % 2) * REPORT_INTS;
            cudaMemcpyAsync(report, d_wave, bcu::W_COUNT * sizeof(int), cudaMemcpyDeviceToHost, stream_cuda);
            cudaMemcpyAsync(report + bcu::W_COUNT, pool.count, bcu::PP_COUNT * sizeof(int), cudaMemcpyDeviceToHost, stream_cuda);
            cudaEventRecord(report_done[step_seq % 2], stream_cuda);
        };

        // The last lines in one launch (docs/design.md, the last lines): the camera's lines are used up and the pool holds few paths. A thread takes a path of the pool and walks it and what it lets go on
        // (the first child in the thread, the others on its stack) until its bound, the slots are used up or the list is empty; the pool is then what is left and what the threads gave back. The report is the
        // step's (the same copy), so that the loop goes on with it as with a step's.
        const auto run_tail = [&](int threads) {
            const auto t2 = prof.begin(stream_cuda);
            bcu::launch_tail_begin(pool, d_wave, batch, soft_capacity, fan_b, threads, stream_cuda);
            int filled_before = 0;
            if (profile) {
                cudaStreamSynchronize(stream_cuda);
                cudaMemcpy(&filled_before, d_wave + bcu::W_FILLED, sizeof(int), cudaMemcpyDeviceToHost);
            }
            prof.end(t2, stream_cuda, "tail begin", threads);
            const auto t3 = prof.begin(stream_cuda);
#ifdef BCU_TAIL_COUNTERS
            const int width = threads * (tail_mode == 3 ? 32 : 1);
            cudaMemsetAsync(params.tail_record, 0, sizeof(bcu::TailRecord) * static_cast<std::size_t>(width), stream_cuda);
            pipeline.launch_tail(params, width, stream_cuda);
#else
            pipeline.launch_tail(params, threads, stream_cuda);
#endif
            const float walk_ms = prof.end(t3, stream_cuda, "tail walk", threads);
            const auto t4 = prof.begin(stream_cuda);
            bcu::launch_tail_end(pool, d_wave, stream_cuda);
            const float end_ms = prof.end(t4, stream_cuda, "tail end", threads);
#ifdef BCU_TAIL_COUNTERS
            if (!tail_record_prefix.empty()) {
                cudaStreamSynchronize(stream_cuda);
                std::vector<bcu::TailRecord> rec(static_cast<std::size_t>(width));
                cudaMemcpy(rec.data(), params.tail_record, sizeof(bcu::TailRecord) * rec.size(), cudaMemcpyDeviceToHost);
                std::FILE* f = std::fopen((tail_record_prefix + "." + std::to_string(tail_seq) + ".csv").c_str(), "w");
                std::fprintf(f, "launch,sm,lane,lines,passes,traces,depth,list_taken,next_taken,stack_taken,rough_events,smooth_events,trace,walk,classify,lobe,spawn,total\n");
                for (const bcu::TailRecord& r : rec) {
                    if (r.lines > 0) {
                        std::fprintf(f, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu\n", r.launch, r.sm, r.lane, r.lines, r.passes, r.traces, r.depth, r.list_taken, r.next_taken,
                                     r.stack_taken, r.rough_events, r.smooth_events, r.cycles[0], r.cycles[1], r.cycles[2], r.cycles[3], r.cycles[4], r.cycles[5]);
                    }
                }
                std::fclose(f);
                ++tail_seq;
            }
#endif
            if (profile) {
                int w[bcu::W_COUNT] = {}, c[bcu::PP_COUNT] = {};
                cudaMemcpy(w, d_wave, sizeof w, cudaMemcpyDeviceToHost);
                cudaMemcpy(c, pool.count, sizeof c, cudaMemcpyDeviceToHost);
                int clock_khz = 0;
                cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device);
                const float longest_ms = static_cast<float>(c[bcu::PP_TAIL_LONGEST]) * 1024.0f / static_cast<float>(clock_khz);
                tail_ms += walk_ms + end_ms;
                tail_longest_ms = std::max(tail_longest_ms, longest_ms);
                ++tail_launches_seen;
                std::printf("tail launch %lld: %d threads, %d lines walked, walk %s ms (the longest thread %s ms, the most lines a thread walked %d), end %s ms, the pool left %d paths\n", step_seq, threads,
                            w[bcu::W_FILLED] - filled_before, bcu::Profile::fixed(walk_ms, 3).c_str(), bcu::Profile::fixed(longest_ms, 3).c_str(), c[bcu::PP_TAIL_MOST],
                            bcu::Profile::fixed(end_ms, 3).c_str(), c[bcu::PP_TOP] + c[bcu::PP_TOP1]);
            }
            int* const report = host_report + (step_seq % 2) * REPORT_INTS;
            cudaMemcpyAsync(report, d_wave, bcu::W_COUNT * sizeof(int), cudaMemcpyDeviceToHost, stream_cuda);
            cudaMemcpyAsync(report + bcu::W_COUNT, pool.count, bcu::PP_COUNT * sizeof(int), cudaMemcpyDeviceToHost, stream_cuda);
            cudaEventRecord(report_done[step_seq % 2], stream_cuda);
        };

        // The values of the slots from `from` to `n` (the slots before `from` have theirs): their events classified and sorted by class, read by the queues (the row, the readiness
        // and the lobes' mask of each), the rows joined to their lines' values. What a lattice of lines needs of an event (ready, chart) is known after it.
        const auto run_values = [&](int from, int n) {
            bcu::Lines slots = params.lines;  // (the launches of a reading are as large as the slots it holds)
            slots.count = n;
            // The events the step left unclassified (all but those of a rough surface or a coat), and the surfaces of those that are directional prepared.
            const auto t3 = prof.begin(stream_cuda);
            bcu::launch_classify_late(scene, params.lines, e, picture, queues, n, stream_cuda);
            prof.end(t3, stream_cuda, "classify (reading)", n - from);
            const auto t3b = prof.begin(stream_cuda);
            bcu::launch_prepare(scene, slots, e, picture, queues, prepared, directional_read, kept, n, true, from, stream_cuda);
            prof.end(t3b, stream_cuda, "prepare and mask (reading)", n - from);
            const auto t4 = prof.begin(stream_cuda);
            bcu::run_sort(params.lines, queues, from, n - from, stream_cuda);
            prof.end(t4, stream_cuda, "sort", n - from);
            const auto t5 = prof.begin(stream_cuda);
            bcu::launch_diffuse(scene, slots, e, picture, queues, kept, stream_cuda);
            prof.end(t5, stream_cuda, "diffuse", n - from);
            const auto t6 = prof.begin(stream_cuda);
            bcu::launch_sky(scene, slots, picture, queues, stream_cuda);
            prof.end(t6, stream_cuda, "sky", n - from);
            const auto t7 = prof.begin(stream_cuda);
            bcu::launch_directional(scene, slots, e, picture, queues, kept, stream_cuda);
            prof.end(t7, stream_cuda, "directional", n - from);
            if (kept.field != nullptr) {  // (the kernel keeps the rows of the first repetition's lines only)
                bcu::launch_keep(slots, e, picture, kept, from, stream_cuda);
            }
            bcu::launch_value(scene, slots, e, picture, from, stream_cuda);
            if (flight) {
                bcu::launch_sample(scene, slots, e, picture, samples, params.eye, camera_forward, from, stream_cuda);
            }
        };

        // The reading of the first `n` slots, whose values are made: the direct term added, the lattices of the events that owe one (and have not given it) spawned, the lamp
        // connections traced, the value joined to the pixels.
        const auto run_finish = [&](int n) {
            bcu::Lines slots = params.lines;
            slots.count = n;
            if (run_direct) {
                bcu::launch_direct(scene, params.lines, e, picture, queues, kept, direct, budget - lines_budget, count_work, trace, sky, profile ? &prof : nullptr, scratch, scratch_bytes, stream_cuda);
            }
            const auto t8 = prof.begin(stream_cuda);
            bcu::launch_spawn_lattice(scene, slots, e, pool, samples, split, false, 0, stream_cuda);
            if (split.capacity > 0) {
                // (a slot asks as many lamp connections as there are sources at most: the buffers' capacity is that of all the slots)
                const int asked = std::min(split.capacity, split_per_event * n);
                trace(split.segments, asked, stream_cuda);
                bcu::launch_split_apply(params.lines, split, asked, stream_cuda);
            }
            if (long_active) {
                long_record.contributions(slots, picture, n, stream_cuda);
            }
#ifdef BCU_CENSUS
            bcu::launch_census(slots, e, picture, d_census, stream_cuda);
            std::printf("READING slots %d\n", n);
#endif
            bcu::launch_scatter(slots, picture, targets, static_cast<float>(reader_g * reader_g), stream_cuda);
            prof.end(t8, stream_cuda, "paths", n);
            if (want_stats) {
                bcu::launch_record(slots, e, picture, frame_klass, frame_direct, frame_cell, d_stats, stream_cuda);
            }
        };

        // The camera's lines of the slots just read to the files that record them (the first events, the direct term of each line): only when asked for.
        const auto write_camera_files = [&](int filled, int repetition) {
            if (filled <= 0) {
                return;
            }
            cudaStreamSynchronize(stream_cuda);
            const std::size_t m = static_cast<std::size_t>(filled);
            const auto mode = download(params.lines.mode, m), pixel_of = download(params.lines.pixel, m);
            // A record goes where its pixel's place is (the files are in the order of the pixels, a repetition after the other).
            const auto place = [&](std::FILE* f, long long base, std::size_t size, int q) {
                std::fseek(f, static_cast<long>(base + (static_cast<long long>(repetition) * total + pixel_of[static_cast<std::size_t>(q)]) * static_cast<long long>(size)), SEEK_SET);
            };
            const auto kind = download(e.kind, m);
            std::vector<int> cell, piece, back;
            std::vector<float4> point, world;
            if (first_file) {
                cell = download(e.cell, m), piece = download(e.piece, m), back = download(e.back, m);
                point = download(e.point, m), world = download(e.world, m);
            }
            std::vector<float4> mapped;
            std::vector<int4> counts;
            std::vector<int> work;
            std::vector<std::uint64_t> line_keys;
            if (direct_file) {
                // One record a line: the key, the sum of the pairs done, the counts (done, pending, not read) and the reason the event is not in the stage
                // (compare_direct.py), then the work of the pairs.
                mapped = download(direct.mapped, m);
                counts = download(direct.counts, m);
                work = download(direct.work, m * bcu::WORK_ROW);
                line_keys = download(e.key, m);
            }
            for (int q = 0; q < filled; ++q) {
                if (mode[static_cast<std::size_t>(q)] != bcu::LINE_CAMERA) {
                    continue;
                }
                const std::size_t i = static_cast<std::size_t>(q);
                if (first_file) {
                    place(first_file, 2 * sizeof(std::int32_t), sizeof(FirstEvent), q);
                    FirstEvent r{};
                    r.kind = kind[i];
                    r.cell = cell[i];
                    r.piece = piece[i];
                    r.side = kind[i] == bcu::KIND_EVENT ? (back[i] ? -1 : 1) : 0;
                    r.distance = point[i].w;
                    r.point[0] = world[i].x, r.point[1] = world[i].y, r.point[2] = world[i].z;
                    r.passes = 0;  // (the world trace crosses no cells a line is counted in)
                    r.face = -1;
                    std::fwrite(&r, sizeof r, 1, first_file);
                }
                if (direct_file) {
                    const float mm[3] = {mapped[i].x, mapped[i].y, mapped[i].z};
                    const std::int32_t cc[4] = {counts[i].w == 0 ? scene.light_pairs - counts[i].y - counts[i].z : 0, counts[i].y, counts[i].z, counts[i].w};
                    const std::uint64_t key = line_keys[i];
                    place(direct_file, sizeof(std::int64_t), sizeof key + sizeof mm + sizeof cc + bcu::WORK_ROW * sizeof(int), q);
                    std::fwrite(&key, sizeof key, 1, direct_file);
                    std::fwrite(mm, sizeof mm, 1, direct_file);
                    std::fwrite(cc, sizeof cc, 1, direct_file);
                    std::fwrite(&work[bcu::WORK_ROW * i], bcu::WORK_ROW * sizeof(int), 1, direct_file);
                    staged += cc[3] == 0 && kind[i] == bcu::KIND_EVENT;
                    pending += cc[1] > 0;
                    unread += cc[2] > 0;
                }
            }
        };

        // The steps of a repetition: each takes the paths the pool holds (the last put first) and the camera's next lines into the free slots. When the slots are full, or
        // a step takes nothing (no path can go on without a reading), the slots are read; the repetition ends when a step finds the slots empty and takes nothing.
        cudaMemset(pool.count, 0, bcu::PP_COUNT * sizeof(int));
        cudaMemset(queues.counts, 0, bcu::Q_COUNT * sizeof(int));
        cudaMemset(split.count, 0, sizeof(int));
        cudaMemset(picture.value, 0, static_cast<std::size_t>(batch) * sizeof(float4));
        cudaMemset(e.rough, 0, static_cast<std::size_t>(batch) * sizeof(int));
        cudaMemset(e.ready, 0, static_cast<std::size_t>(batch) * sizeof(int));
        cudaMemset(e.chart, 0xff, static_cast<std::size_t>(batch) * sizeof(int));
        cudaMemset(e.given, 0, static_cast<std::size_t>(batch) * sizeof(int));
        cudaDeviceSynchronize();
        lap("camera and the device");
        {
            const auto t_first = prof.begin(stream_cuda);
            pipeline.launch_first_hits(params, stream_cuda);
            prof.end(t_first, stream_cuda, "first hits", total);
            // The camera's list (the smooth first hits first): its scan runs in the picture's pixels, which are zeroed again after it.
            const auto t_list = prof.begin(stream_cuda);
            bcu::launch_camera_list(scene, params.first_hits, reinterpret_cast<int*>(pixels), camera_storage, camera_storage_bytes, stream_cuda);
            cudaMemsetAsync(pixels, 0, static_cast<std::size_t>(total) * sizeof(float4), stream_cuda);
            prof.end(t_list, stream_cuda, "camera list", total);
            cudaStreamSynchronize(stream_cuda);
            lap("first hits");
        }
        const auto read_start = std::chrono::steady_clock::now();  // the read of the frame: the steps
        long long steps = 0, readings = 0, fill_sum = 0, split_most = 0;
        std::vector<std::chrono::steady_clock::time_point> repetition_end;  // (where each repetition, a frame read after the one before it in the same process, ended)
        // A repetition's buffers: its pixels and its calibration samples (the set of its number % the sets) start empty.
        const auto begin_repetition = [&](int repetition) {
            if (flight) {
                const int set = repetition % open_most;
                cudaMemsetAsync(targets.pixels[set], 0, static_cast<std::size_t>(total) * sizeof(float4), stream_cuda);
                cudaMemsetAsync(samples.set[set].cell, 0xff, static_cast<std::size_t>(total) * sizeof(int), stream_cuda);
                cudaMemsetAsync(samples.set[set].continuation, 0, static_cast<std::size_t>(total) * sizeof(float4), stream_cuda);
            }
        };
        // A repetition is closed: its samples calibrate its pixels, which join the mean of the repetitions.
        long long repetitions_closed = 0;
        const auto close_repetition = [&](int repetition) {
            if (flight) {
                const int set = repetition % open_most;
                const auto t9 = prof.begin(stream_cuda);
                const bcu::CalibrationStats c = bcu::run_calibration(scene, samples.set[set], targets.pixels[set], width, height, scratch, scratch_bytes, stream_cuda);
                prof.end(t9, stream_cuda, "calibrate", static_cast<int>(c.entries));
                bcu::launch_add(pixels, targets.pixels[set], total, stream_cuda);
                cudaStreamSynchronize(stream_cuda);
                calibrated_samples += c.samples;
                calibrated_nodes += c.nodes;
            }
            ++repetitions_closed;
            repetition_end.push_back(std::chrono::steady_clock::now());
        };
        kept.reuse = kept.field != nullptr ? 1 : 0;
        direct.sample = static_cast<std::uint64_t>(first_repetition);
        direct.line_rep = params.lines.rep;
        params.lines.sample = static_cast<std::uint64_t>(first_repetition);
        constexpr int OLDEST_WAIT = 64;  // (the steps made while the oldest open repetition has lines left, at most, before it is read to its end)
        int* const repetition_counts = carry ? device_array<int>(2) : nullptr;
        long long open_refused = 0, open_closed_early = 0;  // (the times a third repetition would have begun, and the times the oldest was closed before the next began)
        // A segment of repetitions: the camera's lines of the repetition `camera_rep` are taken, and (where repetitions overlap) those of the next while the first has lines left; the segment ends
        // when what the lines hold is read to its end (the last repetition's tail, or the oldest open repetition's when a third would begin) and its open repetitions are closed.
        for (int repetition = 0; repetition < repetitions;) {
            int camera_rep = repetition;
            std::vector<int> open{camera_rep};  // (the repetitions that have lines in the steps or the pool: two at most)
            bool draining = false;
            begin_repetition(camera_rep);
            params.lines.camera_rep = camera_rep;
            cudaMemsetAsync(d_wave, 0, bcu::W_COUNT * sizeof(int), stream_cuda);
            // A step is launched without waiting for the device; the host reads the numbers of the step before it (one step late), or of the step itself where the profile
            // or a file of the first events asks for the arrays as they are. A report is of use only if its step was launched after the last reading was.
            int filled_known = 0;  // (the slots taken at the last report: never more than the slots hold, so that batch - filled_known slots are free at least)
            long long valid_from = 0, since_first = 0;
            step_seq = 0;
            // The launches of a step are as large as the lines it can take: at most the free slots, the pool's paths and the camera's lines left. The host knows these
            // as of the last report it read, and bounds what the steps launched since (each lets go on fan_a paths a line and owes a lattice) and a reading (which
            // spawns the lattices owed) added; the device takes no more lines than the bound it is given.
            struct Launched {
                int bound;
                bool reading_before;
                bool early_before;  // the lattices the last batch owed were spawned before it was read (the pool grew by them, the slots were not emptied)
            };
            std::vector<Launched> since;   // the steps launched after the step of the last report used
            bool predicted_full = false;   // the step in flight is known to fill the slots: the step after it takes nothing and is not launched
            long long top_seen = 0, owed_seen = 0, next_seen = 0;
            int filled_seen = 0;
            bool reading_next = false, early_next = false;
            int early_n = 0;  // the slots whose values were made before the last batch was read (the lattices of their events were spawned then)
            // (the bound of the lines of a step, and of those among them that are paths, which the walk traces)
            int path_bound = 1;
            long long top_bound = 0;  // (the most paths the pool may hold as of the step to come, and the most slots filled)
            int filled_bound = 0;
            const auto step_bound = [&]() {
                long long top = top_seen, owed = owed_seen;
                int filled = filled_seen;
                const auto reading = [&] {
                    top += static_cast<long long>(fan_b) * owed;
                    owed = 0;
                    filled = 0;
                };
                const auto early = [&] {
                    top += static_cast<long long>(fan_b) * owed;
                    owed = 0;
                };
                for (const Launched& s : since) {
                    if (s.reading_before) {
                        reading();
                    }
                    if (s.early_before) {
                        early();
                    }
                    // (a path of the step may go on past smooth events pass_bound times, each leaving a path in the pool besides the ones its last event gives)
                    top += static_cast<long long>(fan_a + params.pass_bound) * s.bound;
                    owed += s.bound;
                }
                if (reading_next) {
                    reading();
                }
                if (early_next) {
                    early();
                }
                top_bound = top;
                filled_bound = filled;
                const long long lines = std::min<long long>(batch - filled, top + (total - next_seen));
                path_bound = static_cast<int>(std::max<long long>(1, std::min<long long>(batch - filled, top)));
                return static_cast<int>(std::max<long long>(1, lines));
            };
            // The camera's lines of `camera_rep` are all taken and every step has reported: where repetitions overlap, the next repetition begins in the same steps, beside the lines this one has left,
            // once the one before is closed (it has no line left: its pixels are calibrated and join the mean). When it has lines left a third would begin: the segment is read to its end instead
            // (the tail, as without overlap), and both open repetitions are closed then.
            bool boundary_read = false;  // (the slots were read at the boundary of the repetitions that is waited at)
            // The filled slots are read now (all of them: the values, the direct term, the lattices owed, the scatter), the slots are free again.
            const auto read_slots_now = [&]() {
                run_values(early_n, filled_seen);
                run_finish(filled_seen);
                early_n = 0;
                bcu::Lines read_slots = params.lines;
                read_slots.count = filled_seen;
                bcu::launch_clear(read_slots, e, picture, pool, queues, split, d_wave, stream_cuda);
                reading_next = true;
                predicted_full = false;
                filled_seen = 0;
                filled_known = 0;
            };
            int waited = 0, oldest_slots = 0;  // (the iterations of the wait for the oldest repetition, and the slots of it that are not read yet)
            const auto next_repetition = [&]() {
                oldest_slots = 0;
                if (!carry || draining || camera_rep + 1 >= repetitions || next_seen < total || !since.empty()) {
                    return false;
                }
                if (!boundary_read) {
                    // The slots of the repetition are read now, as they were at its end without overlap (a batch with the camera's lines of two repetitions costs more in the stages than the two
                    // batches apart: measured, two_lamps and blog_mirror), and the lattices they owe, if any, are what the repetition leaves with the paths of the pool.
                    boundary_read = true;
                    if (filled_seen > 0) {
                        read_slots_now();
                        int pc[bcu::PP_COUNT] = {};
                        cudaStreamSynchronize(stream_cuda);
                        cudaMemcpy(pc, pool.count, sizeof pc, cudaMemcpyDeviceToHost);
                        top_seen = pc[bcu::PP_TOP] + pc[bcu::PP_TOP1];
                        owed_seen = 0;
                    }
                }
                if (top_seen == 0 && filled_seen == 0) {
                    draining = true;  // (nothing is left of the repetitions: they are closed as without overlap)
                    return false;
                }
                if (top_seen > tail_most) {
                    return false;  // (the pool holds more than the last lines' launch takes: its paths fill the card by themselves, the camera's next lines begin where the tail would have)
                }
                if (static_cast<int>(open.size()) == open_most) {
                    bcu::count_repetition_items(params.lines, pool, open.front(), repetition_counts, stream_cuda);
                    int counts[2] = {};
                    cudaMemcpyAsync(counts, repetition_counts, sizeof counts, cudaMemcpyDeviceToHost, stream_cuda);
                    cudaStreamSynchronize(stream_cuda);
                    if (counts[0] + counts[1] > 0) {
                        oldest_slots = counts[1];
                        // The oldest repetition has lines left: the steps go on without the camera's next lines (what the lines of both repetitions hold is read, a generation at a reading, as the
                        // steps do) until it has none; after OLDEST_WAIT of them a third would begin: the segment is read to its end instead (the tail), both repetitions closed then.
                        if (++waited > OLDEST_WAIT) {
                            draining = true;
                            ++open_refused;
                        }
                        return false;
                    }
                    waited = 0;
                    oldest_slots = 0;
                    close_repetition(open.front());
                    open.erase(open.begin());
                    ++open_closed_early;
                }
                ++camera_rep;
                open.push_back(camera_rep);
                begin_repetition(camera_rep);
                boundary_read = false;
                params.lines.camera_rep = camera_rep;
                cudaMemsetAsync(d_wave + bcu::W_NEXT, 0, sizeof(int), stream_cuda);
                next_seen = 0;
                return true;
            };
            for (;; ++step_seq) {
                // (what is done here is not a step: the step's number stays, and the reports of the steps before it stay valid)
                for (;;) {
                    if (next_repetition()) {
                        continue;
                    }
                    if (oldest_slots > 0 && !draining && filled_seen > 0 && since.empty()) {
                        // The oldest repetition has lines in slots that are not read: the slots are read now (their lattices are its next lines), not when they are full.
                        read_slots_now();
                        oldest_slots = 0;
                        continue;
                    }
                    if (tail_most > 0 && next_seen >= total && since.empty() && filled_seen > 0 && owed_seen > 0 && !reading_next && !early_next && early_n == 0 && pre_reading) {
                        // The last lines are about to be walked in one launch and the slots hold events that owe lattices: the slots are read first, so that the lattices' lines are walked in the same
                        // launch as the paths the pool holds (two tails one after the other cost the sum of their longest chains, one the longer). Where the pool then holds more than the launch
                        // takes, the steps walk it as they do, and the test comes again after them.
                        step_bound();
                        const bool waiting_now = carry && !draining && camera_rep + 1 < repetitions && open.size() == static_cast<std::size_t>(open_most);
                        if (!waiting_now && top_bound > 0 && top_bound <= tail_most && filled_bound < batch) {
                            read_slots_now();
                            if (long_active) {
                                long_record.clear(batch, stream_cuda);
                            }
                            int pc[bcu::PP_COUNT] = {};
                            cudaStreamSynchronize(stream_cuda);
                            cudaMemcpy(pc, pool.count, sizeof pc, cudaMemcpyDeviceToHost);
                            top_seen = pc[bcu::PP_TOP] + pc[bcu::PP_TOP1];
                            owed_seen = 0;
                            ++pre_readings;
                            continue;
                        }
                    }
                    break;
                }
                const int bound = step_bound();
                // Once the camera's lines may be used up the steps may be the last lines' (the walk goes on past smooth events and puts any number of paths in the pool):
                // the next step's size is known from the report of the step before it, which is waited for.
                long long camera_taken = next_seen;
                for (const Launched& s : since) {
                    camera_taken += s.bound;
                }
                // The last lines: the camera's lines are all taken and every step has reported, and the pool holds few paths: one launch walks them to their end.
                const bool waiting = carry && !draining && camera_rep + 1 < repetitions && open.size() == static_cast<std::size_t>(open_most);  // (the oldest repetition is waited for, no tail)
                const bool tail = !waiting && tail_most > 0 && next_seen >= total && since.empty() && top_bound > 0 && top_bound <= tail_most && filled_bound < batch;
                const bool idle = predicted_full && !tail;
                predicted_full = false;
                const bool wait = eager || camera_taken >= total || tail || idle;
                if (tail) {
                    run_tail(static_cast<int>(top_bound));
                } else if (idle) {
                    run_idle_step();
                    since.push_back({0, reading_next, early_next});
                } else {
                    run_step(bound, path_bound);
                    since.push_back({bound, reading_next, early_next});
                }
                reading_next = false;
                early_next = false;
                const long long read_seq = wait ? step_seq : step_seq - 1;
                if (read_seq < valid_from) {
                    continue;
                }
                cudaEventSynchronize(report_done[read_seq % 2]);
                const int* const report = host_report + (read_seq % 2) * REPORT_INTS;
                if (report[POOL_AT + bcu::PP_DROPPED] > 0 || report[POOL_AT + bcu::PP_TOP] + report[POOL_AT + bcu::PP_TOP1] > pool.capacity) {
                    throw std::runtime_error("the pool of paths is full: more paths were asked than it holds");
                }
                mixture_refused = report[POOL_AT + bcu::PP_MIXTURE];
                pool_peak = std::max<long long>(pool_peak, report[POOL_AT + bcu::PP_TOP] + report[POOL_AT + bcu::PP_TOP1]);
                filled_known = report[bcu::W_FILLED];
                // (the steps launched after this one are those of `since` past it; the report's numbers are the ones as of its step)
                since.erase(since.begin(), since.begin() + std::min<std::size_t>(since.size(), static_cast<std::size_t>(read_seq + 1 - since_first)));
                since_first = read_seq + 1;
                top_seen = report[POOL_AT + bcu::PP_TOP] + report[POOL_AT + bcu::PP_TOP1];
#ifdef BCU_CENSUS
                std::printf("STEP %lld took %d (camera %d) filled %d pool %d owed %d next %d\n", read_seq, report[bcu::W_STEP], report[bcu::W_CAMERA], report[bcu::W_FILLED], report[POOL_AT + bcu::PP_TOP] + report[POOL_AT + bcu::PP_TOP1], report[POOL_AT + bcu::PP_OWED], report[bcu::W_NEXT]);
#endif
                owed_seen = report[POOL_AT + bcu::PP_OWED];
                next_seen = report[bcu::W_NEXT];
                filled_seen = filled_known;
                if (next_repetition()) {
                    continue;
                }
                // The step in flight, if it is the only one and no reading came between, takes what the device's take makes of the state this report gives: where that fills the slots the step after it takes nothing.
                predicted_full = since.size() == 1 && since[0].bound > 0 && !since[0].reading_before && !since[0].early_before && report[bcu::W_LAST] == 0 &&
                                 filled_known + predicted_take(report, since[0].bound) >= batch;
                if (report[bcu::W_STEP] != 0) {
                    continue;
                }
                if (filled_known == 0) {
                    if (top_seen > 0) {
                        continue;  // (the slots were read at the boundary of repetitions and the pool holds their lattices: the next step takes them)
                    }
                    break;
                }
                // The step took nothing and the slots hold lines. When the camera's lines are used up and nothing waits in the pool, the last batch is read in two parts: the values of its
                // events first (they say which are ready), the lattices they owe spawned for as many free slots as there are, and the steps go on; the rest is read once at the end.
                if (early_n == 0 && next_seen >= total && top_seen == 0 && owed_seen > 0 && filled_known < batch) {
                    run_values(0, filled_known);
                    bcu::launch_queue_totals(queues, d_wave, stream_cuda);
                    const int room = batch - filled_known;
                    cudaMemcpyAsync(pool.count + bcu::PP_EARLY_ROOM, &room, sizeof room, cudaMemcpyHostToDevice, stream_cuda);
                    bcu::Lines held = params.lines;
                    held.count = filled_known;
                    bcu::launch_spawn_lattice(scene, held, e, pool, samples, split, true, reader_g * reader_g, stream_cuda);
                    early_n = filled_known;
                    early_next = true;
                    valid_from = step_seq + 1;
                    continue;
                }
                run_values(early_n, filled_known);
                run_finish(filled_known);
                early_n = 0;
                if (eager && (!first_events_path.empty() || !direct_path.empty())) {
                    write_camera_files(filled_known, repetition);
                }
                bcu::Lines read_slots = params.lines;
                read_slots.count = filled_known;
                bcu::launch_clear(read_slots, e, picture, pool, queues, split, d_wave, stream_cuda);
                if (long_active) {
                    long_record.clear(batch, stream_cuda);
                }
                reading_next = true;
                predicted_full = false;
                filled_known = 0;
                valid_from = step_seq + 1;
            }
            if (cudaStreamSynchronize(stream_cuda) != cudaSuccess) {
                throw std::runtime_error(std::string("read: ") + cudaGetErrorString(cudaGetLastError()));
            }
            {
                int w[bcu::W_COUNT] = {};
                cudaMemcpy(w, d_wave, sizeof w, cudaMemcpyDeviceToHost);
                steps += w[bcu::W_STEPS];
                readings += w[bcu::W_FLUSHES];
                fill_sum += w[bcu::W_FILL_SUM];
                path_lines += w[bcu::W_PATH_LINES];
                split_most = std::max<long long>(split_most, w[bcu::W_SPLIT_MOST]);
                for (int k = 1; k < bcu::Q_COUNT; ++k) {
                    queue_total[k] += w[bcu::W_QUEUED + k];
                }
            }
            {
                int count[bcu::PP_COUNT] = {};
                cudaMemcpy(count, pool.count, sizeof count, cudaMemcpyDeviceToHost);
                passed = count[bcu::PP_PASSED];  // (the pool's count is the whole read's)
                lattices_owed = count[bcu::PP_OWED_ALL];
                lattices_early = count[bcu::PP_GIVEN_EARLY];
                lattices_late = count[bcu::PP_GIVEN_LATE];
                for (int k = 0; k < 6; ++k) {
                    tail_account[k] = count[bcu::PP_TAIL_LAUNCHES + k];
                }
            }
            if (split_most > split.capacity) {
                throw std::runtime_error("the lamp connections of the lines are more than their buffers hold");
            }
            // Each repetition is one observation: its samples calibrate its pixels before they join the mean of the repetitions (the older one first).
            for (const int r : open) {
                close_repetition(r);
            }
            repetition = camera_rep + 1;
        }
        lap("the waves and the calibration");
        const auto read_end = std::chrono::steady_clock::now();  // (the read: the waves and the calibration; the picture's copy to the host is apart)
        if (flight) {
            std::printf("calibration: %lld samples, %lld nodes\n", calibrated_samples, calibrated_nodes);
        }
        if (repetitions > 1) {
            // The read of each frame (the first is the one `the read` below begins with; a second frame has the lists, buffers and local memory of the first).
            if (carry) {
                std::printf("repetitions overlap: %lld repetitions closed while the next one was read, %lld times a third would have begun\n", open_closed_early, open_refused);
            }
            std::printf("frames:");
            for (std::size_t r = 0; r < repetition_end.size(); ++r) {
                const auto from = r == 0 ? read_start : repetition_end[r - 1];
                std::printf(" %zu: %.1f ms;", r + 1, std::chrono::duration<float, std::milli>(repetition_end[r] - from).count());
            }
            std::printf("\n");
        }
        if (!png_path.empty()) {
            cudaStreamSynchronize(stream_cuda);
            bcu::write_png_from_card(png_path, pixels, width, height, static_cast<float>(repetitions), stream_cuda);
        }
        cudaMemcpy(host_pixels, pixels, static_cast<std::size_t>(total) * sizeof(float4), cudaMemcpyDeviceToHost);
        const float4* const value = host_pixels;
        const auto copied = std::chrono::steady_clock::now();
        lap("picture to the host");
        std::vector<int> klass, cell_of;
#ifdef BCU_CENSUS
        {
            cudaDeviceSynchronize();
            unsigned long long c[11 * 10] = {};
            cudaMemcpy(c, d_census, sizeof(c), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 11; ++k) {
                std::printf("CENSUS class %d lines %llu events %llu ended %llu empty %llu shell %llu other %llu light %.3f negative %.3f throughput %.3f\n", k, c[10 * k], c[10 * k + 1], c[10 * k + 2], c[10 * k + 3], c[10 * k + 4], c[10 * k + 5],
                            static_cast<float>(c[10 * k + 6]) / 65536.0f, static_cast<float>(c[10 * k + 7]) / 65536.0f, static_cast<float>(c[10 * k + 8]) / 65536.0f);
            }
        }
#endif
        std::printf("steps %lld and readings %lld, %lld lines of paths (%lld taken from the pool, %lld the walk went on with past smooth events), the slots held %s a reading (of %d), the pool held %lld paths at most; events whose field law is a mixture of two wide lobes (not read): %lld\n",
                    steps, readings, path_lines + passed, path_lines, passed, bcu::Profile::fixed(readings > 0 ? static_cast<float>(fill_sum) / static_cast<float>(readings) : 0.0f, 1).c_str(), batch, pool_peak, mixture_refused);
        // The lattices of lines the events owed, and when each was given (every event gives its lattice once: the two sums are the first number).
        std::printf("lattices owed %lld, given before the last batch was read %lld, given at a reading %lld%s; a line goes on past at most %d smooth events in a launch\n", lattices_owed, lattices_early, lattices_late,
                    lattices_early + lattices_late == lattices_owed ? "" : " (NOT EQUAL)", params.pass_bound);
        if (scene.shell > 1) {
            int s[bcu::SS_COUNT] = {};
            cudaMemcpy(s, params.lines.shell_stats, sizeof(s), cudaMemcpyDeviceToHost);
            std::printf("the shell rule (shell %d): incoming entry located %d, found %d, trials %d, lines ended %d; outgoing entry of the next region located %d, found %d, trials %d, lines ended %d\n", scene.shell, s[bcu::SS_IN_LOCATE],
                        s[bcu::SS_IN_VALID], s[bcu::SS_IN_TRIALS], s[bcu::SS_IN_STOPS], s[bcu::SS_OUT_LOCATE], s[bcu::SS_OUT_VALID], s[bcu::SS_OUT_TRIALS], s[bcu::SS_OUT_STOPS]);
            std::printf("the shell rule's kernel took %d lines in the steps (of them %d whose first answer is a smooth event, which wait a step for their pass)\n", s[bcu::SS_CANDIDATES], s[bcu::SS_SMOOTH]);
        }
        if (tail_most > 0) {
            std::printf("the last lines in one launch: %lld launches, %lld lines walked in them, %lld paths given back to the pool, %lld children past a thread's stack of %d, the deepest stack %lld, a thread walks %d lines at most\n",
                        tail_account[0], tail_account[1], tail_account[2], tail_account[3], bcu::TAIL_STACK, tail_account[4], params.tail_events);
        }
        if (want_stats) {
            // The kinds of the first events and what became of the rows (only when asked for: the profile or a file).
            const auto counts = download(d_stats, 24);
            const unsigned long long* path_kind = counts.data();
            const unsigned long long* by_kind = counts.data() + 8;
            const unsigned long long* rough_mask = counts.data() + 16;
            klass = download(frame_klass, static_cast<std::size_t>(total));
            long long by_class[16] = {};
            for (int q = 0; q < total; ++q) {
                ++by_class[klass[static_cast<std::size_t>(q)] & 15];
            }
            std::printf("queues: diffuse %lld, directional %lld, sky %lld (%d lines a batch, %d batches)\n", queue_total[bcu::Q_DIFFUSE],
                        queue_total[bcu::Q_DIRECTIONAL], queue_total[bcu::Q_SKY], batch, (total + batch - 1) / batch);
            std::printf("first events of %d lines: event %llu, ended %llu, no rays %llu, empty space %llu, unset %llu\n", total, by_kind[1], by_kind[3], by_kind[4], by_kind[5], by_kind[0]);
            std::printf("row classes: read by fit %lld, read by products %lld, no patch %lld, directional (rough law) %lld, partial %lld, not an event %lld, coated %lld, glass %lld, mirror %lld\n",
                        by_class[bcu::ROW_READ], by_class[bcu::ROW_READ_PRODUCTS], by_class[bcu::ROW_NO_PATCH], by_class[bcu::ROW_DIRECTIONAL],
                        by_class[bcu::ROW_PARTIAL], by_class[bcu::ROW_NOT_EVENT], by_class[bcu::ROW_COATED],
                        by_class[bcu::ROW_GLASS], by_class[bcu::ROW_MIRROR]);
            std::printf("the paths' first answers: event %llu, ended %llu, no rays %llu, empty space %llu\n", path_kind[bcu::KIND_EVENT], path_kind[bcu::KIND_ENDED], path_kind[bcu::KIND_NO_RAYS], path_kind[bcu::KIND_EMPTY_SPACE]);
            std::printf("rough lines of the camera events: branch %llu, narrow reflections %llu, narrow diffuse %llu, both lobes %llu; branch and a narrow diffuse lobe %llu\n",
                        rough_mask[4], rough_mask[1], rough_mask[2], rough_mask[3], rough_mask[6]);
            std::printf("sky: read %lld, a lamp's disc %lld; patches of squares: read by the leaving fit %lld, narrow lobe or branch %lld, response row %lld\n",
                        by_class[bcu::ROW_SKY], by_class[bcu::ROW_SKY_LAMP], by_class[bcu::ROW_LANDED], by_class[bcu::ROW_NARROW], by_class[bcu::ROW_RESPONSE]);
        }
        if (frame_cell != nullptr) {
            cell_of = download(frame_cell, static_cast<std::size_t>(total));
        }
        lap("statistics");
        // A picture as the CPU's (height, width, 3) float32 array of a .npy file (version 1.0), each pixel divided by `divisor`.
        const auto write_npy = [&](const std::string& file, const float4* pixels_host, float divisor) {
            std::FILE* f = open_output(file);
            std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(height) + ", " + std::to_string(width) + ", 3), }";
            while ((10 + header.size() + 1) % 64 != 0) {
                header += ' ';
            }
            header += '\n';
            const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
            const std::uint16_t length = static_cast<std::uint16_t>(header.size());
            std::fwrite(magic, 1, 8, f);
            std::fwrite(&length, 2, 1, f);
            std::fwrite(header.data(), 1, header.size(), f);
            for (int q = 0; q < total; ++q) {
                const std::size_t i = static_cast<std::size_t>(q);
                const float mean[3] = {pixels_host[i].x / divisor, pixels_host[i].y / divisor, pixels_host[i].z / divisor};
                std::fwrite(mean, sizeof mean, 1, f);
            }
            std::fclose(f);
        };
        if (!npy_path.empty()) {
            write_npy(npy_path, value, static_cast<float>(repetitions));
        }
        if (frame_direct != nullptr) {
            write_npy(direct_npy_path, download(frame_direct, static_cast<std::size_t>(total)).data(), 1.0f);
        }
        if (!picture_path.empty()) {
            // The same record as the CPU's field dump (export/field_dump.cpp): mean(3 floats), class and cell (ints).
            std::FILE* f = open_output(picture_path);
            const std::int32_t head[2] = {width, height};
            std::fwrite(head, sizeof head, 1, f);
            for (int q = 0; q < total; ++q) {
                const std::size_t i = static_cast<std::size_t>(q);
                const float mean[3] = {value[i].x, value[i].y, value[i].z};
                const std::int32_t tail[2] = {klass[i], cell_of[i]};
                std::fwrite(mean, sizeof mean, 1, f);
                std::fwrite(tail, sizeof tail, 1, f);
            }
            std::fclose(f);
        }
        {
            const auto seconds = [](auto a, auto b) { return bcu::Profile::fixed(std::chrono::duration<float>(b - a).count(), 3); };
            std::printf("wall: loading %s s, preparation %s s, the read %s s, the picture to the host %s s (the whole %s s, the picture's files not counted)\n", seconds(wall_start, prepare_start).c_str(),
                        seconds(prepare_start, read_start).c_str(), seconds(read_start, read_end).c_str(), seconds(read_end, copied).c_str(), seconds(wall_start, copied).c_str());
            std::printf("loading laps: the process to the container %s s (context, kernels' code), the container's file read and uploaded %s s, the scene's view and keys %s s, the acceleration structures %s s\n",
                        seconds(main_start, wall_start).c_str(), seconds(wall_start, container_loaded).c_str(), seconds(container_loaded, view_made).c_str(), seconds(view_made, structures_built).c_str());
            if (profile) {
                std::printf("preparation:");
                for (const auto& l : laps) {
                    std::printf(" %s %s s;", l.first.c_str(), bcu::Profile::fixed(l.second, 3).c_str());
                }
                std::printf("\n");
            }
        }
#ifdef BCU_WALK_COUNTERS
        pipeline.line_stats().report(stdout, line_launches_path);
        bcu::print_classify_counters(stdout);
        if (long_active) {
            long_record.finish(long_lines_prefix);
        }
        bcu::print_directional_counters(stdout);
#endif
        if (profile) {
            prof.print(stdout);
            std::printf("the most events one line went on past in a launch of the last lines: %lld\n", last_most_passed);
            std::printf("readings before the tail: %lld\n", pre_readings);
            std::printf("tail launches: %lld, %s ms, the longest thread of any of them %s ms\n", tail_launches_seen, bcu::Profile::fixed(tail_ms, 3).c_str(), bcu::Profile::fixed(tail_longest_ms, 3).c_str());
            std::printf("steps' time %s ms in %lld steps; steps under 1 k lines: %lld, %s ms\n", bcu::Profile::fixed(steps_ms, 1).c_str(), counted_steps, small_steps,
                        bcu::Profile::fixed(small_ms, 1).c_str());
            // The stacks: OptiX's pipeline (a thread's bytes, set from the programs' own sizes at trace depth 1) and the CUDA limits the kernels run under
            // (the frame of each kernel is in `tools/kernel_frames.py`).
            bcu::print_direct_frames(stdout);
            const auto stack = pipeline.stack_sizes();
            std::size_t cuda_stack = 0, cuda_heap = 0, cuda_printf = 0;
            cudaDeviceGetLimit(&cuda_stack, cudaLimitStackSize);
            cudaDeviceGetLimit(&cuda_heap, cudaLimitMallocHeapSize);
            cudaDeviceGetLimit(&cuda_printf, cudaLimitPrintfFifoSize);
            std::printf("stacks: the OptiX pipeline %u bytes a thread (direct stateless %u, stateful %u), CUDA's limit %zu bytes a thread, malloc heap %zu MB, printf fifo %zu MB\n",
                        stack.continuation + stack.direct_stateful + stack.direct_stateless, stack.direct_stateless, stack.direct_stateful, cuda_stack,
                        cuda_heap >> 20, cuda_printf >> 20);
            bcu::sample_device_use();  // (the peak is sampled at the allocations: what the driver took after the last one, the local memory of the launches, counts here)
            const bcu::DeviceMemory& m = bcu::device_memory();
            const auto mb = [](std::uint64_t bytes) { return bcu::Profile::fixed(static_cast<float>(bytes) / 1048576.0f, 1); };
            const std::uint64_t held = m.used_peak - used_start;
            const std::uint64_t named = container.bytes + structure_bytes + m.peak;
            std::printf("device memory, MB: container %s, acceleration structures %s, buffers of the frame (peak) %s (the picture %s of them);\n"
                        "  the device held at most %s above its start: CUDA's, OptiX's and the walk's own %s (the context before its start: %s)\n",
                        mb(container.bytes).c_str(), mb(structure_bytes).c_str(), mb(m.peak).c_str(),
                        mb(static_cast<std::uint64_t>(total) * 20).c_str(), mb(held).c_str(), mb(held > named ? held - named : 0).c_str(), mb(used_start).c_str());
        }
        bcu::free_container(&container);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "read_gpu: %s\n", ex.what());
        return 3;
    }
}
