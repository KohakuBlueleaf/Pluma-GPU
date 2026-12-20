// The scene's triangles packed and sent to the device once (device_triangles.hpp).
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "../device_memory.hpp"
#include "../empty/table_arrays.hpp"
#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "kept_pieces.hpp"

namespace bolt {

    namespace {

        using device_walk::check;
        using device_walk::V3;

        using device_own::TriangleMarks;

        // Triangles one thread packs at a time: few enough that the first are on their way early.
        constexpr std::size_t RUN = std::size_t(1) << 14;

        // The places a run may be packed in: a few, taken again and again, so that little memory is touched for the
        // first time.
        int places() {
            return omp_get_max_threads() + 8;
        }

        // pack(r, place, first, last) for every run of `count` triangles by the threads here, and send(r, place,
        // first, last) for each in its turn, by one thread that packs while the next is not ready. A run's place is
        // another's once it is sent.
        template <class Pack, class Send> void pack_and_send(std::size_t count, const Pack& pack, const Send& send) {
            const std::size_t run_count = (count + RUN - 1) / RUN, room = static_cast<std::size_t>(places());
            std::atomic<std::size_t> next{0}, sent{0};
            std::vector<std::atomic<bool>> ready(run_count);
#pragma omp parallel if (run_count > 1)
            {
                const auto pack_run = [&](std::size_t r) {
                    pack(r, r % room, r * RUN, std::min(count, (r + 1) * RUN));
                    ready[r].store(true, std::memory_order_release);
                };
                if (omp_get_thread_num() == 0) {
                    for (std::size_t r = 0; r < run_count; ++r) {
                        while (!ready[r].load(std::memory_order_acquire)) {
                            // Only a run whose place is free: this thread is the one that frees them.
                            std::size_t mine = next.load();
                            if (mine < run_count && mine < r + room && next.compare_exchange_strong(mine, mine + 1)) {
                                pack_run(mine);
                            } else {
                                std::this_thread::yield();
                            }
                        }
                        send(r, r % room, r * RUN, std::min(count, (r + 1) * RUN));
                        sent.store(r + 1, std::memory_order_release);
                    }
                } else {
                    for (std::size_t r = next.fetch_add(1); r < run_count; r = next.fetch_add(1)) {
                        while (r >= sent.load(std::memory_order_acquire) + room) {
                            std::this_thread::yield();
                        }
                        pack_run(r);
                    }
                }
            }
        }

        // Copies to the device on a stream of its own, from ordinary memory, which the driver has read when copy()
        // returns; wait() tells the first that failed. The users read what is sent on other streams, after it.
        class Sending {
        public:
            void copy(void* to, const void* from, std::size_t bytes) {
                const cudaError_t sent = cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream_.stream);
                status_ = status_ == cudaSuccess ? sent : status_;
            }
            void wait(const char* what) const {
                check(status_, what);
                check(cudaStreamSynchronize(stream_.stream), what);
            }

        private:
            device_walk::Stream stream_;
            cudaError_t status_ = cudaSuccess;
        };

        // The triangles' corners and sides packed and sent up; returns their largest |coordinate|.
        Real send_corners(const std::vector<Triangle>& from, char* corners, char* two_sided) {
            const std::size_t count = from.size();
            const std::size_t room = static_cast<std::size_t>(places()) * RUN;
            device_walk::HostBlock corner_room, side_room;
            corner_room.allocate(3 * room * sizeof(V3));
            side_room.allocate(room * sizeof(int));
            V3* const corner_at = reinterpret_cast<V3*>(corner_room.data);
            int* const side_at = reinterpret_cast<int*>(side_room.data);
            std::vector<Real> sizes((count + RUN - 1) / RUN, Real(0));
            Sending sending;
            pack_and_send(
                count,
                [&](std::size_t r, std::size_t place, std::size_t first, std::size_t last) {
                    V3* const corner_to = corner_at + 3 * place * RUN;
                    int* const side_to = side_at + place * RUN;
                    Real size = 0.0f;
                    for (std::size_t i = first; i < last; ++i) {
                        const Triangle& t = from[i];
                        for (std::size_t k = 0; k < 3; ++k) {
                            const Vec3 p = t.p[k];
                            corner_to[3 * (i - first) + k] = {p.x, p.y, p.z};
                            size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                        }
                        side_to[i - first] = t.two_sided ? 1 : 0;
                    }
                    sizes[r] = size;
                },
                [&](std::size_t, std::size_t place, std::size_t first, std::size_t last) {
                    const std::size_t n = last - first;
                    sending.copy(corners + 3 * first * sizeof(V3), corner_at + 3 * place * RUN, 3 * n * sizeof(V3));
                    sending.copy(two_sided + first * sizeof(int), side_at + place * RUN, n * sizeof(int));
                });
            sending.wait("the triangles up");
            return sizes.empty() ? Real(0) : *std::max_element(sizes.begin(), sizes.end());
        }

        // The triangles' marks made and sent up.
        void send_marks(const Scene& scene, device_own::SceneMarks& marks) {
            const std::size_t count = scene.triangles.size();
            device_walk::HostBlock room;
            room.allocate(static_cast<std::size_t>(places()) * RUN * sizeof(TriangleMarks));
            TriangleMarks* const at = reinterpret_cast<TriangleMarks*>(room.data);
            // By run, the triangles whose Parent is read; one more than the largest mesh's number.
            struct Found {
                std::vector<int> parents;
                int meshes = 0;
            };
            std::vector<Found> found((count + RUN - 1) / RUN);
            marks.parents.reserve(count);
            Sending sending;
            pack_and_send(
                count,
                [&](std::size_t r, std::size_t place, std::size_t first, std::size_t last) {
                    found[r].meshes = marks.mark(scene, first, last, at + place * RUN, found[r].parents);
                },
                [&](std::size_t r, std::size_t place, std::size_t first, std::size_t last) {
                    TriangleMarks* const these = at + place * RUN;
                    // The Parents numbered after those of the runs before.
                    const int before = static_cast<int>(marks.parents.size());
                    for (std::size_t i = 0; before > 0 && !found[r].parents.empty() && i < last - first; ++i) {
                        these[i].parent += these[i].parent >= 0 ? before : 0;
                    }
                    marks.parents.insert(marks.parents.end(), found[r].parents.begin(), found[r].parents.end());
                    marks.meshes = std::max(marks.meshes, found[r].meshes);
                    sending.copy(marks.room() + first, these, (last - first) * sizeof(TriangleMarks));
                });
            sending.wait("the triangles' marks up");
        }

    }  // namespace

    struct DeviceTriangles::Held {
        std::mutex guard;
        const Scene* scene = nullptr;
        device_walk::DeviceBlock corners, two_sided, planes;
        int plane_count = -1;
        std::shared_ptr<device_own::SceneMarks> marks;
        std::shared_future<void> marking;  // fills `marks`; waited for before them
        View view{};
    };

    DeviceTriangles::DeviceTriangles() : held_(std::make_unique<Held>()) {
    }
    DeviceTriangles::~DeviceTriangles() = default;

    DeviceTriangles::View DeviceTriangles::of(const Scene& scene) {
        const std::lock_guard<std::mutex> lock(held_->guard);
        if (held_->scene) {
            if (held_->scene != &scene) {
                throw std::logic_error("DeviceTriangles: one object holds one scene's triangles");
            }
            return held_->view;
        }
        const std::size_t count = scene.triangles.size();
        held_->corners.allocate(3 * count * sizeof(V3));
        held_->two_sided.allocate(count * sizeof(int));
        const Real size = send_corners(scene.triangles, held_->corners.data, held_->two_sided.data);
        // The steps that read the corners go on meanwhile.
        held_->marking = std::async(std::launch::async, [held = held_.get(), &scene]() {
            held->marks = std::make_shared<device_own::SceneMarks>(scene);
            send_marks(scene, *held->marks);
        });
        held_->view = {held_->corners.data, held_->two_sided.data, static_cast<int>(count), size};
        held_->scene = &scene;
        return held_->view;
    }

    void* DeviceTriangles::plane_room() {
        held_->planes.allocate(static_cast<std::size_t>(held_->view.count) * sizeof(int));
        return held_->planes.data;
    }
    void DeviceTriangles::planes_made(int planes) {
        held_->plane_count = planes;
    }
    const void* DeviceTriangles::planes() const {
        return held_->plane_count < 0 ? nullptr : held_->planes.data;
    }
    int DeviceTriangles::plane_count() const {
        return held_->plane_count;
    }
    std::shared_ptr<device_own::SceneMarks> DeviceTriangles::marks() const {
        held_->marking.get();
        return held_->marks;
    }
    std::shared_ptr<const device_own::SceneMarks> DeviceTriangles::take_marks() {
        held_->marking.get();
        return std::exchange(held_->marks, nullptr);
    }

}  // namespace bolt
