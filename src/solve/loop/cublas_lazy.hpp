// cuBLAS loaded when the solver first asks for it (or when a program's start-up thread preloads it), not by the dynamic loader before main: linking libcublas costs 74 ms
// of the process's start on one thread (its constructors and its libcublasLt), and the solver reaches it only at its set-up. The six entries the solver calls.
#pragma once
#include <dlfcn.h>

#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace lazy_blas {

    struct Api {
        decltype(&cublasCreate_v2) create = nullptr;
        decltype(&cublasDestroy_v2) destroy = nullptr;
        decltype(&cublasSetStream_v2) set_stream = nullptr;
        decltype(&cublasStrsv_v2) strsv = nullptr;
        decltype(&cublasStrsm_v2) strsm = nullptr;
        decltype(&cublasSgeam) sgeam = nullptr;
    };

    inline Api load() {
#ifdef CUBLAS_VER_MAJOR
        const std::string versioned = "libcublas.so." + std::to_string(CUBLAS_VER_MAJOR);
#else
        const std::string versioned = "libcublas.so";
#endif
        void* lib = dlopen(versioned.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr) {
            lib = dlopen("libcublas.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (lib == nullptr) {
            throw std::runtime_error(std::string("cuda solve: cuBLAS cannot be loaded: ") + dlerror());
        }
        Api api;
        const auto entry = [&](const char* name) {
            void* p = dlsym(lib, name);
            if (p == nullptr) {
                throw std::runtime_error(std::string("cuda solve: cuBLAS has no ") + name);
            }
            return p;
        };
        api.create = reinterpret_cast<decltype(api.create)>(entry("cublasCreate_v2"));
        api.destroy = reinterpret_cast<decltype(api.destroy)>(entry("cublasDestroy_v2"));
        api.set_stream = reinterpret_cast<decltype(api.set_stream)>(entry("cublasSetStream_v2"));
        api.strsv = reinterpret_cast<decltype(api.strsv)>(entry("cublasStrsv_v2"));
        api.strsm = reinterpret_cast<decltype(api.strsm)>(entry("cublasStrsm_v2"));
        api.sgeam = reinterpret_cast<decltype(api.sgeam)>(entry("cublasSgeam"));
        return api;
    }

    inline const Api& api() {
        static const Api loaded = load();
        return loaded;
    }

    // Called on a thread that has the time (the program's start-up thread); a failure is the solver's own to find when it asks.
    inline void preload() {
        try {
            (void)api();
        } catch (...) {
        }
    }

    template <class... A> cublasStatus_t create(A... a) { return api().create(a...); }
    template <class... A> cublasStatus_t destroy(A... a) { return api().destroy(a...); }
    template <class... A> cublasStatus_t set_stream(A... a) { return api().set_stream(a...); }
    template <class... A> cublasStatus_t strsv(A... a) { return api().strsv(a...); }
    template <class... A> cublasStatus_t strsm(A... a) { return api().strsm(a...); }
    template <class... A> cublasStatus_t sgeam(A... a) { return api().sgeam(a...); }

}  // namespace lazy_blas
