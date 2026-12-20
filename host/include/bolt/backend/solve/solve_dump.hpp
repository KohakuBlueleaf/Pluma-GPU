// A snapshot of the GPU solve's inputs (cuda_solver.hpp's host structures) in a file of named
// arrays, so that the GPU loop can be replayed and timed without building the frame
// (BOLT_GPU_DUMP=DIR in gpu_bridge.cpp; the program solve_replay reads it). Not part of the method.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/solve/cuda_solver.hpp"

namespace bolt::dump {

    // A file of records: name length, name, element size, count, bytes.
    class Writer {
    public:
        explicit Writer(const std::string& path) : f_(std::fopen(path.c_str(), "wb")) {
            if (!f_)
                throw std::runtime_error("solve dump: cannot write " + path);
        }
        ~Writer() {
            if (f_)
                std::fclose(f_);
        }
        template <class T> void put(const std::string& name, const std::vector<T>& v) {
            raw(name, v.data(), sizeof(T), v.size());
        }
        // A view of already packed data (e.g. the kept stage's RGB values).
        template <class T> void put(const std::string& name, const T* data, std::size_t count) {
            raw(name, data, sizeof(T), count);
        }
        void close() {
            if (!f_)
                return;
            const bool failed = std::ferror(f_);
            const int status = std::fclose(f_);
            f_ = nullptr;
            if (failed || status != 0)
                throw std::runtime_error("solve dump: write failed");
        }
        void scalar(const std::string& name, double x) { raw(name, &x, sizeof(double), 1); }
        void csr(const std::string& name, const cuda::HostCsr& m) {
            scalar(name + ".rows", m.rows);
            put(name + ".start", m.start);
            put(name + ".cols", m.cols);
            put(name + ".vals", m.vals);
        }
        // Same records as HostCsr, directly from the borrowed RGB arrays. A missing G
        // has no row starts, exactly as in a default-constructed HostCsr.
        void csr(const std::string& name, const cuda::RelationView& m) {
            const std::size_t count = m.start.empty() ? 0 : static_cast<std::size_t>(m.start.back());
            scalar(name + ".rows", m.rows);
            put(name + ".start", m.start);
            raw(name + ".cols", m.cols, sizeof(int), count);
            raw(name + ".vals", m.vals, sizeof(float), 3 * count);
        }

    private:
        void raw(const std::string& name, const void* p, std::size_t size, std::size_t count) {
            const std::uint32_t len = static_cast<std::uint32_t>(name.size());
            const std::uint32_t sz = static_cast<std::uint32_t>(size);
            const std::uint64_t n = count;
            std::fwrite(&len, 4, 1, f_);
            std::fwrite(name.data(), 1, len, f_);
            std::fwrite(&sz, 4, 1, f_);
            std::fwrite(&n, 8, 1, f_);
            if (count)
                std::fwrite(p, size, count, f_);
        }
        std::FILE* f_;
    };

    class Reader {
    public:
        explicit Reader(const std::string& path) {
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f)
                throw std::runtime_error("solve dump: cannot read " + path);
            std::uint32_t len = 0;
            while (std::fread(&len, 4, 1, f) == 1) {
                std::string name(len, '\0');
                std::uint32_t sz = 0;
                std::uint64_t n = 0;
                if (std::fread(name.data(), 1, len, f) != len || std::fread(&sz, 4, 1, f) != 1 ||
                    std::fread(&n, 8, 1, f) != 1) {
                    break;
                }
                std::vector<char> bytes(static_cast<std::size_t>(sz) * n);
                if (n && std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size())
                    break;
                data_[name] = std::move(bytes);
            }
            std::fclose(f);
        }
        bool has(const std::string& name) const { return data_.count(name) != 0; }
        template <class T> std::vector<T> get(const std::string& name) const {
            auto it = data_.find(name);
            if (it == data_.end())
                throw std::runtime_error("solve dump: no " + name);
            std::vector<T> v(it->second.size() / sizeof(T));
            if (!v.empty())
                std::memcpy(v.data(), it->second.data(), it->second.size());
            return v;
        }
        double scalar(const std::string& name) const { return get<double>(name).at(0); }
        cuda::HostCsr csr(const std::string& name) const {
            cuda::HostCsr m;
            m.rows = static_cast<int>(scalar(name + ".rows"));
            m.start = get<std::int64_t>(name + ".start");
            m.cols = get<int>(name + ".cols");
            m.vals = get<float>(name + ".vals");
            return m;
        }

    private:
        std::map<std::string, std::vector<char>> data_;
    };

}  // namespace bolt::dump
