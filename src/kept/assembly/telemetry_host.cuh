// Included inside assembly2 after Device buffers.
struct Meter {
    using Span = telemetry::Span;
    using Tick = telemetry::Tick;
    using Counters = telemetry::Counters;
    Buffer<Span> records[3];
    int first, last;
    Meter(int begin, int end, size_t slots) : first(begin), last(end) {
        for (int i = first; i < last; ++i) {
            Counters init{records[i].reserve(slots), unsigned(slots), 0, 0, 0};
            require(cudaMemcpyToSymbol(telemetry::counters, &init, sizeof init, i * sizeof init));
        }
    }
    void report() {
        int sm, threads, gpu;
        require(cudaGetDevice(&gpu));
        require(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, gpu));
        require(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, gpu));
        std::vector<std::pair<Tick, Tick>> windows;
        for (int i = first; i < last; ++i) {
            Counters c{};
            require(cudaMemcpyFromSymbol(&c, telemetry::counters, sizeof c, i * sizeof c));
            if (!c.used) continue;
            if (c.used > c.capacity) throw std::runtime_error("telemetry capacity exceeded");
            std::vector<Span> spans(c.used);
            require(cudaMemcpy(spans.data(), c.spans, spans.size() * sizeof(Span), cudaMemcpyDeviceToHost));
            struct Grid {
                Tick start = ~Tick(0), stop = 0;
                std::map<int, Tick> last;
            };
            std::map<int, Grid> grids;
            double live = 0, elapsed = 0, tail = 0;
            for (auto& s : spans) {
                auto& g = grids[s.launch];
                g.start = std::min(g.start, s.start);
                g.stop = std::max(g.stop, s.stop);
                live += double(s.stop - s.start);
                auto& t = g.last[s.sm];
                t = std::max(t, s.stop);
            }
            for (auto& kv : grids) {
                auto& g = kv.second;
                windows.emplace_back(g.start, g.stop);
                elapsed += double(g.stop - g.start);
                std::vector<Tick> stops;
                for (auto& a : g.last) stops.push_back(a.second);
                std::sort(stops.begin(), stops.end());
                // Time after half the device has retired its final warp.
                tail += double(g.stop - (2 * int(stops.size()) <= sm ? g.start : stops[stops.size() - (sm + 1) / 2]));
            }
            auto name = i == 0 ? "probe" : i == 1 ? "land" : "finish";
            std::fprintf(stderr, "ASSEMBLY_HW name=%s sm=%d grids=%zu warps=%u ms=%.3f avg_warps_sm=%.2f "
                         "resident_pct=%.2f half_idle_tail_pct=%.2f lane_pct=%.2f samples=%llu\n",
                         name, sm, grids.size(), c.used, elapsed / 1e6, live / elapsed / sm,
                         live / elapsed / sm * 3200 / threads, tail * 100 / elapsed,
                         c.samples ? c.lanes * 100. / c.samples / 32 : 0., c.samples);
        }
        std::sort(windows.begin(), windows.end());
        Tick stop = 0, busy = 0;
        for (auto w : windows) {
            if (w.second > stop)
                busy += w.second - std::max(w.first, stop);
            stop = std::max(stop, w.second);
        }
        std::fprintf(stderr, "ASSEMBLY_HW phase=%s kernel_union_ms=%.3f\n", first ? "rows" : "waves", busy / 1e6);
    }
};
