#pragma once

#include <cstdio>

// The read's picture split into phases by exclusive wall time a thread (BOLT_READ_PHASES=1, or BOLT_GPU_READ=1):
// a diagnostic only; off, every scope is a test of one flag and the picture is unchanged.
namespace bolt::read_phases {

    enum Phase {
        CAMERA_MAP = 0,  // the camera's pencil map (make_map)
        MEETING,         // the first meeting of each lattice line (meeting_of)
        RECORD,          // lookup_render's own work around the samples (moments, tallies)
        WALK,            // Reader::run outside every phase below (stack, packets, empty-space hits)
        ANSWER,          // the cell's answer to a line (UnifiedCell::rays.answer: an outgoing or entering dispatch)
        LOOKUP,          // the row of an event read against the solution (Reader::read_row)
        GATHER,          // Reader::gather and Reader::gather_at_nodes, outside their own lights and connections
        DIRECT,          // the light maps' direct term (LightMaps::direct), outside its bins
        BIN,             // a bin's visibility (LightMaps::bin_transmittance)
        CONNECT,         // a connection to a source (Connector::connection, discrete_slots, segment_transmittance)
        COUNT
    };

    // Whether the split is measured (read once from the environment).
    bool enabled();

    // Enter `phase` on this thread: the time so far goes to the phase in hand; leave() returns to it.
    void enter(Phase phase);
    void leave();

    class Scope {
    public:
        explicit Scope(Phase phase) : on_(enabled()) {
            if (on_) {
                enter(phase);
            }
        }
        ~Scope() {
            if (on_) {
                leave();
            }
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        bool on_;
    };

    // Start a picture: clear the sums of every thread.
    void reset();
    // Print the line READ_PHASES (seconds summed over the threads and the share of each phase, entries of each).
    void print(std::FILE* out, double wall_seconds);

}  // namespace bolt::read_phases
