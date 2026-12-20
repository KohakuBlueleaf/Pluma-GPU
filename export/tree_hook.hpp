// The exporter's entrance in a program of a CPU-program tree that solves on the device (the solve's scope_replay): called once the
// frame is solved and the reader built, it writes the frame's container. Compiled into that program by make_export.sh (BOLT_EXPORT_BCU).
#pragma once
#include <map>
#include <string>

#include "apps/common/read_frame.hpp"

namespace exporter {

    // Called before the Reader is made: where the lamp end kept the read's light maps on the card alone (BOLT_LAMP_DEVICE_HOST_MAPS=0) the host's hits are empty, and the Reader's
    // edge fields (made in its constructor) read them: they are brought down from the card here (the cells' records, the bulk, stay there and are handed over by the walk).
    void prepare_maps_from_tree(const bolt::setup::ReadFrame& rf);

    // Called as soon as the Reader has been made and before its `build_gather`: starts what does not wait for the gather (the views, the Field reader, the walks of the sections that
    // do not read it) beside it. Does nothing where the environment names no container; `export_from_tree` does it itself if this was not called.
    void begin_from_tree(const std::string& scene, const bolt::setup::ReadFrame& rf, const std::map<std::string, std::string>& given,
                         const bolt::ReadInputs& inputs, const bolt::ReadOptions& options, bolt::Reader& reader);

    // Writes the container named by the environment (BOLT_EXPORT_BCU; BOLT_EXPORT_NUMERICS: the numerics file kept in it) and prints
    // the steps' times (EXPORT_MS). Returns false where the environment names no container (the program goes on as it was).
    // `given`: the keys as the program made its ReadKeys from.
    bool export_from_tree(const std::string& scene, const bolt::setup::ReadFrame& rf, const std::map<std::string, std::string>& given,
                          const bolt::ReadInputs& inputs, const bolt::ReadOptions& options, bolt::Reader& reader);

}  // namespace exporter
