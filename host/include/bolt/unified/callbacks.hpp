// The callbacks of a unified cell (docs/implementation.md 5.1): its private items, by
// name. Each declares when it runs, what it takes and which named products it makes;
// the back end calls by the declaration and knows no content.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/unified/entries.hpp"
#include "bolt/unified/field_part.hpp"
#include "bolt/unified/source.hpp"

namespace bolt {
    namespace detail {
        class Correction;
    }

    // The callback phases are before and after the solve (see Callback::independent). What a cell does
    // inside the solve's loop is a block of its field part in the APPLY format (a split
    // of its operator), never a callback.
    enum class CallbackWhen { BEFORE_SOLVE, AFTER_SOLVE };

    // What a callback takes of the cell's vectors.
    enum class CallbackTakes {
        OUT_FIELD,
        IN_FIELD,
        PRIVATE_SOLUTIONS,
        RIGHT_HAND_SIDES,
        // After the solve: by private set, the flux the entry relation landed on each of its
        // unknowns from the solved in-field (G applied to it): light a line wrote there that
        // is in the solution `z` and in no right-hand side.
        RELATION_LANDED,
        // After the solve: by private set, the INCIDENT light of the rows the lamp's lines wrote on
        // each unknown (Receiver::add_incident: the light that arrived there before the response,
        // beside the right-hand side, which holds the weight after it). It holds no correction.
        INCIDENT,
        // After the solve: by private set, the incident twin of what the entry relation landed on
        // each unknown (beside RELATION_LANDED, applied with the same solution); no correction.
        RELATION_INCIDENT,
        // Before and after the solve: which of the cell's in-entries and private unknowns are
        // STRUCTURALLY DARK (nothing can ever put light on them: backend/solve/dark.hpp).
        DARK
    };

    // A view of the cell's vectors for one callback: what it declared it takes is
    // filled, the rest is empty; its products are written to `products` under its
    // declared names.
    struct CellVectors {
        // The cell's out-field and in-field, by entry.
        std::span<const Colour> out_field, in_field;
        // By private set: its solution and its right-hand side, and (RELATION_LANDED) the flux
        // the relation landed on it.
        std::vector<std::span<const Colour>> private_solutions, right_hand_sides;
        // By private set: the flux the entry relation landed on each unknown (RELATION_LANDED).
        std::vector<std::span<const Colour>> relation_landed;
        // By private set: the incident light of the lamp's rows (INCIDENT), and the incident twin of
        // the relation's landing (RELATION_INCIDENT).
        std::vector<std::span<const Colour>> incident, relation_incident, after_first, first_z, first_rel;
        std::vector<Colour> first_in;
        // (DARK) By in-entry (the cell's own numbering) and by private set: 1 where the unknown is
        // structurally dark.
        std::span<const char> dark_in;
        std::vector<std::span<const char>> dark_private;
        // The named products of the cell: a vector of colours a name.
        std::map<std::string, std::vector<Colour>>* products = nullptr;
    };

    struct Callback {
        // When it runs.
        CallbackWhen when = CallbackWhen::AFTER_SOLVE;
        // What it takes.
        std::vector<CallbackTakes> takes;
        // The names of the products it makes (the read looks them up by name).
        std::vector<std::string> products;
        // The item itself.
        std::function<void(CellVectors&)> run;
        // Independent items may run on a worker. AFTER_SOLVE can run alongside other cells'
        // items. BEFORE_SOLVE can overlap the loop, which must not depend on its side effects.
        // Leave false for callbacks that require cell order or share unsynchronised state.
        bool independent = false;
        // For measuring the solve again. If this item caches results, start with its
        // state at binding and restore the original state when the returned guard dies.
        std::function<std::shared_ptr<void>()> isolate_solve_cache;
        // Optional view of bound formula moments for the resident correction.
        std::function<const detail::Correction*()> moments;
    };

    struct Callbacks {
        // The reserved names of the two callables that bind a cell to its entries: the
        // one that expresses the field part on them, the one that expresses the
        // source's field form on them.
        static constexpr const char* EXPRESS_NAME = "express";
        static constexpr const char* EXPRESS_SOURCE_NAME = "express_source";

        // The private items by name (never a reserved name).
        std::map<std::string, Callback> items;
        // `express`: the field part on the entries the assembly gave (empty: the
        // framework's builder, or the cell is only a table).
        std::function<FieldPart(const CellEntries&)> express;
        // `express_source`: the source's FIELD FORM on the entries the assembly gave
        // (the right-hand-side vectors of Source::field, on the cell's OUT-entries or
        // private unknowns, by arrival class): `source.field` is data on a set of the
        // cell's own entries, which do not exist before the assembly, so a cell with a
        // source field form gives it here, called with the same entries and in the same
        // step as `express` (once a cell, after it); empty: the cell has no field form
        // of its source, its light is its lines (`source.emit`).
        std::function<std::vector<SourceVector>(const CellEntries&)> express_source;

        // The names of all products of the items, in the order of the item names and of
        // each item's own list (the index of a PRODUCT set).
        std::vector<std::string> product_names() const {
            std::vector<std::string> names;
            for (const auto& [name, item] : items) {
                names.insert(names.end(), item.products.begin(), item.products.end());
            }
            return names;
        }

        // Adds an item; throws std::invalid_argument for the reserved name or a name
        // taken.
        void add(const std::string& name, Callback callback) {
            if (name == EXPRESS_NAME || name == EXPRESS_SOURCE_NAME) {
                throw std::invalid_argument("callback name '" + name + "' is reserved");
            }
            if (!items.emplace(name, std::move(callback)).second) {
                throw std::invalid_argument("callback '" + name + "' is already there");
            }
        }
    };

}  // namespace bolt
