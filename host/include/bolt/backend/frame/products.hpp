// The registry of the back end's named products (docs/implementation.md 6, the frame): one
// place where a stage puts what it made under a name and a later stage, or the read,
// looks it up. A product is a typed value: it is asked for by name and by type, and a
// name nobody made or a type that is not the one stored is refused by name.
#pragma once

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeindex>
#include <utility>
#include <vector>

namespace bolt {

    class Products {
    public:
        // Stores `value` under `name`, made by `maker` (a stage's name, for the
        // refusal); returns it. A name already made is refused
        // (std::invalid_argument naming both makers).
        template <class T> T& make(const std::string& name, T value, const std::string& maker = "") {
            const auto found = entries_.find(name);
            if (found != entries_.end()) {
                throw std::invalid_argument("product '" + name + "' is made by '" + maker +
                                            "' and was already made by '" + found->second.maker + "'");
            }
            auto stored = std::make_shared<T>(std::move(value));
            T& reference = *stored;
            entries_.emplace(name, Entry{stored, std::type_index(typeid(T)), maker});
            return reference;
        }

        // The product `name` as a T. Throws std::out_of_range ("product 'x' was not
        // made") or std::logic_error (the type stored is not T).
        template <class T> T& get(const std::string& name) {
            return *static_cast<T*>(find(name, std::type_index(typeid(T))));
        }
        template <class T> const T& get(const std::string& name) const {
            return *static_cast<const T*>(find(name, std::type_index(typeid(T))));
        }

        // Share a published product across registries without a deep copy.
        void share_from(const Products& source, const std::string& name) {
            if (!entries_.emplace(name, source.entries_.at(name)).second)
                throw std::invalid_argument("product already made: " + name);
        }
        // A weak binding key cannot keep a scene alive or mistake a later
        // object at a recycled address for the original product.
        std::weak_ptr<const void> identity(const std::string& name) const { return entries_.at(name).value; }

        bool has(const std::string& name) const { return entries_.count(name) != 0; }

        // The names made, in alphabetical order, and the stage that made each.
        std::vector<std::string> names() const {
            std::vector<std::string> out;
            for (const auto& entry : entries_) {
                out.push_back(entry.first);
            }
            return out;
        }
        const std::string& maker_of(const std::string& name) const { return entries_.at(name).maker; }

    private:
        struct Entry {
            std::shared_ptr<void> value;
            std::type_index type;
            std::string maker;
        };

        void* find(const std::string& name, std::type_index type) const {
            const auto found = entries_.find(name);
            if (found == entries_.end()) {
                throw std::out_of_range("product '" + name + "' was not made");
            }
            if (found->second.type != type) {
                throw std::logic_error("product '" + name + "' holds a " + found->second.type.name() + ", not a " +
                                       type.name());
            }
            return found->second.value.get();
        }

        std::map<std::string, Entry> entries_;
    };

}  // namespace bolt
