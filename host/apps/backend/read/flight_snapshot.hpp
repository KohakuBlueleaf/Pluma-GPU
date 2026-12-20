// Included inside stage_replay's anonymous namespace after Input.
template <class S, class G, class F> void flight_fields(S& s, G& g, F record) {
    record("flight_local", s.flight_local);
    record("first_in", s.first_in);
    record("first_z", s.first_z);
    record("first_rel", s.first_rel);
    record("first_relation_input", s.first_relation_input);
    record("after_first", s.after_first);
    record("relation_landed", s.relation_landed);
    record("col_start", g.col_start);
    record("col_in", g.col_in);
    record("col_weight", g.col_weight);
    record("inc_start", g.inc_start);
    record("inc_in", g.inc_in);
    record("inc_weight", g.inc_weight);
}

void save_flight(dump::Writer& out, const FrameResult& frame) {
    const auto& g = frame.products.get<EntryRelation>(product::KEPT_RELATION);
    require(g.tagged, "flight replay requires a tagged relation");
    flight_fields(frame.solution(), g, [&](const char* key, const auto& values) { out.put(key, values); });
}

void load_flight(Input& in, FrameResult& frame, FieldSolution& s) {
    auto& g = frame.products.make(product::KEPT_RELATION, EntryRelation{}, "flight replay");
    g.tagged = true;
    g.entries = frame.scene().numbering.entry_count;
    g.unknowns = frame.scene().numbering.unknown_count;
    flight_fields(s, g,
                  [&](const char* key, auto& v) { v = in.get<typename std::decay_t<decltype(v)>::value_type>(key); });
    const auto valid = [&](const auto& offsets, const auto& indices, const auto& weights) {
        return offsets.size() == size_t(g.unknowns) + 1 && offsets.front() == 0 &&
               std::is_sorted(offsets.begin(), offsets.end()) && size_t(offsets.back()) == indices.size() &&
               weights.size() == indices.size() &&
               std::all_of(indices.begin(), indices.end(), [&](int i) { return i >= 0 && i < g.unknowns; });
    };
    require(valid(g.col_start, g.col_in, g.col_weight) &&
                (g.inc_start.empty() || valid(g.inc_start, g.inc_in, g.inc_weight)),
            "invalid flight columns");
}
