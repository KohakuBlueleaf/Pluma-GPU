// Included in namespace bolt with the resident scene producer.
static resident::LoopLayout make_loop_layout(const AssembledScene& scene) {
    const auto& num = scene.numbering;
    resident::LoopLayout layout;
    layout.f_first = num.unknown_count - num.entry_count;
    layout.f_logical.resize(num.unknown_count);
    for (int i = 0; i < num.unknown_count; ++i) {
        const int row = i < num.entry_count ? i + layout.f_first : i - num.entry_count;
        layout.f_logical[row] = i;
    }
    return layout;
}

// X is (I + H)u. Each half needs the inputs of its local B blocks and
// all possible G columns, including private origins shared by both halves.
static std::vector<int> loop_x_rows(const AssembledScene& scene, const Operators& ops,
                                    const std::vector<char>& selected, const KeptSurvey& survey,
                                    resident::LoopLayout& layout) {
    const auto& num = scene.numbering;
    std::vector<unsigned char> needed(num.unknown_count);
    for (const auto& origin : survey.origins) {
        needed[origin.global] = 3;
    }
    for (std::size_t c = 0; c < ops.parts.size(); ++c) {
        const auto& part = ops.parts[c];
        if (!part) {
            continue;
        }
        unsigned char in = 0;
        std::vector<unsigned char> private_sets(part->sets.size());
        for (const auto& block : part->blocks) {
            const auto from = block.from.kind, to = block.to.kind;
            if (from == SetKind::PRODUCT || to == SetKind::PRODUCT ||
                (selected[c] && block.arrival == Arrival::KEPT && from == SetKind::IN && to == SetKind::OUT)) {
                continue;
            }
            if (const auto* sparse = std::get_if<SparseBlock>(&block.payload); sparse && sparse->cols.empty()) {
                continue;
            }
            const unsigned char side = to == SetKind::PRIVATE ? 1 : 2;
            if (from == SetKind::IN) {
                in |= side;
            } else {
                private_sets[block.from.index] |= side;
            }
        }
        for (int i : num.in_global[c]) {
            needed[i] |= in;
        }
        for (std::size_t k = 0; k < private_sets.size(); ++k) {
            const int first = num.private_first[c][k];
            for (int i = first; i < first + part->sets[k].count; ++i) {
                needed[i] |= private_sets[k];
            }
        }
    }
    std::vector<int> length(num.unknown_count);
    for (const auto* t : {&scene.handover, &scene.table.G}) {
        for (int i : t->rows) {
            ++length[i];
        }
    }
    std::vector<int> rows;
    for (int side = 0; side < 2; ++side) {
        std::vector<int> bins[4];
        for (int i = 0; i < num.unknown_count; ++i) {
            if (!(needed[i] & (1 << side))) {
                continue;
            }
            const int n = length[i];
            bins[n > 32 ? 0 : n > 4 ? 1 : n ? 2 : 3].push_back(i);
            layout.h_terms[side] += n;
        }
        for (int b = 0; b < 4; ++b) {
            rows.insert(rows.end(), bins[b].begin(), bins[b].end());
            layout.x_end[side][b] = int(rows.size());
        }
    }
    return rows;
}
