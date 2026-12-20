#include "bolt/unified/answer_batch.hpp"

#include <algorithm>

#include "bolt/unified/answer_kernel.hpp"

namespace bolt {

    namespace {

        template <class T> const T* data_of(const std::vector<T>& v) {
            return v.empty() ? nullptr : v.data();
        }

        answer_kernel::View view_of(const AnswerTables& t) {
            answer_kernel::View v;
            if (t.surface) {
                v.surface = t.surface->view();
            }
            v.covered = t.covered;
            v.formula = t.formula;
            v.deposit_hit = t.deposit_hit;
            v.K = t.K;
            v.product_field = t.product_field;
            v.product_slopes = t.product_slopes;
            v.order = t.order;
            v.entry_settle = t.entry_settle;
            v.faces = data_of(t.faces);
            v.face_count = static_cast<int>(t.faces.size());
            v.cell_first = data_of(t.cell_first);
            v.cell_pieces = data_of(t.cell_pieces);
            v.pieces = data_of(t.pieces);
            v.nodes = data_of(t.nodes);
            v.node_count = static_cast<int>(t.nodes.size());
            v.members = data_of(t.members);
            v.in_face_first = data_of(t.in_face_first);
            v.in_face = data_of(t.in_face);
            v.entry_poly_first = data_of(t.entry_poly_first);
            v.poly_vertex_first = data_of(t.poly_vertex_first);
            v.vertices = data_of(t.vertices);
            v.in_group_first = data_of(t.in_group_first);
            v.out_group_first = data_of(t.out_group_first);
            v.in_ref_piece = data_of(t.in_ref_piece);
            v.out_ref_piece = data_of(t.out_ref_piece);
            v.fragments = data_of(t.fragments);
            v.piece_fragments = data_of(t.piece_fragments);
            v.crossing = data_of(t.crossing);
            v.planes = data_of(t.planes);
            v.signs = data_of(t.signs);
            v.sign_entries = data_of(t.sign_entries);
            v.entry_lists = data_of(t.entry_lists);
            v.entry_fragments = data_of(t.entry_fragments);
            v.patches = data_of(t.patches);
            v.laws = t.laws.view();
            v.row_items = t.laws.row_items;
            return v;
        }

    }  // namespace

    void AnswerBatchIn::resize(int count) {
        count = count > 0 ? count : 0;
        n = count;
        const std::size_t c = static_cast<std::size_t>(count);
        for (auto* v : {&start, &carries, &collision, &beam}) {
            v->assign(c, 0);
        }
        face.assign(c, -1);
        line_key.assign(c, 0);
        for (auto* v :
             {&st_x, &st_y, &origin_x, &origin_y, &origin_z, &dir_x, &dir_y, &dir_z, &weight_x, &weight_y, &weight_z}) {
            v->assign(c, Real(0.0));
        }
        for (auto* v : {&word0, &word1, &word2, &word3}) {
            v->assign(c, 0);
        }
    }

    void AnswerBatchIn::set(int i, const Line& line) {
        const std::size_t k = static_cast<std::size_t>(i);
        start[k] = static_cast<std::uint8_t>(line.start);
        carries[k] = static_cast<std::uint8_t>(line.carries);
        face[k] = line.face;
        line_key[k] = line.key;
        st_x[k] = line.st.x;
        st_y[k] = line.st.y;
        origin_x[k] = line.origin.x;
        origin_y[k] = line.origin.y;
        origin_z[k] = line.origin.z;
        dir_x[k] = line.direction.x;
        dir_y[k] = line.direction.y;
        dir_z[k] = line.direction.z;
        weight_x[k] = line.weight.x;
        weight_y[k] = line.weight.y;
        weight_z[k] = line.weight.z;
        word0[k] = line.handle.word[0];
        word1[k] = line.handle.word[1];
        word2[k] = line.handle.word[2];
        word3[k] = line.handle.word[3];
        collision[k] = line.handle.collision ? 1 : 0;
        const auto zero = [](Vec3 v) { return v.x == 0.0 && v.y == 0.0 && v.z == 0.0; };
        beam[k] =
            zero(line.beam_u) && zero(line.beam_v) && zero(line.beam_growth_u) && zero(line.beam_growth_v) ? 0 : 1;
    }

    bool AnswerTables::has_surface_inputs() const {
        return surface && covered && formula &&
               std::any_of(patches.begin(), patches.end(), [](const Patch& p) { return !p.uniform && !p.box; });
    }

    void AnswerBatchOut::resize(int count) {
        surface.resize(0);
        count = count > 0 ? count : 0;
        n = count;
        const std::size_t c = static_cast<std::size_t>(count);
        flight.resize(c);
        status.assign(c, static_cast<std::uint8_t>(AnswerStatus::HOST));
        kind.assign(c, 0);
        narrow.assign(c, 0);
        lattice.assign(c, 0);
        shift_x.assign(c, 0);
        shift_y.assign(c, 0);
        items.assign(c, 0);
        for (auto* v : {&distance, &st_x, &st_y, &point_x, &point_y, &point_z, &dir_x, &dir_y, &dir_z, &weight_x,
                        &weight_y, &weight_z, &normal_x, &normal_y, &normal_z}) {
            v->assign(c, Real(0.0));
        }
        for (auto* v : {&face, &handle_lines, &lines, &side, &key}) {
            v->assign(c, 0);
        }
        for (auto* v : {&word0, &word1, &word2, &word3}) {
            v->assign(c, 0);
        }
        resize_rows(ANSWER_ITEMS);
    }

    void AnswerBatchOut::resize_rows(int width) {
        row_items = width;
        const std::size_t ci = static_cast<std::size_t>(n) * row_items;
        item_call.assign(ci, 0);
        item_set_kind.assign(ci, 0);
        item_set_index.assign(ci, 0);
        item_index.assign(ci, 0);
        for (auto* v : {&item_x, &item_y, &item_z}) {
            v->assign(ci, Real(0.0));
        }
    }

    Answer AnswerBatchOut::answer(int i, const Line& line, Receiver& row) const {
        const std::size_t k = static_cast<std::size_t>(i);
        Answer a;
        a.kind = static_cast<Answer::Kind>(kind[k]);
        a.distance = distance[k];
        if (a.kind == Answer::Kind::PASS) {
            a.face = face[k];
            a.st = {st_x[k], st_y[k]};
            a.point = {point_x[k], point_y[k], point_z[k]};
            a.direction = {dir_x[k], dir_y[k], dir_z[k]};
            a.weight = {weight_x[k], weight_y[k], weight_z[k]};
        } else if (a.kind == Answer::Kind::EVENT) {
            a.point = {point_x[k], point_y[k], point_z[k]};
            a.handle.word = {word0[k], word1[k], word2[k], word3[k]};
            a.handle.lines = handle_lines[k];
            a.handle.narrow = narrow[k];
            a.handle.shift = {shift_x[k], shift_y[k]};
            a.handle.lattice = lattice[k];
            a.lines = lines[k];
            a.flight_chart = flight[k].chart;
            a.flight_diffuse_row = flight[k].diffuse;
            a.flight_directional_row = flight[k].directional;
            a.repeatable_event = (a.flight_diffuse_row || a.flight_directional_row) && !a.lines && !a.handle.narrow;
            const Vec3 nrm{normal_x[k], normal_y[k], normal_z[k]};
            a.visibility = {a.point, nrm, nrm, side[k], static_cast<std::uint64_t>(key[k])};
        }
        (void)line;
        for (int j = 0; j < items[k]; ++j) {
            const std::size_t s = k * row_items + static_cast<std::size_t>(j);
            const Unknown u{{static_cast<SetKind>(item_set_kind[s]), item_set_index[s]}, item_index[s]};
            const Colour w{item_x[s], item_y[s], item_z[s]};
            if (static_cast<AnswerItem>(item_call[s]) == AnswerItem::ADD) {
                row.add(u, w);
            } else {
                row.add_incident(u, w);
            }
        }
        return a;
    }

    namespace answer_kernel {
        View host_view(const AnswerTables& tables) {
            return view_of(tables);
        }
        In in_of(const AnswerBatchIn& b) {
            return {b.start.data(),     b.carries.data(),  b.face.data(),     b.st_x.data(),     b.st_y.data(),
                    b.origin_x.data(),  b.origin_y.data(), b.origin_z.data(), b.dir_x.data(),    b.dir_y.data(),
                    b.dir_z.data(),     b.weight_x.data(), b.weight_y.data(), b.weight_z.data(), b.word0.data(),
                    b.collision.data(), b.beam.data(),     b.line_key.data()};
        }
        Out out_of(AnswerBatchOut& b) {
            return {b.surface.view(),
                    b.status.data(),
                    b.kind.data(),
                    b.distance.data(),
                    b.face.data(),
                    b.st_x.data(),
                    b.st_y.data(),
                    b.point_x.data(),
                    b.point_y.data(),
                    b.point_z.data(),
                    b.dir_x.data(),
                    b.dir_y.data(),
                    b.dir_z.data(),
                    b.weight_x.data(),
                    b.weight_y.data(),
                    b.weight_z.data(),
                    b.word0.data(),
                    b.word1.data(),
                    b.word2.data(),
                    b.word3.data(),
                    b.handle_lines.data(),
                    b.lines.data(),
                    b.normal_x.data(),
                    b.normal_y.data(),
                    b.normal_z.data(),
                    b.side.data(),
                    b.key.data(),
                    b.items.data(),
                    b.item_call.data(),
                    b.item_set_kind.data(),
                    b.item_set_index.data(),
                    b.item_index.data(),
                    b.item_x.data(),
                    b.item_y.data(),
                    b.item_z.data(),
                    b.narrow.data(),
                    b.shift_x.data(),
                    b.shift_y.data(),
                    b.lattice.data(),
                    b.row_items,
                    b.flight.data()};
        }
    }  // namespace answer_kernel

    void answer_batch_host(const AnswerTables& tables, const AnswerBatchIn& in, AnswerBatchOut* out) {
        out->resize(in.n);
        if (tables.has_surface_inputs()) {
            out->surface.resize(out->n);
        }
        const answer_kernel::View v = view_of(tables);
        if (v.row_items > ANSWER_ITEMS) {
            out->resize_rows(v.row_items);
        }
        const answer_kernel::In i_view = answer_kernel::in_of(in);
        const answer_kernel::Out o_view = answer_kernel::out_of(*out);
        for (int i = 0; i < in.n; ++i) {
            answer_kernel::answer_one(v, i_view, o_view, i);
        }
    }

#ifndef BOLT_CUDA_ANSWER
    struct DeviceAnswerTables {};
    std::shared_ptr<DeviceAnswerTables> answer_tables_upload(const AnswerTables&, std::string* error) {
        if (error != nullptr) {
            *error = "the build has no device answers (BOLT_WITH_CUDA_ANSWER off)";
        }
        return nullptr;
    }
    bool answer_batch_device(const DeviceAnswerTables&, const AnswerBatchIn&, AnswerBatchOut*, std::string* error) {
        if (error != nullptr) {
            *error = "the build has no device answers (BOLT_WITH_CUDA_ANSWER off)";
        }
        return false;
    }
    bool answer_device_built() {
        return false;
    }
#endif

}  // namespace bolt
