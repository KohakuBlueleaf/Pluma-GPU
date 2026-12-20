// The card's part of the hand-over post: the relation's landing as a product over the device arrays of G.
#pragma once

#include "bolt/backend/solve/device_relation.hpp"

namespace bolt::hand {

    // Rows [first, unknowns) of a by-target CSR of the relation (G, or its incident twin, held on the card by the
    // solver's kept stage) applied to x, a colour of three floats an unknown: x goes up once, the rows come down once.
    // The sum of a row is in the CSR's order with separately rounded multiplies and adds, as the host's
    // apply_relation_private. The rows below `first` of `rows_out` are not written. Returns false (nothing done) where
    // the CSR is not on the card.
    class DeviceGather {
    public:
        DeviceGather();
        ~DeviceGather();
        DeviceGather(const DeviceGather&) = delete;
        DeviceGather& operator=(const DeviceGather&) = delete;
        bool product(const DeviceRelation::Csr& csr, int device, int unknowns, int first, const float* x_host,
                     float* rows_out);
        // The rays' crossings of the relation: the sum over the sources g of the channel mean of (the sum of g's
        // crossing weights, a colour) times x_g, from the by-source CSR on the card (x up once, one value a block down,
        // the blocks added here in order). Returns false (nothing done) where the CSR is not on the card.
        bool crossings(const DeviceRelation::Csr& csr, int device, int unknowns, const float* x_host, float& total);
        // Seconds-free counters for the report: the bytes moved and the kernel's time (ms) of the last product.
        float kernel_ms = 0, bytes = 0;

    private:
        struct Impl;
        Impl* impl_;
    };

}  // namespace bolt::hand
