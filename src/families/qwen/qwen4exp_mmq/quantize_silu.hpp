#pragma once

#include "quantize.hpp"

void quantize_mmq_q8_1_silu_hip(
        const float * x, const float * x_up, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, hipStream_t stream);
