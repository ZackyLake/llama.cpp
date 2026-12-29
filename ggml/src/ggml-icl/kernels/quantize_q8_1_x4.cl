#ifndef GGML_ICL_QUANTIZE_Q8_1_X4_CL
#define GGML_ICL_QUANTIZE_Q8_1_X4_CL

#include "opencl_common.cl"

static inline char8 subgroup_quantize_q8_1_x4(float8 values, __private float * scale, __private int * sum) {
    const float4 absmax = fmax(fabs(values.lo), fabs(values.hi));
    float amax = fmax(fmax(absmax.x, absmax.y), fmax(absmax.z, absmax.w));
    amax = fmax(amax, sub_group_shuffle_xor(amax, 1u));
    amax = fmax(amax, sub_group_shuffle_xor(amax, 2u));

    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f/d : 0.0f;
    const int8 quantized = convert_int8(round(values * id));

    const int4 partial = quantized.lo + quantized.hi;
    int total = partial.x + partial.y + partial.z + partial.w;
    total += sub_group_shuffle_xor(total, 1u);
    total += sub_group_shuffle_xor(total, 2u);
    *scale = d;
    *sum = total;
    return convert_char8(quantized);
}

static inline char16 subgroup_quantize_q8_1_x8(float16 values, const uint sibling_mask, __private float * scale, __private int * sum) {
    const float8 absmax = fmax(fabs(values.lo), fabs(values.hi));
    const float4 absmax2 = fmax(absmax.lo, absmax.hi);
    float amax = fmax(fmax(absmax2.x, absmax2.y), fmax(absmax2.z, absmax2.w));
    amax = fmax(amax, sub_group_shuffle_xor(amax, sibling_mask));

    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f/d : 0.0f;
    const int16 quantized = convert_int16(round(values * id));

    const int8 partial = quantized.lo + quantized.hi;
    const int4 partial2 = partial.lo + partial.hi;
    int total = partial2.x + partial2.y + partial2.z + partial2.w;
    total += sub_group_shuffle_xor(total, sibling_mask);
    *scale = d;
    *sum = total;
    return convert_char16(quantized);
}

#ifndef NO_EXPORT
#include "types.cl"

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void quantize_q8_1_x4(const __global FP_TYPE(INPUT_TYPE) * input, __global block_q8_1_x4_packed128 * output,
                              ulong4 layout, uint ne1, uint ne2) {
    const size_t block = get_group_id(0);
    const size_t row = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    const __global FP_TYPE(INPUT_TYPE) * src = input + layout.x +
            (row % ne1)*layout.y + (row / ne1 % ne2)*layout.z + (row / ne1 / ne2)*layout.w + block*(QUANT_K_Q8_1_X4);
    __global block_q8_1_x4_packed128 * dst = output + row*get_num_groups(0) + block;

    const float8 values = convert_float8(load_fpv8(src, lane, INPUT_TYPE));
    float scale;
    int sum;
    const char8 quantized = subgroup_quantize_q8_1_x4(values, &scale, &sum);
    vstore8(quantized, lane, (__global char *) dst->qs);
    if ((lane & 3u) == 0u) {
        dst->ds[lane / 4u] = convert_half2_rte((float2)(scale, scale * sum));
    }
}
#endif

#endif