#include "init_quant_lut.cl"

static inline uint32_t u4x4_to_u8x4(uint32_t x) {
    x = (x | (x << 8)) & 0x00ff00ffu;
    return (x | (x << 4)) & 0x0f0f0f0fu;
}

static inline uint32_t u2x4_to_u8x4(uint16_t x) {
    const uint32_t t = (x | (x << 6)) & (uint16_t)(0x3333);
    return (t | (t << 12u)) & 0x03030303u;
}

static inline uint32_t u2x4_to_u8x4_sub32(uint16_t x) {
    const uint16_t t = (x | (x << 6)) & (uint16_t)(0x3333);
    return (t * 0x10010u + 0xe0e0e0e0u) & 0xf0f0f0f0u;
}

static inline __attribute__((overloadable)) uint8_t test_bit_to_get_high4(uint32_t dat, int32_t idx, uint8_t val) {
    const uint32_t shift = test_bit_to_get_bit(dat, idx, 2);
    return (uint8_t)(bitfieldExtract((uint32_t)(val), (int32_t)(shift), 4));
    // const uint dat_shift = idx == 2 ? dat : (idx < 2 ? dat << (2 - idx) : dat >> (idx - 2));
    // return (uchar)(bitfieldExtract((uint)(val), (int)(dat_shift & 4u), 4));
    // return (val >> (dat_shift & 4u)) & (uchar)(0x0F);
}

static inline __attribute__((overloadable)) uint16_t shift_to_get_high4(uint16_t shift, uint16_t val) {
    return (val >> shift) & (uint16_t)(0x0F);
    // return (ushort)(bitfieldExtract((uint)(val), shift, 4));
}
static inline __attribute__((overloadable)) uint8_t shift_to_get_high4(uint16_t shift, uint8_t val) {
    return (val >> shift) & (uint8_t)(0x0F);
    // return (uchar)(bitfieldExtract((uint)(val), shift, 4));
}

static inline __attribute__((overloadable)) uint16_t test_bit_to_get_high4(uint16_t dat, int32_t idx, uint16_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);
}
static inline __attribute__((overloadable)) uint8_t test_bit_to_get_high4(uint16_t dat, int32_t idx, uint8_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);

    // arithmetic/logic execution dtype is at least 16bit and src1 does not accept byte
    // LLVM's shift uses same dtype for all srcs, so promote val to u16
}

static inline __attribute__((overloadable)) uint16_t test_bit_to_get_high4(uint8_t dat, int32_t idx, uint16_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);
}
static inline __attribute__((overloadable)) uint8_t test_bit_to_get_high4(uint8_t dat, int32_t idx, uint8_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);
}

#if defined(DATA_A_IQ2_K)
static inline void prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const ushort2 d_extra = u16_load_u16v2((const __global uint16_t *) &data_a[ib_k].d);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_idx = laneid & (uint16_t)(0x0c);
    const uint4 qs = (uint4)(data_a_packed32[ib_k].qs[qs_idx     ],
                             data_a_packed32[ib_k].qs[qs_idx + 1u],
                             data_a_packed32[ib_k].qs[qs_idx + 2u],
                             data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint32_t scale_packed = data_a_packed32[ib_k].scales[is_high_half ? 1u : 0u];
    const uint32_t scale_shifted = scale_packed >> (is_high_16 ? 4 : 0);
    const uint32_t scale_sub8 = ((scale_shifted | 0xF0F0F0F0u) - 0x78787878u) ^ 0x80808080u;
    *a_scales = as_char4(scale_sub8);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift = slot << 1u;
        const uint16_t extra_shift_idx = shift + (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
        const bool is_hi_table = (bool)((d_extra.y >> extra_shift_idx) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}

static inline void prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const ushort2 d_extra = u16_load_u16v2((const __global uint16_t *) &data_a[ib_k].d);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> (uint16_t)(2);
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_idx = laneid & (uint16_t)(0x0c);
    const uint4 qs = (uint4)(data_a_packed32[ib_k].qs[qs_idx     ],
                             data_a_packed32[ib_k].qs[qs_idx + 1u],
                             data_a_packed32[ib_k].qs[qs_idx + 2u],
                             data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint32_t scale_packed = data_a_packed32[ib_k].scales[is_high_half ? 1u : 0u];
    const uint32_t scale_shifted = scale_packed >> (is_high_16 ? 4 : 0);
    const uint32_t scale_sub8 = ((scale_shifted | 0xF0F0F0F0u) - 0x78787878u) ^ 0x80808080u;
    *a_scales = as_char4(scale_sub8); // as_char4(scale_shifted & 0x0F0F0F0Fu) - (char4)(-8)
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift = preshift_i << 1u;
        const uint16_t extra_shift_idx = preshift_i * (uint16_t)(2) + (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
        const bool is_hi_table = (bool)((d_extra.y >> extra_shift_idx) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                         unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                         unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                         unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ3_K)
static inline void prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const __global uint16_t * d_ptr = (const __global uint16_t *) &data_a_packed16[ib_k].d;
    ushort3 d_extra_scale_h;
    uint2 scales_l;
    mix_share_w3d4_per_simd4(u16_load_u32(d_ptr + (2 * subid - 1)), &d_extra_scale_h, &scales_l);
    *a_blk_scale = (float)(as_half(d_extra_scale_h.x));
    const uint16_t qs_idx = subid << 3;
    const uint16_t qh_idx = is_high_16 ? (uint16_t)(8) : (uint16_t)(0);
    const uint4 ql = u16_load_u32v4(&data_a_packed16[ib_k].qs[qs_idx]);
    const uint2 h = u16_load_u32v2(&data_a_packed16[ib_k].qh[qh_idx + (is_high_half ? 4u : 0u)]);
    const uint2 qh02 = share_per_simd8(h.x);
    const uint2 qh13 = share_per_simd8(h.y);
    const uint16_t scale_shift = (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
    const uint32_t scale_packed = is_high_half ? scales_l.y : scales_l.x;
    const uint32_t scale_nibbles = (scale_packed >> (is_high_16 ? 4u : 0u)) & 0x0F0F0F0Fu;
    const uint32_t scale_shifted = (scale_nibbles << 1u) | 0x01010101u;
    const uint16_t scale_h = d_extra_scale_h.z >> scale_shift;
    const uint32_t scale_sign = ((scale_h & (uint16_t)(0x55)) * 0x41041u) & 0x01010101u;
    *a_scales = as_char4((scale_sign * 254u) ^ scale_shifted);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift_h = slot + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const uint16_t shift_l = slot << 1u;
        const uint16_t extra_shift_idx = shift_l + scale_shift;
        const bool is_hi_table = (bool)((d_extra_scale_h.y >> extra_shift_idx) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq3_k(lut, ql.x >> shift_l, qh02.x >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql.y >> shift_l, qh13.x >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql.z >> shift_l, qh02.y >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql.w >> shift_l, qh13.y >> shift_h, is_hi_table));
    }
}

static inline void prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> (uint16_t)(2);
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const __global uint16_t * d_ptr = (const __global uint16_t *) &data_a_packed16[ib_k].d;
    ushort3 d_extra_scale_h;
    uint2 scales_l;
    mix_share_w3d4_per_simd4(u16_load_u32(d_ptr + (2 * subid - 1)), &d_extra_scale_h, &scales_l);
    *a_blk_scale = (float)(as_half(d_extra_scale_h.x));
    const uint16_t qs_idx = subid << 3;
    const uint16_t qh_idx = is_high_16 ? (uint16_t)(8) : (uint16_t)(0);
    const uint4 ql = u16_load_u32v4(&data_a_packed16[ib_k].qs[qs_idx]);
    const uint2 h = u16_load_u32v2(&data_a_packed16[ib_k].qh[qh_idx + (is_high_half ? 4u : 0u)]);
    const uint2 qh02 = share_per_simd8(h.x);
    const uint2 qh13 = share_per_simd8(h.y);
    const uint16_t scale_shift = (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
    const uint32_t scale_packed = is_high_half ? scales_l.y : scales_l.x;
    const uint32_t scale_nibbles = (scale_packed >> (is_high_16 ? 4u : 0u)) & 0x0F0F0F0Fu;
    const uint32_t scale_shifted = (scale_nibbles << 1u) | 0x01010101u;
    const uint16_t scale_h = d_extra_scale_h.z >> scale_shift;
    const uint32_t scale_sign = ((scale_h & (uint16_t)(0x55)) * 0x41041u) & 0x01010101u;
    *a_scales = as_char4((scale_sign * 254u) ^ scale_shifted);
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift_h = preshift_i + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const uint16_t shift_l = preshift_i << 1u;
        const uint16_t extra_shift_idx = preshift_i * (uint16_t)(2) + scale_shift;
        const bool is_hi_table = (bool)((d_extra_scale_h.y >> extra_shift_idx) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq3_k(lut, ql.x >> shift_l, qh02.x >> shift_h, is_hi_table),
                         unpack_iq3_k(lut, ql.y >> shift_l, qh13.x >> shift_h, is_hi_table),
                         unpack_iq3_k(lut, ql.z >> shift_l, qh02.y >> shift_h, is_hi_table),
                         unpack_iq3_k(lut, ql.w >> shift_l, qh13.y >> shift_h, is_hi_table));

    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ4_K)
static inline void prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const __global uint32_t * de_ptr = (const __global uint32_t *) &data_a_packed32[ib_k].de;
    ushort2 d_extra;
    uint32_t scales_h;
    // lanes 0-7 load de, lanes 8-15 load scales_h
    mix_share_per_simd8(de_ptr[subid >> 1u], &d_extra, &scales_h);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t table_offset_bits = d_extra.y >> (ib32 << 1u);
    const uint8 qs_packed = vload8(0, &data_a_packed32[ib_k].qs[qs_idx]);
    const uint4 qs0 = qs_packed.s0123;
    const uint4 qs1 = qs_packed.s4567;

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 2u) ? qs1 : qs0;
        const uint16_t shift = (slot & (uint16_t)(1)) << 2u;
        const bool is_hi_table = (bool)((table_offset_bits >> slot) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq4_k(lut, qs.x >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.y >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.z >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.w >> shift, is_hi_table));
    }

    const uint16_t scale_l = data_a_packed16[ib_k].scales_l[subid];
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint16_t scale_h = (uint8_t)(scales_h >> (subid * 8u));
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h);
    *a_scales = as_char4(scale_lo | scale_hi);
}

static inline void prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const __global uint32_t * de_ptr = (const __global uint32_t *) &data_a_packed32[ib_k].de;
    ushort2 d_extra;
    uint32_t scales_h;
    // lanes 0-7 load de, lanes 8-15 load scales_h
    mix_share_per_simd8(de_ptr[subid >> 1u], &d_extra, &scales_h);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const uint16_t row = (uint16_t)(get_sub_group_local_id()) & (uint16_t)(3);
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t table_offset_bits = d_extra.y >> (ib32 << 1u);

    const bool swap_qs_halves = (bool)(row & (uint16_t)(2));
    const uint8 qs_packed = vload8(0, &data_a_packed32[ib_k].qs[qs_idx]);
    const uint4 qs0 = swap_qs_halves ? qs_packed.s4567 : qs_packed.s0123;
    const uint4 qs1 = swap_qs_halves ? qs_packed.s0123 : qs_packed.s4567;
    const uint16_t shift0 = (row & (uint16_t)(1)) << 2u;
    const uint16_t shift1 = ((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2u;
    const bool is_hi_table0 = (bool)((table_offset_bits >> row) & (uint16_t)(1));
    const bool is_hi_table1 = (bool)((table_offset_bits >> (row ^ (uint16_t)(1))) & (uint16_t)(1));
    const bool is_hi_table2 = (bool)((table_offset_bits >> (row ^ (uint16_t)(2))) & (uint16_t)(1));
    const bool is_hi_table3 = (bool)((table_offset_bits >> (row ^ (uint16_t)(3))) & (uint16_t)(1));

    qs_a[0] = (int4)(unpack_iq4_k(lut, qs0.x >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.y >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.z >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.w >> shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq4_k(lut, qs0.x >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.y >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.z >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.w >> shift1, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq4_k(lut, qs1.x >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.y >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.z >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.w >> shift0, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq4_k(lut, qs1.x >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.y >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.z >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.w >> shift1, is_hi_table3));

    const uint16_t scale_l = data_a_packed16[ib_k].scales_l[subid];
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint16_t scale_h = (uint8_t)(scales_h >> (subid * 8u));
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h);
    *a_scales = as_char4(scale_lo | scale_hi);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ5_K)
static inline void prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const ushort2 d_extra = u16_load_u16v2((const __global uint16_t *) &data_a[ib_k].d);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint8 qs_packed = vload8(0, &data_a_packed32[ib_k].qs[qs_idx]);
    const uint4 qs0 = qs_packed.s0123;
    const uint4 qs1 = qs_packed.s4567;
    const uint8 qh_packed = share_per_simd4(vload2(0, &data_a_packed32[ib_k].qh[subid * 2u]));
    const uint4 qh0 = qh_packed.s0123;
    const uint4 qh1 = qh_packed.s4567;
    const uint16_t table_offset_bits = d_extra.y >> (ib32 << 1u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t block = slot >> 1u;
        const uint4 qs = ((slot & 1u) ? qs1 : qs0) >> (block << 2u);
        const uint4 qh = (((slot & 1u) ? qh1 : qh0) >> ib32) << (4u - block);
        const bool is_high_table = (bool)((table_offset_bits >> slot) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq5_k(lut, qs.x, qh.x, is_high_table),
                            unpack_iq5_k(lut, qs.y, qh.y, is_high_table),
                            unpack_iq5_k(lut, qs.z, qh.z, is_high_table),
                            unpack_iq5_k(lut, qs.w, qh.w, is_high_table));
    }

    const uint16_t scale_l = (uint16_t)(data_a_packed32[ib_k].scales_l[subid >> 1] >>
                                      ((subid & (uint16_t)(1)) << 4));
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(data_a[ib_k].scales_h[subid]);
    *a_scales = as_char4(scale_lo | scale_hi);
}

static inline void prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const ushort2 d_extra = u16_load_u16v2((const __global uint16_t *) &data_a[ib_k].d);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const uint8 qs_packed = vload8(0, &data_a_packed32[ib_k].qs[qs_idx]);
    const uint4 qs0 = is_odd_row ? qs_packed.s4567 : qs_packed.s0123;
    const uint4 qs1 = is_odd_row ? qs_packed.s0123 : qs_packed.s4567;
    const uint8 qh_packed = share_per_simd4(vload2(0, &data_a_packed32[ib_k].qh[subid * 2u]));
    const uint4 qh0 = is_odd_row ? qh_packed.s4567 : qh_packed.s0123;
    const uint4 qh1 = is_odd_row ? qh_packed.s0123 : qh_packed.s4567;
    const bool is_high_first = (bool)(row & (uint16_t)(2));
    const uint4 qh_shifted0 = qh0 >> ib32;
    const uint4 qh_shifted1 = qh1 >> ib32;
    const uint16_t table_offset_bits = d_extra.y >> (ib32 << 1);
    const bool is_high_table0 = (bool)((table_offset_bits >> row) & 1u);
    const bool is_high_table1 = (bool)((table_offset_bits >> (row ^ (uint16_t)(1))) & 1u);
    const bool is_high_table2 = (bool)((table_offset_bits >> (row ^ (uint16_t)(2))) & 1u);
    const bool is_high_table3 = (bool)((table_offset_bits >> (row ^ (uint16_t)(3))) & 1u);

    qs_a[0] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs0.x >> 4u) : qs0.x, is_high_first ? (qh_shifted0.x << 3u) : (qh_shifted0.x << 4u), is_high_table0),
                     unpack_iq5_k(lut, is_high_first ? (qs0.y >> 4u) : qs0.y, is_high_first ? (qh_shifted0.y << 3u) : (qh_shifted0.y << 4u), is_high_table0),
                     unpack_iq5_k(lut, is_high_first ? (qs0.z >> 4u) : qs0.z, is_high_first ? (qh_shifted0.z << 3u) : (qh_shifted0.z << 4u), is_high_table0),
                     unpack_iq5_k(lut, is_high_first ? (qs0.w >> 4u) : qs0.w, is_high_first ? (qh_shifted0.w << 3u) : (qh_shifted0.w << 4u), is_high_table0));
    qs_a[1] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs1.x >> 4u) : qs1.x, is_high_first ? (qh_shifted1.x << 3u) : (qh_shifted1.x << 4u), is_high_table1),
                     unpack_iq5_k(lut, is_high_first ? (qs1.y >> 4u) : qs1.y, is_high_first ? (qh_shifted1.y << 3u) : (qh_shifted1.y << 4u), is_high_table1),
                     unpack_iq5_k(lut, is_high_first ? (qs1.z >> 4u) : qs1.z, is_high_first ? (qh_shifted1.z << 3u) : (qh_shifted1.z << 4u), is_high_table1),
                     unpack_iq5_k(lut, is_high_first ? (qs1.w >> 4u) : qs1.w, is_high_first ? (qh_shifted1.w << 3u) : (qh_shifted1.w << 4u), is_high_table1));
    qs_a[2] = (int4)(unpack_iq5_k(lut, is_high_first ? qs0.x : (qs0.x >> 4u), is_high_first ? (qh_shifted0.x << 4u) : (qh_shifted0.x << 3u), is_high_table2),
                     unpack_iq5_k(lut, is_high_first ? qs0.y : (qs0.y >> 4u), is_high_first ? (qh_shifted0.y << 4u) : (qh_shifted0.y << 3u), is_high_table2),
                     unpack_iq5_k(lut, is_high_first ? qs0.z : (qs0.z >> 4u), is_high_first ? (qh_shifted0.z << 4u) : (qh_shifted0.z << 3u), is_high_table2),
                     unpack_iq5_k(lut, is_high_first ? qs0.w : (qs0.w >> 4u), is_high_first ? (qh_shifted0.w << 4u) : (qh_shifted0.w << 3u), is_high_table2));
    qs_a[3] = (int4)(unpack_iq5_k(lut, is_high_first ? qs1.x : (qs1.x >> 4u), is_high_first ? (qh_shifted1.x << 4u) : (qh_shifted1.x << 3u), is_high_table3),
                     unpack_iq5_k(lut, is_high_first ? qs1.y : (qs1.y >> 4u), is_high_first ? (qh_shifted1.y << 4u) : (qh_shifted1.y << 3u), is_high_table3),
                     unpack_iq5_k(lut, is_high_first ? qs1.z : (qs1.z >> 4u), is_high_first ? (qh_shifted1.z << 4u) : (qh_shifted1.z << 3u), is_high_table3),
                     unpack_iq5_k(lut, is_high_first ? qs1.w : (qs1.w >> 4u), is_high_first ? (qh_shifted1.w << 4u) : (qh_shifted1.w << 3u), is_high_table3));

    const uint16_t scale_l = (uint16_t)(data_a_packed32[ib_k].scales_l[subid >> 1] >>
                                      ((subid & (uint16_t)(1)) << 4));
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(data_a[ib_k].scales_h[subid]);
    *a_scales = as_char4(scale_lo | scale_hi);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ6_K)
static inline void prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const ushort2 d_extra = u16_load_u16v2((const __global uint16_t *) &data_a[ib_k].d);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t qh_idx = (ib32 >> 2u) << 3u;
    const uint8 qs_packed = vload8(0, &data_a_packed32[ib_k].qs[qs_idx]);
    const uint4 qs0 = qs_packed.s0123;
    const uint4 qs1 = qs_packed.s4567;
    const uint4 qh0 = (uint4)(data_a_packed32[ib_k].qh[qh_idx + 0u],
                              data_a_packed32[ib_k].qh[qh_idx + 1u],
                              data_a_packed32[ib_k].qh[qh_idx + 2u],
                              data_a_packed32[ib_k].qh[qh_idx + 3u]);
    const uint4 qh1 = (uint4)(data_a_packed32[ib_k].qh[qh_idx + 4u],
                              data_a_packed32[ib_k].qh[qh_idx + 5u],
                              data_a_packed32[ib_k].qh[qh_idx + 6u],
                              data_a_packed32[ib_k].qh[qh_idx + 7u]);
    const uint16_t table_offset_bits = d_extra.y >> (ib32 << 1u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 1u) ? qs1 : qs0;
        const uint4 qh = (slot & 1u) ? qh1 : qh0;
        const uint16_t block = ib32 + (slot >> 1u);
        const uint16_t shift = (block & (uint16_t)(3)) << 1u;
        const bool is_hi_table = (bool)((table_offset_bits >> slot) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq6_k(lut, qs.x, qh.x, shift, is_hi_table),
                            unpack_iq6_k(lut, qs.y, qh.y, shift, is_hi_table),
                            unpack_iq6_k(lut, qs.z, qh.z, shift, is_hi_table),
                            unpack_iq6_k(lut, qs.w, qh.w, shift, is_hi_table));
    }

    *a_scales = as_char4(data_a_packed32[ib_k].scales[subid]);
}

static inline void prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales, float * a_blk_scale) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const ushort2 d_extra = u16_load_u16v2((const __global uint16_t *) &data_a[ib_k].d);
    *a_blk_scale = (float)(as_half(d_extra.x));
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2;
    const uint16_t ib32 = subid << 1;
    const uint16_t qs_idx = ib32 << 2;
    const uint16_t qh_idx = (ib32 >> 2) << 3;
    const uint16_t qh_idx0 = qh_idx + ((row & (uint16_t)(1)) << 2);
    const uint16_t qh_idx1 = qh_idx + (((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2);
    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const uint8 qs_packed = vload8(0, &data_a_packed32[ib_k].qs[qs_idx]);
    const uint4 qs0 = is_odd_row ? qs_packed.s4567 : qs_packed.s0123;
    const uint4 qs1 = is_odd_row ? qs_packed.s0123 : qs_packed.s4567;
    const uint4 qh0 = (uint4)(data_a_packed32[ib_k].qh[qh_idx0 + 0u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 1u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 2u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 3u]);
    const uint4 qh1 = (uint4)(data_a_packed32[ib_k].qh[qh_idx1 + 0u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 1u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 2u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 3u]);
    const uint16_t block0 = ib32 + ((row & (uint16_t)(2)) >> 1);
    const uint16_t block1 = ib32 + (((row ^ (uint16_t)(2)) & (uint16_t)(2)) >> 1);
    const uint16_t shift0 = (block0 & (uint16_t)(3)) << 1;
    const uint16_t shift1 = (block1 & (uint16_t)(3)) << 1;
    const uint16_t table_offset_bits = d_extra.y >> (ib32 << 1);
    const bool is_hi_table0 = (bool)((table_offset_bits >> row) & 1u);
    const bool is_hi_table1 = (bool)((table_offset_bits >> (row ^ (uint16_t)(1))) & 1u);
    const bool is_hi_table2 = (bool)((table_offset_bits >> (row ^ (uint16_t)(2))) & 1u);
    const bool is_hi_table3 = (bool)((table_offset_bits >> (row ^ (uint16_t)(3))) & 1u);

    qs_a[0] = (int4)(unpack_iq6_k(lut, qs0.x, qh0.x, shift0, is_hi_table0),
                     unpack_iq6_k(lut, qs0.y, qh0.y, shift0, is_hi_table0),
                     unpack_iq6_k(lut, qs0.z, qh0.z, shift0, is_hi_table0),
                     unpack_iq6_k(lut, qs0.w, qh0.w, shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq6_k(lut, qs1.x, qh1.x, shift0, is_hi_table1),
                     unpack_iq6_k(lut, qs1.y, qh1.y, shift0, is_hi_table1),
                     unpack_iq6_k(lut, qs1.z, qh1.z, shift0, is_hi_table1),
                     unpack_iq6_k(lut, qs1.w, qh1.w, shift0, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq6_k(lut, qs0.x, qh0.x, shift1, is_hi_table2),
                     unpack_iq6_k(lut, qs0.y, qh0.y, shift1, is_hi_table2),
                     unpack_iq6_k(lut, qs0.z, qh0.z, shift1, is_hi_table2),
                     unpack_iq6_k(lut, qs0.w, qh0.w, shift1, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq6_k(lut, qs1.x, qh1.x, shift1, is_hi_table3),
                     unpack_iq6_k(lut, qs1.y, qh1.y, shift1, is_hi_table3),
                     unpack_iq6_k(lut, qs1.z, qh1.z, shift1, is_hi_table3),
                     unpack_iq6_k(lut, qs1.w, qh1.w, shift1, is_hi_table3));

    *a_scales = as_char4(data_a_packed32[ib_k].scales[subid]);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQK_ROW)
static inline uint16_t iqks_load_u16(const __global A_TYPE * weights, uint32_t offset) {
    OPENCL_ASSUME((offset & 1u) == 0u);
    return ((const __global uint16_t *) weights)[offset / 2u];
}

static inline uint32_t iqks_load_u32(const __global A_TYPE * weights, uint32_t offset) {
#if A_TYPE_ALIGN >= 4
    OPENCL_ASSUME((offset & 3u) == 0u);
    return ((const __global uint32_t *) weights)[offset / 4u];
#else
    return u16_load_u32((const __global uint16_t *) ((const __global uint8_t *) weights + offset));
#endif
}

static inline float iqks_row_scale(const __global A_TYPE * weights, uint32_t row_offset) {
#if defined(A_ROW_META_IS_HALF)
    return (float)(as_half(iqks_load_u16(weights, row_offset)));
#else
    return as_float(iqks_load_u32(weights, row_offset));
#endif
}

#if defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT) || defined(DATA_A_IQ3_KT) || defined(DATA_A_IQ4_KT)
static __constant uint8 iqkt_steps_const = (uint8)(
    0xCBAC1FEDu, 0xC8734169u, 0xBD2B4535u, 0xE50C7D11u,
    0x1220D7BDu, 0x94839CF9u, 0x58267985u, 0x60B19B21u);

static inline uint16 get_iqkt_steps8(void) {
    uint lane_steps;
#if defined(INTEL_IP_VERSION) && 0
    __asm__("{\n"
            ".decl lo v_type=G type=ud num_elts=8 align=dword alias=<%0, 0>\n"
            ".decl hi v_type=G type=ud num_elts=8 align=dword alias=<%0, 32>\n"
            "mov (M1, 8) lo(0,0)<1> %1(0,0)<0;8,1>\n"
            "shl (M1, 8) hi(0,0)<1> %1(0,0)<0;8,1> 0xC:ud\n"
            "}\n"
            : "=rw"(lane_steps)
            : "rw.u"(iqkt_steps_const));
#else
    const uint32_t lane_id = (uint32_t)(get_sub_group_local_id());
    lane_steps = iqkt_steps_const[lane_id % 8u] << (lane_id < 8u ? 0u : 12u);
#endif

    uint16 steps;
    OPENCL_UNROLL for (uint32_t lane = 0; lane < 16u; ++lane) {
        steps[lane] = sub_group_broadcast(lane_steps, lane);
    }
    return steps;
}

static inline int32_t iqkt_pack4(uint4 states) {
    const uint4 values = states & 0x3F3F3F3Fu;
    const int4 sums = (int4)(dot_acc_sat_4x8packed_ss_int(values.x, 0x01010101u, -126),
                             dot_acc_sat_4x8packed_ss_int(values.y, 0x01010101u, -126),
                             dot_acc_sat_4x8packed_ss_int(values.z, 0x01010101u, -126),
                             dot_acc_sat_4x8packed_ss_int(values.w, 0x01010101u, -126));
#if defined(INTEL_IP_VERSION)
    int32_t packed;
    __asm__("{\n"
        ".decl packed_ub v_type=G type=ub num_elts=64 align=GRF alias=<%0, 0>\n"
        ".decl sum0_uw v_type=G type=uw num_elts=32 align=GRF alias=<%1, 0>\n"
        ".decl sum1_ub v_type=G type=ub num_elts=64 align=GRF alias=<%2, 0>\n"
        ".decl sum2_uw v_type=G type=uw num_elts=32 align=GRF alias=<%3, 0>\n"
        ".decl sum3_ub v_type=G type=ub num_elts=64 align=GRF alias=<%4, 0>\n"
        PREPARE_MAD_COMBINE()
        PREPARE_MAD_SHL16()
        "mad (M1, 16) %0(0,0)<1> sum2_uw(0,0)<2;1,0> " MAD_SHL16_ARG " sum0_uw(0,0)<2;1,0>\n"
        "mov (M1, 16) packed_ub(0,1)<4> sum1_ub(0,0)<4;1,0>\n"
        "mov (M1, 16) packed_ub(0,3)<4> sum3_ub(0,0)<4;1,0>\n"
        "}\n"
        : "=rw"(packed)
        : "rw"(sums.x), "rw"(sums.y), "rw"(sums.z), "rw"(sums.w));
    return packed;
#else
    return as_int(convert_char4(sums));
#endif
}

#if defined(INTEL_IP_VERSION)
static inline int32_t iqkt_pack_seed(uint32_t seed, uint4 steps, uint4 steps_shifted) {
    uint4 states;
    __asm__("{\n"
            ".decl step0 v_type=G type=ud num_elts=1 align=dword alias=<%5, 0>\n"
            ".decl step1 v_type=G type=ud num_elts=1 align=dword alias=<%5, 4>\n"
            ".decl step2 v_type=G type=ud num_elts=1 align=dword alias=<%5, 8>\n"
            ".decl step3 v_type=G type=ud num_elts=1 align=dword alias=<%5, 12>\n"
            ".decl shifted0 v_type=G type=ud num_elts=1 align=dword alias=<%6, 0>\n"
            ".decl shifted1 v_type=G type=ud num_elts=1 align=dword alias=<%6, 4>\n"
            ".decl shifted2 v_type=G type=ud num_elts=1 align=dword alias=<%6, 8>\n"
            ".decl shifted3 v_type=G type=ud num_elts=1 align=dword alias=<%6, 12>\n"
            ".decl seed_uw v_type=G type=uw num_elts=32 align=GRF alias=<%4, 0>\n"
            "mad (M1, 16) %0(0,0)<1> seed_uw(0,0)<2;1,0> step0(0,0)<0;1,0> shifted0(0,0)<0;1,0>\n"
            "mad (M1, 16) %1(0,0)<1> seed_uw(0,0)<2;1,0> step1(0,0)<0;1,0> shifted1(0,0)<0;1,0>\n"
            "mad (M1, 16) %2(0,0)<1> seed_uw(0,0)<2;1,0> step2(0,0)<0;1,0> shifted2(0,0)<0;1,0>\n"
            "mad (M1, 16) %3(0,0)<1> seed_uw(0,0)<2;1,0> step3(0,0)<0;1,0> shifted3(0,0)<0;1,0>\n"
            "}\n"
            : "=rw"(states.x), "=rw"(states.y), "=rw"(states.z), "=rw"(states.w)
            : "rw"(seed), "rw.u"(steps), "rw.u"(steps_shifted));
    return iqkt_pack4(states);
}
#endif

static inline int8_t iq1kt_unpack32(__local iqk_lut * lut, uint16_t header, uint32_t low_packed, uint32_t high_packed, bool swap_halves, int4 qs_a[2]) {
    const uchar4 low = as_uchar4(low_packed);
    const uchar4 high = as_uchar4(high_packed & 0x0F0F0F0Fu);
    const ushort seeds_x = as_ushort((uchar2)(low.x, high.x)) | ((uint16_t)(0x1000) << ((header >> 4u) & (uint16_t)(1)));
    const ushort seeds_y = as_ushort((uchar2)(low.y, high.y)) | ((uint16_t)(0x1000) << ((header >> 5u) & (uint16_t)(1)));
    const ushort seeds_z = as_ushort((uchar2)(low.z, high.z)) | ((uint16_t)(0x1000) << ((header >> 6u) & (uint16_t)(1)));
    const ushort seeds_w = as_ushort((uchar2)(low.w, high.w)) | ((uint16_t)(0x1000) << ((header >> 7u) & (uint16_t)(1)));
    const ushort seeds0 = swap_halves ? seeds_z : seeds_x;
    const ushort seeds1 = swap_halves ? seeds_w : seeds_y;
    const ushort seeds2 = swap_halves ? seeds_x : seeds_z;
    const ushort seeds3 = swap_halves ? seeds_y : seeds_w;
    const uint16 steps = get_iqkt_steps8();
    const uint4 steps_lo = steps.s0123;
    const uint4 steps_hi = steps.s4567;
    qs_a[0] = (int4)(iqkt_pack4(seeds0 * steps_lo), iqkt_pack4(seeds0 * steps_hi),
                     iqkt_pack4(seeds1 * steps_lo), iqkt_pack4(seeds1 * steps_hi));
    qs_a[1] = (int4)(iqkt_pack4(seeds2 * steps_lo), iqkt_pack4(seeds2 * steps_hi),
                     iqkt_pack4(seeds3 * steps_lo), iqkt_pack4(seeds3 * steps_hi));
    return (int8_t)(lut[header & (uint16_t)(15)]);
}

static inline int2 iq23kt_pack_seed_u16v2(uint32_t packed_seeds, uint4 steps, uint4 steps_shifted) {
#if defined(INTEL_IP_VERSION)
    return (int2)(iqkt_pack_seed(packed_seeds, steps, steps_shifted),
                  iqkt_pack_seed(packed_seeds >> 16u, steps, steps_shifted));
#else
    const ushort2 seeds = as_ushort2(packed_seeds);
    return (int2)(iqkt_pack4(seeds.x * steps + steps_shifted),
                  iqkt_pack4(seeds.y * steps + steps_shifted));
#endif
}

static inline int4 iq23kt_unpack16(uint32_t packed_seeds) {
    const uint16 steps = get_iqkt_steps8();
    const uint4 steps_lo = steps.s0123;
    const uint4 steps_hi = steps.s4567;
    const uint4 shifted_lo = steps.s89ab;
    const uint4 shifted_hi = steps.scdef;
    const int2 packed_lo = iq23kt_pack_seed_u16v2(packed_seeds, steps_lo, shifted_lo);
    const int2 packed_hi = iq23kt_pack_seed_u16v2(packed_seeds, steps_hi, shifted_hi);
    return (int4)(packed_lo.x, packed_hi.x, packed_lo.y, packed_hi.y);
}

static inline int32_t iq3kt_apply_signs(int32_t packed, uint32_t signs) {
    const uint32_t values = as_uint(packed);
    const uint32_t flip = ((values >> 7u) ^ signs) & 0x01010101u;
    const uint32_t mask = flip * 0x7fu;
    const uint32_t biased = (values | 0x80808080u) ^ mask;
    return as_int((biased - mask) ^ (~values & 0x80808080u));
}

static inline int4 iq3kt_unpack16_signed(uint32_t packed_seeds, uint4 signs) {
    const int4 values = iq23kt_unpack16(packed_seeds);
    return (int4)(iq3kt_apply_signs(values.x, signs.x), iq3kt_apply_signs(values.y, signs.y),
                  iq3kt_apply_signs(values.z, signs.z), iq3kt_apply_signs(values.w, signs.w));
}

static inline int32_t iq4kt_pack_seed(ushort seed, uint4 steps, uint4 steps_shifted) {
#if defined(INTEL_IP_VERSION)
    return iqkt_pack_seed((uint32_t)seed, steps, steps_shifted);
#else
    return iqkt_pack4(seed * steps + steps_shifted);
#endif
}

static inline int4 iq4kt_unpack16(uint32_t low_packed, uint32_t high_packed, uint16_t extra, uint32_t seed_bias) {
    const uint32_t extra_pairs = ((uint32_t)extra | ((uint32_t)extra << 10u)) & 0x003F003Fu;
    const uint32_t extra_bytes = ((extra_pairs << 4u) | (extra_pairs << 9u)) & 0x70707070u;
    const uchar4 low = as_uchar4(low_packed);
    const uchar4 high = as_uchar4((high_packed & 0x0F0F0F0Fu) | extra_bytes | seed_bias);
    const ushort seed_x = as_ushort((uchar2)(low.x, high.x));
    const ushort seed_y = as_ushort((uchar2)(low.y, high.y));
    const ushort seed_z = as_ushort((uchar2)(low.z, high.z));
    const ushort seed_w = as_ushort((uchar2)(low.w, high.w));
    const uint16 steps = get_iqkt_steps8();
    return (int4)(iq4kt_pack_seed(seed_x, steps.s0123, steps.s89ab),
                  iq4kt_pack_seed(seed_y, steps.s0123, steps.s89ab),
                  iq4kt_pack_seed(seed_z, steps.s0123, steps.s89ab),
                  iq4kt_pack_seed(seed_w, steps.s0123, steps.s89ab));
}

static inline int8_t iq4kt_unpack32(uint32_t header, uint2 low, uint2 high, bool swap_halves, int4 qs_a[2]) {
    const uint16_t seed_bit = (uint16_t)(header) & (uint16_t)(1);
    const uint32_t seed_bias = seed_bit * 0x80808080u;
    const int4 values0 = iq4kt_unpack16(low.x, high.x, (uint16_t)(header >> 8u), seed_bias);
    const int4 values1 = iq4kt_unpack16(low.y, high.y, (uint16_t)(header >> 20u), seed_bias);
    qs_a[0] = swap_halves ? values1 : values0;
    qs_a[1] = swap_halves ? values0 : values1;
    return (int8_t)((int16_t)(((uint16_t)(header) >> 1u) & (uint16_t)(127)) - (int16_t)(64));
}

#if defined(DATA_A_IQ1_KT)
static inline char4 iqkt_unpack64(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, uint32_t block_base, bool swap_blocks, bool swap_halves, int4 qs_a[4]) {
    const __global uint32_t * block = weights + (block_byte_offset >> 2u);
    const uint16_t header_pair = iqks_load_u16(weights, block_byte_offset + block_base);
    const uint2 low_raw = vload2(0, block + 2u + block_base);
    const uint2 high_raw = vload2(0, block + 10u + (block_base & 3u)) >> (block_base & 4u);
    const ushort2 headers_raw = (ushort2)(header_pair & (uint16_t)(0xff), header_pair >> (uint16_t)(8));
    const ushort2 headers = swap_blocks ? headers_raw.yx : headers_raw;
    const uint2 low = swap_blocks ? low_raw.yx : low_raw;
    const uint2 high = swap_blocks ? high_raw.yx : high_raw;
    const int8_t scale0 = iq1kt_unpack32(lut, headers.x, low.x, high.x, swap_halves, qs_a);
    const int8_t scale1 = iq1kt_unpack32(lut, headers.y, low.y, high.y, swap_halves, qs_a + 2);
    const char4 scales = (char4)(scale0, scale0, scale1, scale1);
    return swap_blocks ? scales.zwxy : scales;
}
#elif defined(DATA_A_IQ2_KT) || defined(DATA_A_IQ3_KT)
static inline char4 iqkt_unpack64(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, uint32_t block_base, bool swap_blocks, bool swap_halves, int4 qs_a[4]) {
    const __global uint32_t * block = weights + (block_byte_offset >> 2u);
    const uint4 seeds_raw = vload4(0, block + 1u + 2u * block_base);
    const uint4 seeds_blocks = swap_blocks ? seeds_raw.zwxy : seeds_raw;
    const uint4 seeds = swap_halves ? seeds_blocks.yxwz : seeds_blocks;
#if defined(DATA_A_IQ3_KT)
    const uint8 signs = vload8(0, block + 17u);
    const uint4 signs_lo = swap_halves ? signs.s4567 : signs.s0123;
    const uint4 signs_hi = swap_halves ? signs.s0123 : signs.s4567;
    const uint32_t shift0 = block_base + (uint32_t)(swap_blocks);
    const uint32_t shift1 = block_base + (uint32_t)(!swap_blocks);
    qs_a[0] = iq3kt_unpack16_signed(seeds.x, signs_lo >> shift0);
    qs_a[1] = iq3kt_unpack16_signed(seeds.y, signs_hi >> shift0);
    qs_a[2] = iq3kt_unpack16_signed(seeds.z, signs_lo >> shift1);
    qs_a[3] = iq3kt_unpack16_signed(seeds.w, signs_hi >> shift1);
#else
    qs_a[0] = iq23kt_unpack16(seeds.x);
    qs_a[1] = iq23kt_unpack16(seeds.y);
    qs_a[2] = iq23kt_unpack16(seeds.z);
    qs_a[3] = iq23kt_unpack16(seeds.w);
#endif
    const uint16_t scales = iqks_load_u16(weights, block_byte_offset + (block_base & 2u)) >> (block_base & 4u);
    const uint16_t nibble0 = scales & (uint16_t)(0x0f);
    const uint16_t nibble1 = (scales >> 8u) & (uint16_t)(0x0f);
#if defined(DATA_A_IQ2_KT)
    const int8_t scale0 = (int8_t)(lut[nibble0]);
    const int8_t scale1 = (int8_t)(lut[nibble1]);
#else
    const int8_t scale0 = (int8_t)(nibble0);
    const int8_t scale1 = (int8_t)(nibble1);
#endif
    return (char4)(scale0, scale0, scale1, scale1);
}
#elif defined(DATA_A_IQ4_KT)
static inline char4 iqkt_unpack64(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, uint32_t block_base, bool swap_blocks, bool swap_halves, int4 qs_a[4]) {
    const __global uint32_t * block = weights + (block_byte_offset >> 2u);
    const uint2 headers_raw = vload2(0, block + block_base);
    const uint4 low_raw = vload4(0, block + 8u + 2u * block_base);
    const uint4 high_raw = vload4(0, block + 24u + 2u * (block_base & 3u)) >> (block_base & 4u);
    const uint2 headers = swap_blocks ? headers_raw.yx : headers_raw;
    const uint4 low = swap_blocks ? low_raw.zwxy : low_raw;
    const uint4 high = swap_blocks ? high_raw.zwxy : high_raw;
    const int8_t scale0 = iq4kt_unpack32(headers.x, low.xy, high.xy, swap_halves, qs_a);
    const int8_t scale1 = iq4kt_unpack32(headers.y, low.zw, high.zw, swap_halves, qs_a + 2);
    const char4 scales = (char4)(scale0, scale0, scale1, scale1);
    return swap_blocks ? scales.zwxy : scales;
}
#endif

static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint32_t block_base = (uint32_t)(subid) << 1u;
    *a_scales = iqkt_unpack64(weights, lut, block_byte_offset, block_base, false, false, qs_a);
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> (uint16_t)(2);
    const uint32_t block_base = (uint32_t)(subid) << 1u;
    const bool swap_blocks = (bool)(row & (uint16_t)(2));
    const bool swap_halves = (bool)(row & (uint16_t)(1));
    *a_scales = iqkt_unpack64(weights, lut, block_byte_offset, block_base, swap_blocks, swap_halves, qs_a);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ2_KS)
static inline void rm_prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = laneid & (uint16_t)(0x0c);
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint32_t qs_offset_bytes = block_byte_offset + 6u + 4u * qs_offset;
    const uint4 qs = u16_load_u32v4((const __global uint16_t *) ((const __global uint8_t *) weights + qs_offset_bytes));
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + 2u + (is_high_half ? 2u : 0u));
    const uint32_t scale_lo4 = u4x4_to_u8x4(scale_packed);
    const uint32_t e = extra >> (is_high_half ? 12u : 8u);
    const uint32_t neg_scale_hi4bit = (~e) & 0x0fu;
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift = slot << 1u;
        const uint16_t extra_shift_idx = slot + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const bool is_hi_table = (bool)((extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}

static inline void rm_prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> (uint16_t)(2);
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = laneid & (uint16_t)(0x0c);
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint32_t qs_offset_bytes = block_byte_offset + 6u + 4u * qs_offset;
    const uint4 qs = u16_load_u32v4((const __global uint16_t *) ((const __global uint8_t *) weights + qs_offset_bytes));
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + 2u + (is_high_half ? 2u : 0u));
    const uint32_t scale_lo4 = u4x4_to_u8x4(scale_packed);
    const uint32_t e = extra >> (is_high_half ? 12u : 8u);
    const uint32_t neg_scale_hi4bit = (~e) & 0x0fu;
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift = preshift_i << 1;
        const uint16_t extra_shift_idx = preshift_i + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const bool is_hi_table = (bool)((extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                         unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                         unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                         unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ3_KS)
static inline void rm_prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = (is_high_half ? (uint16_t)(32) : (uint16_t)(0)) +
                               (is_high_16 ? (uint16_t)(16) : (uint16_t)(0));
    const uint16_t qh_offset = is_high_16 ? (uint16_t)(16) : (uint16_t)(0);
    const uint32_t qs_offset_bytes = block_byte_offset + 6u + qs_offset;
    const uint32_t qh_offset_bytes = block_byte_offset + 70u + qh_offset;
    const uint4 ql = u16_load_u32v4((const __global uint16_t *) ((const __global uint8_t *) weights + qs_offset_bytes));
    const uint2 h = u16_load_u32v2((const __global uint16_t *) ((const __global uint8_t *) weights + qh_offset_bytes + (is_high_half ? 8u : 0u)));
    const uint2 qh02 = share_per_simd8(h.x);
    const uint2 qh13 = share_per_simd8(h.y);
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint16_t scale_group_offset = is_high_half ? 4u : 0u;
    const uint32_t scale_packed = u16_load_u32((const __global uint16_t *) ((const __global uint8_t *) weights + block_byte_offset + 2u));
    const uint32_t scale_lo4 = (scale_packed >> scale_group_offset) & 0x0f0f0f0fu;
    const uint16_t neg_scale_hi4bit = (~(extra >> scale_group_offset)) & (uint16_t)(0x0f);
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift_h = slot + scale_group_offset;
        const uint16_t shift_l = slot << 1u;
        const bool is_hi_table = (bool)((extra >> (shift_h + (uint16_t)(8))) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq3_k(lut, ql.x >> shift_l, qh02.x >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql.y >> shift_l, qh13.x >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql.z >> shift_l, qh02.y >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql.w >> shift_l, qh13.y >> shift_h, is_hi_table));
    }
}

static inline void rm_prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = (is_high_half ? (uint16_t)(32) : (uint16_t)(0)) +
                               (is_high_16 ? (uint16_t)(16) : (uint16_t)(0));
    const uint16_t qh_offset = is_high_16 ? (uint16_t)(16) : (uint16_t)(0);
    const uint32_t qs_offset_bytes = block_byte_offset +  6u + qs_offset;
    const uint32_t qh_offset_bytes = block_byte_offset + 70u + qh_offset;
    const uint4 ql = u16_load_u32v4((const __global uint16_t *) ((const __global uint8_t *) weights + qs_offset_bytes));
    const uint2 h = u16_load_u32v2((const __global uint16_t *) ((const __global uint8_t *) weights + qh_offset_bytes + (is_high_half ? 8u : 0u)));
    const uint2 qh02 = share_per_simd8(h.x);
    const uint2 qh13 = share_per_simd8(h.y);
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint32_t scale_group_offset = is_high_half ? 4u : 0u;
    const uint32_t scale_packed = u16_load_u32((const __global uint16_t *) ((const __global uint8_t *) weights + block_byte_offset + 2u));
    const uint32_t scale_lo4 = (scale_packed >> (is_high_half ? 4u : 0u)) & 0x0f0f0f0fu;
    const uint16_t e = extra >> (is_high_half ? 4u : 0u);
    const uint16_t neg_scale_hi4bit = (~e) & (uint16_t)(0x0f);
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift_h = preshift_i + (uint16_t)(scale_group_offset);
        const uint16_t shift_l = preshift_i << 1;
        const bool is_hi_table = (bool)((extra >> (shift_h + (uint16_t)(8))) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq3_k(lut, ql.x >> shift_l, qh02.x >> shift_h, is_hi_table),
                         unpack_iq3_k(lut, ql.y >> shift_l, qh13.x >> shift_h, is_hi_table),
                         unpack_iq3_k(lut, ql.z >> shift_l, qh02.y >> shift_h, is_hi_table),
                         unpack_iq3_k(lut, ql.w >> shift_l, qh13.y >> shift_h, is_hi_table));
    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ4_KS)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4u);
    const __global uint * qs_ptr = (const __global uint *) ((const __global uint8_t *) weights + qs_offset);
    const uint8 qs_packed = vload8(0, qs_ptr);
    const uint4 qs0 = qs_packed.s0123;
    const uint4 qs1 = qs_packed.s4567;
    const ushort2 scale_repeated = convert_ushort2(as_uchar2(iqks_load_u16(weights, block_byte_offset + ib32))) * (uint16_t)(0x0101);
    *a_scales = as_char4((as_uint(scale_repeated) & 0xfefefefeu) ^ 0x81818181u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 2u) ? qs1 : qs0;
        const uint16_t shift = (slot & (uint16_t)(1)) << 2u;
        const bool is_hi_table = (bool)(scale_repeated[slot >> 1u] & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq4_k(lut, qs.x >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.y >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.z >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.w >> shift, is_hi_table));
    }
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2;
    const uint16_t ib32 = subid << 1;
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4);

    const bool swap_qs_halves = (bool)(row & (uint16_t)(2));
    const __global uint * qs_ptr = (const __global uint *) ((const __global uint8_t *) weights + qs_offset);
    const uint8 qs_packed = vload8(0, qs_ptr);
    const uint4 qs0 = swap_qs_halves ? qs_packed.s4567 : qs_packed.s0123;
    const uint4 qs1 = swap_qs_halves ? qs_packed.s0123 : qs_packed.s4567;
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + ib32);
    const uchar2 scale_bytes = as_uchar2(scale_packed);
    const uint16_t scale_lo = (uint16_t)(scale_bytes.x) * (uint16_t)(0x0101);
    const uint16_t scale_hi = (uint16_t)(scale_bytes.y) * (uint16_t)(0x0101);
    const uint32_t scale_repeated = as_uint((ushort2)(scale_lo, scale_hi));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint16_t table_bits = ((scale_lo & (uint16_t)(1)) * (uint16_t)(3)) |
                                ((scale_hi & (uint16_t)(1)) * (uint16_t)(12));
    const uint16_t shift0 = (row & (uint16_t)(1)) << 2;
    const uint16_t shift1 = ((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2;
    const bool is_hi_table0 = (bool)((table_bits >> row) & 1u);
    const bool is_hi_table1 = (bool)((table_bits >> (row ^ (uint16_t)(1))) & 1u);
    const bool is_hi_table2 = (bool)((table_bits >> (row ^ (uint16_t)(2))) & 1u);
    const bool is_hi_table3 = (bool)((table_bits >> (row ^ (uint16_t)(3))) & 1u);

    qs_a[0] = (int4)(unpack_iq4_k(lut, qs0.x >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.y >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.z >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.w >> shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq4_k(lut, qs0.x >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.y >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.z >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.w >> shift1, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq4_k(lut, qs1.x >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.y >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.z >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.w >> shift0, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq4_k(lut, qs1.x >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.y >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.z >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.w >> shift1, is_hi_table3));
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ4_KSS)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint32_t qs_offset = block_byte_offset + (ib32 << 4u);
    const __global uint * qs_ptr = (const __global uint *) ((const __global uint8_t *) weights + qs_offset);
    const uint8 qs_packed = vload8(0, qs_ptr);
    const uint4 qs0_raw = qs_packed.s0123;
    const uint4 qs1_raw = qs_packed.s4567;

    const uint32_t scale_bits0 = (qs0_raw.x & 0x00010001u) |
                                ((qs0_raw.y & 0x00010001u) << 2u) |
                                ((qs0_raw.z & 0x00010001u) << 4u) |
                                ((qs0_raw.w & 0x00010001u) << 6u);
    const uint32_t scale_bits1 = (qs1_raw.x & 0x00010001u) |
                                ((qs1_raw.y & 0x00010001u) << 2u) |
                                ((qs1_raw.z & 0x00010001u) << 4u) |
                                ((qs1_raw.w & 0x00010001u) << 6u);
    const uint16_t scale0 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits0, 0x00020001u));
    const uint16_t scale1 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits1, 0x00020001u));
    const uint32_t scale_repeated = as_uint((ushort2)(scale0, scale1) * (uint16_t)(0x0101));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint4 qs0_masked = qs0_raw & 0xfffefffeu;
    const uint4 qs1_masked = qs1_raw & 0xfffefffeu;
    const uint4 qs0 = qs0_masked ^ (qs0_masked >> 1u);
    const uint4 qs1 = qs1_masked ^ (qs1_masked >> 1u);
    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 2u) ? qs1 : qs0;
        const uint16_t shift = (slot & (uint16_t)(1)) << 2u;
        const bool is_hi_table = (bool)(((slot & 2u) ? scale1 : scale0) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq4_k(lut, qs.x >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.y >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.z >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.w >> shift, is_hi_table));
    }
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2;
    const uint16_t ib32 = subid << 1;
    const uint32_t qs_offset = block_byte_offset + (ib32 << 4);
    const bool swap_qs_halves = (bool)(row & (uint16_t)(2));
    const __global uint * qs_ptr = (const __global uint *) ((const __global uint8_t *) weights + qs_offset);
    const uint8 qs_packed = vload8(0, qs_ptr);
    const uint4 qs0_raw = swap_qs_halves ? qs_packed.s4567 : qs_packed.s0123;
    const uint4 qs1_raw = swap_qs_halves ? qs_packed.s0123 : qs_packed.s4567;

    const uint32_t scale_bits0 = (qs0_raw.x & 0x00010001u) |
                             ((qs0_raw.y & 0x00010001u) << 2) |
                             ((qs0_raw.z & 0x00010001u) << 4) |
                             ((qs0_raw.w & 0x00010001u) << 6);
    const uint32_t scale_bits1 = (qs1_raw.x & 0x00010001u) |
                             ((qs1_raw.y & 0x00010001u) << 2) |
                             ((qs1_raw.z & 0x00010001u) << 4) |
                             ((qs1_raw.w & 0x00010001u) << 6);
    const uint16_t scale0 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits0, 0x00020001u));
    const uint16_t scale1 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits1, 0x00020001u));
    const uint16_t scale0_repeated = scale0 * (uint16_t)(0x0101);
    const uint16_t scale1_repeated = scale1 * (uint16_t)(0x0101);
    const uint32_t scale_repeated = as_uint((ushort2)(scale0_repeated, scale1_repeated));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint4 qs0_masked = qs0_raw & 0xfffefffeu;
    const uint4 qs1_masked = qs1_raw & 0xfffefffeu;
    const uint4 qs0 = qs0_masked ^ (qs0_masked >> 1u);
    const uint4 qs1 = qs1_masked ^ (qs1_masked >> 1u);

    const uint16_t shift0 = (row & (uint16_t)(1)) << 2;
    const uint16_t shift1 = ((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2;
    const bool is_hi_table0 = (bool)(scale0 & (uint16_t)(1u));
    const bool is_hi_table1 = (bool)(scale0 & (uint16_t)(1u));
    const bool is_hi_table2 = (bool)(scale1 & (uint16_t)(1u));
    const bool is_hi_table3 = (bool)(scale1 & (uint16_t)(1u));

    qs_a[0] = (int4)(unpack_iq4_k(lut, qs0.x >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.y >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.z >> shift0, is_hi_table0),
                     unpack_iq4_k(lut, qs0.w >> shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq4_k(lut, qs0.x >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.y >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.z >> shift1, is_hi_table1),
                     unpack_iq4_k(lut, qs0.w >> shift1, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq4_k(lut, qs1.x >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.y >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.z >> shift0, is_hi_table2),
                     unpack_iq4_k(lut, qs1.w >> shift0, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq4_k(lut, qs1.x >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.y >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.z >> shift1, is_hi_table3),
                     unpack_iq4_k(lut, qs1.w >> shift1, is_hi_table3));
}
#define SG_A_SHAPE_32x2
#define SG_A_SCALE_SHIFTED
#endif

#if defined(DATA_A_IQ2_KL)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const uint16_t ib32 = subid << 1u;
    const bool is_high_half = (bool)(laneid & (uint16_t)(8));
    const uint32_t qs_offset = block_byte_offset + 6u + (ib32 << 3u);
    const uint32_t qh_offset = block_byte_offset + 70u + (is_high_half ? 8u : 0u);
    const uint4 qs_raw = u16_load_u32v4((const __global uint16_t *) ((const __global uint8_t *) weights + qs_offset));
    const uint2 qs0 = qs_raw.xy;
    const uint2 qs1 = qs_raw.zw;
    const uint2 qh_raw = u16_load_u32v2((const __global uint16_t *) ((const __global uint8_t *) weights + qh_offset));
    const uint2 qh_shared_x = share_per_simd8(qh_raw.x);
    const uint2 qh_shared_y = share_per_simd8(qh_raw.y);
    const uint2 qh0 = (uint2)(qh_shared_x.x, qh_shared_y.x);
    const uint2 qh1 = (uint2)(qh_shared_x.y, qh_shared_y.y);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t block = slot >> 1u;
        const uint2 qs = ((slot & 1u) ? qs1 : qs0) >> (block << 2u);
        const uint2 qh = ((slot & 1u) ? qh1 : qh0) >> (ib32 + block);
        const int2 values0 = unpack_iq2_kl(lut, qs.x, qh.x);
        const int2 values1 = unpack_iq2_kl(lut, qs.y, qh.y);
        qs_a[slot] = (int4)(values0, values1);
    }

    const uint32_t scale_offset = block_byte_offset + 2u + (ib32 & (uint16_t)(3));
    const uint16_t scale_l = iqks_load_u16(weights, scale_offset);
    const uint16_t scale_h = iqks_load_u16(weights, block_byte_offset) >> (ib32 << 1u);
    const uint16_t scale_shift = ib32 & (uint16_t)(4);
    const uint16_t scale_nibbles = (scale_l >> scale_shift) & (uint16_t)(0x0f0f);
    const uint32_t scale_lo = u4x4_to_u8x4(scale_nibbles * (uint16_t)(0x11));
    const uint16_t scale_h_repeated = ((scale_h & (uint16_t)(3)) * (uint16_t)(5)) |
                                      (((scale_h >> 2u) & (uint16_t)(3)) * (uint16_t)(0x50));
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h_repeated);
    *a_scales = as_char4(scale_lo | scale_hi);
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2u;
    const uint16_t ib32 = subid << 1u;
    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const bool is_high_half = (bool)(laneid & (uint16_t)(8));
    const uint32_t qs_offset = block_byte_offset + 6u + (ib32 << 3u);
    const uint32_t qh_offset = block_byte_offset + 70u + (is_high_half ? 8u : 0u);

    const uint4 qs_raw = u16_load_u32v4((const __global uint16_t *) ((const __global uint8_t *) weights + qs_offset));
    const uint2 qs0 = is_odd_row ? qs_raw.zw : qs_raw.xy;
    const uint2 qs1 = is_odd_row ? qs_raw.xy : qs_raw.zw;
    const uint2 qh_raw = u16_load_u32v2((const __global uint16_t *) ((const __global uint8_t *) weights + qh_offset));
    const uint2 qh_shared_x = share_per_simd8(qh_raw.x);
    const uint2 qh_shared_y = share_per_simd8(qh_raw.y);
    const uint2 qh_low = (uint2)(qh_shared_x.x, qh_shared_y.x);
    const uint2 qh_high = (uint2)(qh_shared_x.y, qh_shared_y.y);
    const uint2 qh0 = is_odd_row ? qh_high : qh_low;
    const uint2 qh1 = is_odd_row ? qh_low : qh_high;

    const bool is_high_block = (bool)(laneid & (uint16_t)(2));
    const uint16_t block0 = ib32 + (is_high_block ? (uint16_t)(1) : (uint16_t)(0));
    const uint16_t block1 = ib32 + (is_high_block ? (uint16_t)(0) : (uint16_t)(1));
    const uint16_t shift0 = is_high_block ? (uint16_t)(4) : (uint16_t)(0);
    const uint16_t shift1 = is_high_block ? (uint16_t)(0) : (uint16_t)(4);
    const int2 values00 = unpack_iq2_kl(lut, qs0.x >> shift0, qh0.x >> block0);
    const int2 values01 = unpack_iq2_kl(lut, qs0.y >> shift0, qh0.y >> block0);
    const int2 values10 = unpack_iq2_kl(lut, qs1.x >> shift0, qh1.x >> block0);
    const int2 values11 = unpack_iq2_kl(lut, qs1.y >> shift0, qh1.y >> block0);
    const int2 values20 = unpack_iq2_kl(lut, qs0.x >> shift1, qh0.x >> block1);
    const int2 values21 = unpack_iq2_kl(lut, qs0.y >> shift1, qh0.y >> block1);
    const int2 values30 = unpack_iq2_kl(lut, qs1.x >> shift1, qh1.x >> block1);
    const int2 values31 = unpack_iq2_kl(lut, qs1.y >> shift1, qh1.y >> block1);

    qs_a[0] = (int4)(values00.x, values00.y, values01.x, values01.y);
    qs_a[1] = (int4)(values10.x, values10.y, values11.x, values11.y);
    qs_a[2] = (int4)(values20.x, values20.y, values21.x, values21.y);
    qs_a[3] = (int4)(values30.x, values30.y, values31.x, values31.y);

    const uint32_t scale_offset = block_byte_offset + 2u + (ib32 & (uint16_t)(3));
    const uint16_t scale_l = iqks_load_u16(weights, scale_offset);
    const uint16_t scale_h = iqks_load_u16(weights, block_byte_offset) >> (ib32 << 1u);
    const uint16_t scale_shift = ib32 & (uint16_t)(4);
    const uint16_t scale_nibbles = (scale_l >> scale_shift) & (uint16_t)(0x0f0f);
    const uint32_t scale_lo = u4x4_to_u8x4(scale_nibbles * (uint16_t)(0x11));
    const uint16_t scale_h_repeated = ((scale_h & (uint16_t)(3)) * (uint16_t)(5)) |
                                      (((scale_h >> 2u) & (uint16_t)(3)) * (uint16_t)(0x50));
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h_repeated);
    const char4 scale_values = as_char4(scale_lo | scale_hi);
    *a_scales = (bool)(row & (uint16_t)(2)) ? scale_values.zwxy : scale_values;
}
#define SG_A_SHAPE_32x2
#define SG_A_SCALE_SHIFTED
#endif

#if defined(DATA_A_IQ5_KS)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4u);
    const uint32_t qh_offset = block_byte_offset + 136u;
    const __global uint * qs_ptr = (const __global uint *) ((const __global uint8_t *) weights + qs_offset);
    const uint8 qs_packed = vload8(0, qs_ptr);
    const uint4 qs0 = qs_packed.s0123;
    const uint4 qs1 = qs_packed.s4567;
    const __global uint * qh_ptr = (const __global uint *) ((const __global uint8_t *) weights + qh_offset);
    const uint8 qh_packed = share_per_simd4(vload2(0, &qh_ptr[subid * 2u]));
    const uint4 qh0 = qh_packed.s0123;
    const uint4 qh1 = qh_packed.s4567;
    const ushort2 scale_repeated = convert_ushort2(as_uchar2(iqks_load_u16(weights, block_byte_offset + ib32))) * (uint16_t)(0x0101);
    *a_scales = as_char4((as_uint(scale_repeated) & 0xfefefefeu) ^ 0x81818181u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t block = slot >> 1u;
        const uint4 qs = ((slot & 1u) ? qs1 : qs0) >> (block << 2u);
        const uint4 qh = (((slot & 1u) ? qh1 : qh0) >> ib32) << (4u - block);
        const bool is_high_table = (bool)(scale_repeated[block] & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq5_k(lut, qs.x, qh.x, is_high_table),
                            unpack_iq5_k(lut, qs.y, qh.y, is_high_table),
                            unpack_iq5_k(lut, qs.z, qh.z, is_high_table),
                            unpack_iq5_k(lut, qs.w, qh.w, is_high_table));
    }
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> (uint16_t)(2);
    const uint16_t ib32 = subid << (uint16_t)(1);
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4u);
    const uint32_t qh_offset = block_byte_offset + 136u;

    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const __global uint * qs_ptr = (const __global uint *) ((const __global uint8_t *) weights + qs_offset);
    const uint8 qs_packed = vload8(0, qs_ptr);
    const uint4 qs0 = is_odd_row ? qs_packed.s4567 : qs_packed.s0123;
    const uint4 qs1 = is_odd_row ? qs_packed.s0123 : qs_packed.s4567;
    const __global uint * qh_ptr = (const __global uint *) ((const __global uint8_t *) weights + qh_offset);
    const uint8 qh_packed = share_per_simd4(vload2(0, &qh_ptr[subid * 2u]));
    const uint4 qh0 = is_odd_row ? qh_packed.s4567 : qh_packed.s0123;
    const uint4 qh1 = is_odd_row ? qh_packed.s0123 : qh_packed.s4567;

    const bool is_high_first = (bool)(row & (uint16_t)(2));
    const uint4 qh_shifted0 = qh0 >> ib32;
    const uint4 qh_shifted1 = qh1 >> ib32;
    const uint16_t block0 = ib32 + ((row & (uint16_t)(2)) >> 1u);
    const uint16_t block1 = ib32 + (((row ^ (uint16_t)(2)) & (uint16_t)(2)) >> 1u);
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + ib32);
    const uchar2 scale_bytes = as_uchar2(scale_packed);
    const uint16_t scale_lo = (uint16_t)(scale_bytes.x) * (uint16_t)(0x0101);
    const uint16_t scale_hi = (uint16_t)(scale_bytes.y) * (uint16_t)(0x0101);
    const uint32_t scale_repeated = as_uint((ushort2)(scale_lo, scale_hi));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint16_t scale_table_bits = (scale_packed | (scale_packed >> 7u)) & (uint16_t)(3);
    const bool is_high_table0 = (bool)((scale_table_bits >> (block0 - ib32)) & (uint16_t)(1));
    const bool is_high_table1 = is_high_table0;
    const bool is_high_table2 = (bool)((scale_table_bits >> (block1 - ib32)) & (uint16_t)(1));
    const bool is_high_table3 = is_high_table2;

    qs_a[0] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs0.x >> 4u) : qs0.x, is_high_first ? (qh_shifted0.x << 3u) : (qh_shifted0.x << 4u), is_high_table0),
                     unpack_iq5_k(lut, is_high_first ? (qs0.y >> 4u) : qs0.y, is_high_first ? (qh_shifted0.y << 3u) : (qh_shifted0.y << 4u), is_high_table0),
                     unpack_iq5_k(lut, is_high_first ? (qs0.z >> 4u) : qs0.z, is_high_first ? (qh_shifted0.z << 3u) : (qh_shifted0.z << 4u), is_high_table0),
                     unpack_iq5_k(lut, is_high_first ? (qs0.w >> 4u) : qs0.w, is_high_first ? (qh_shifted0.w << 3u) : (qh_shifted0.w << 4u), is_high_table0));
    qs_a[1] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs1.x >> 4u) : qs1.x, is_high_first ? (qh_shifted1.x << 3u) : (qh_shifted1.x << 4u), is_high_table1),
                     unpack_iq5_k(lut, is_high_first ? (qs1.y >> 4u) : qs1.y, is_high_first ? (qh_shifted1.y << 3u) : (qh_shifted1.y << 4u), is_high_table1),
                     unpack_iq5_k(lut, is_high_first ? (qs1.z >> 4u) : qs1.z, is_high_first ? (qh_shifted1.z << 3u) : (qh_shifted1.z << 4u), is_high_table1),
                     unpack_iq5_k(lut, is_high_first ? (qs1.w >> 4u) : qs1.w, is_high_first ? (qh_shifted1.w << 3u) : (qh_shifted1.w << 4u), is_high_table1));
    qs_a[2] = (int4)(unpack_iq5_k(lut, is_high_first ? qs0.x : (qs0.x >> 4u), is_high_first ? (qh_shifted0.x << 4u) : (qh_shifted0.x << 3u), is_high_table2),
                     unpack_iq5_k(lut, is_high_first ? qs0.y : (qs0.y >> 4u), is_high_first ? (qh_shifted0.y << 4u) : (qh_shifted0.y << 3u), is_high_table2),
                     unpack_iq5_k(lut, is_high_first ? qs0.z : (qs0.z >> 4u), is_high_first ? (qh_shifted0.z << 4u) : (qh_shifted0.z << 3u), is_high_table2),
                     unpack_iq5_k(lut, is_high_first ? qs0.w : (qs0.w >> 4u), is_high_first ? (qh_shifted0.w << 4u) : (qh_shifted0.w << 3u), is_high_table2));
    qs_a[3] = (int4)(unpack_iq5_k(lut, is_high_first ? qs1.x : (qs1.x >> 4u), is_high_first ? (qh_shifted1.x << 4u) : (qh_shifted1.x << 3u), is_high_table3),
                     unpack_iq5_k(lut, is_high_first ? qs1.y : (qs1.y >> 4u), is_high_first ? (qh_shifted1.y << 4u) : (qh_shifted1.y << 3u), is_high_table3),
                     unpack_iq5_k(lut, is_high_first ? qs1.z : (qs1.z >> 4u), is_high_first ? (qh_shifted1.z << 4u) : (qh_shifted1.z << 3u), is_high_table3),
                     unpack_iq5_k(lut, is_high_first ? qs1.w : (qs1.w >> 4u), is_high_first ? (qh_shifted1.w << 4u) : (qh_shifted1.w << 3u), is_high_table3));
}
#define SG_A_SHAPE_32x2
#endif
#endif
