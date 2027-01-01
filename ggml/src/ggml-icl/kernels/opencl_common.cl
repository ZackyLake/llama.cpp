#ifndef GGML_ICL_OPENCL_COMMON_CL
#define GGML_ICL_OPENCL_COMMON_CL

// These extensions do not require a pragma to enable them.
// #pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
// #pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
// #pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
// #pragma OPENCL EXTENSION cl_khr_subgroup_clustered_reduce : enable
// #pragma OPENCL EXTENSION cl_khr_extended_bit_ops : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef char int8_t;
typedef uchar uint8_t;
typedef short int16_t;
typedef ushort uint16_t;
typedef int int32_t;
typedef uint uint32_t;

#define FP_CONCAT_IMPL(left, right) left##right
#define FP_CONCAT(left, right) FP_CONCAT_IMPL(left, right)

#define GENERATE_ALL_VEC(generator) \
    generator(2) \
    generator(3) \
    generator(4) \
    generator(8) \
    generator(16)

#define FP_TYPE(type) FP_CONCAT(FP_TYPE_, type)
#define FP_TYPE_fp16 half
#define FP_TYPE_fp32 float
#define FP_TYPE_bf16 ushort

#define FP_LOAD_TYPE(type) FP_CONCAT(FP_LOAD_TYPE_, type)
#define FP_LOAD_TYPE_fp16 half
#define FP_LOAD_TYPE_fp32 float
#define FP_LOAD_TYPE_bf16 float

#define load_fp(input, index, type) FP_CONCAT(load_fp_, type)(input, index)
#define load_fp_fp16(input, index) ((input)[(index)])
#define load_fp_fp32(input, index) ((input)[(index)])
#define load_fp_bf16(input, index) icl_bf16_to_fp32((input)[(index)])

#define load_fpv8(input, index, type) FP_CONCAT(load_fpv8_, type)(input, index)
#define load_fpv8_fp16(input, index) vload8((index), (input))
#define load_fpv8_fp32(input, index) vload8((index), (input))
#define load_fpv8_bf16(input, index) icl_bf16_to_fp32(vload8((index), (input)))

#define load_fpv16(input, index, type) FP_CONCAT(load_fpv16_, type)(input, index)
#define load_fpv16_fp16(input, index) vload16((index), (input))
#define load_fpv16_fp32(input, index) vload16((index), (input))
#define load_fpv16_bf16(input, index) icl_bf16_to_fp32(vload16((index), (input)))

#define fp_to_float(value, type) FP_CONCAT(fp_to_float_, type)(value)
#define fp_to_float_fp16(value) convert_float(value)
#define fp_to_float_fp32(value) (value)
#define fp_to_float_bf16(value) (value)

#define fp_from_float(value, type) FP_CONCAT(fp_from_float_, type)(value)
#define fp_from_float_fp16(value) convert_half_rte(value)
#define fp_from_float_fp32(value) (value)
#define fp_from_float_bf16(value) (value)

#define fpv8_from_float(value, type) FP_CONCAT(fpv8_from_float_, type)(value)
#define fpv8_from_float_fp16(value) convert_half8_rte(value)
#define fpv8_from_float_fp32(value) (value)
#define fpv8_from_float_bf16(value) (value)

static inline __attribute__((overloadable)) ushort icl_fp32_to_bf16(float value) {
#ifdef cl_intel_bfloat16_conversions
    return intel_convert_bfloat16_as_ushort(value);
#else
    const uint bits = as_uint(value);
    return (ushort) ((bits & 0x7fffffffu) > 0x7f800000u ? (bits >> 16u) | 0x0040u :
                     (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
#endif
}

static inline __attribute__((overloadable)) float icl_bf16_to_fp32(ushort value) {
#ifdef cl_intel_bfloat16_conversions
    return intel_convert_as_bfloat16_float(value);
#else
    return as_float((uint) value << 16u);
#endif
}

#ifdef cl_intel_bfloat16_conversions
# define DEFINE_BF16_CONVERSIONS_VEC(width) \
static inline __attribute__((overloadable)) ushort##width icl_fp32_to_bf16(float##width values) { \
    return intel_convert_bfloat16##width##_as_ushort##width(values); \
} \
static inline __attribute__((overloadable)) float##width icl_bf16_to_fp32(ushort##width values) { \
    return intel_convert_as_bfloat16##width##_float##width(values); \
}
#else
# define DEFINE_BF16_CONVERSIONS_VEC(width) \
static inline __attribute__((overloadable)) ushort##width icl_fp32_to_bf16(float##width values) { \
    ushort##width result; \
    for (uint element = 0; element < width; ++element) { \
        result[element] = icl_fp32_to_bf16(values[element]); \
    } \
    return result; \
} \
static inline __attribute__((overloadable)) float##width icl_bf16_to_fp32(ushort##width values) { \
    return as_float##width(convert_uint##width(values) << 16u); \
}
#endif

GENERATE_ALL_VEC(DEFINE_BF16_CONVERSIONS_VEC)
#undef DEFINE_BF16_CONVERSIONS_VEC

#define store_fp(output, index, value, type) FP_CONCAT(store_fp_, type)(output, index, value)
#define store_fp_fp16(output, index, value) ((output)[(index)] = (value))
#define store_fp_fp32(output, index, value) ((output)[(index)] = (value))
#define store_fp_bf16(output, index, value) ((output)[(index)] = icl_fp32_to_bf16(value))

#define store_fpv8(output, index, value, type) FP_CONCAT(store_fpv8_, type)(output, index, value)
#define store_fpv8_fp16(output, index, value) vstore8((value), (index), (output))
#define store_fpv8_fp32(output, index, value) vstore8((value), (index), (output))
#define store_fpv8_bf16(output, index, value) vstore8(icl_fp32_to_bf16(value), (index), (output))

#define INTEL_PACK_IP_VERSION(architecture, release, reserved, revision) \
    (((revision) & 0x3fu) | (((reserved) & 0xffu) << 6u) | (((release) & 0xffu) << 14u) | (((architecture) & 0x3ffu) << 22u))

#if defined(INTEL_IP_VERSION) && INTEL_IP_VERSION >= INTEL_PACK_IP_VERSION(12, 55, 0, 0)
# define USE_LSC 1
#endif
#ifndef USE_LSC
# define USE_LSC 0
#endif

#define OPENCL_UNROLL _Pragma("unroll")

#if defined(cl_khr_expect_assume) && defined(__has_builtin)
# if __has_builtin(__builtin_assume)
#   define OPENCL_ASSUME(condition) __builtin_assume(condition)
# endif
#endif
#ifndef OPENCL_ASSUME
# define OPENCL_ASSUME(condition) ((void)0)
#endif

#ifdef cl_khr_subgroups
# pragma OPENCL EXTENSION cl_khr_subgroups : enable
#elif defined(cl_intel_subgroups)
# pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#ifdef cl_intel_subgroups
# pragma OPENCL EXTENSION cl_intel_subgroups : enable
# define sub_group_shuffle intel_sub_group_shuffle
# define sub_group_shuffle_xor intel_sub_group_shuffle_xor
# define shuffle_xor_int4 intel_sub_group_shuffle_xor
# define shuffle_xor_uint2 intel_sub_group_shuffle_xor
#elif defined(cl_khr_subgroup_shuffle)
static inline int4 shuffle_xor_int4(int4 value, uint32_t mask) {
    return (int4)(sub_group_shuffle_xor(value.x, mask), sub_group_shuffle_xor(value.y, mask),
                  sub_group_shuffle_xor(value.z, mask), sub_group_shuffle_xor(value.w, mask));
}

static inline uint2 shuffle_xor_uint2(uint2 value, uint32_t mask) {
    return (uint2)(sub_group_shuffle_xor(value.x, mask), sub_group_shuffle_xor(value.y, mask));
}
#else
# error "ICL requires subgroup shuffle support"
#endif


#if defined(INTEL_IP_VERSION)
# define PREPARE_MAD_COMBINE() \
        ".decl shr_value v_type=G type=ud num_elts=1\n" \
        ".decl bit_value v_type=G type=ud num_elts=1\n" \
        "shr (M1_NM, 1) shr_value(0,0)<1> 0xFFFFFFFF:ud V3(0,0)<0;1,0>\n" \
        "and (M1_NM, 1) bit_value(0,0)<1> shr_value(0,0)<0;1,0> 0x1:ud\n"
# if USE_LSC
#   define PREPARE_MAD_SHL16() \
        ".decl shl16 v_type=G type=ud num_elts=1 align=dword\n" \
        "shl (M1_NM, 1) shl16(0,0)<1> bit_value(0,0)<0;1,0> 0x10:ud\n"
#   define MAD_SHL16_ARG "shl16(0,0)<0;1,0>"
# else // WA for missing swap fix in mad, see https://github.com/intel/intel-graphics-compiler/commit/75b46bbc7d53989a9cdf98ab6a04e55524806981
#   define PREPARE_MAD_SHL16() \
        ".decl shl16 v_type=G type=ud num_elts=16 align=GRF\n" \
        "shl (M1, 16) shl16(0,0)<1> bit_value(0,0)<0;1,0> 0x10:ud\n"
#   define MAD_SHL16_ARG "shl16(0,0)<1;1,0>"
# endif
#endif

static inline uint32_t pack_u16v2(uint16_t low, uint16_t high) {
#if defined(INTEL_IP_VERSION)
    uint32_t result;

    __asm__("{\n"
        PREPARE_MAD_COMBINE()
        PREPARE_MAD_SHL16()
        "mad (M1, 16) %0(0,0)<1> %2(0,0)<1;1,0> " MAD_SHL16_ARG " %1(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(result)
        : "rw"(low), "rw"(high));

    return result;
#else
    return as_uint((ushort2)(low, high));
#endif
}

#if defined(INTEL_IP_VERSION)

// Requires SIMD16 and 32B GRF. Reads up to 20 bytes from ptr rounded down to 4 bytes.
static inline uint4 u16_load_u32v4_extra(const __global uint16_t * ptr) {
    const __global uint32_t * aligned = (const __global uint32_t *) ((uintptr_t) ptr & ~(uintptr_t) 3);
    uint4 data4 = vload4(0, aligned);
    const uint32_t tail = aligned[4];
    const uint16_t ptrtail = (uint16_t) (uintptr_t) ptr;
    __asm__("{\n"
        ".decl mis v_type=G type=uw num_elts=16 align=GRF\n"
        ".decl P_mis v_type=P num_elts=16\n"
        "and (M1, 16) mis(0,0)<1> %2(0,0)<1;1,0> 0x2:uw\n"
        "cmp.ne (M1, 16) P_mis mis(0,0)<1;1,0> 0x0:uw\n"
    #if 1
        ".decl data_ud v_type=G type=ud num_elts=64 align=GRF alias=<%0, 0>\n"
        ".decl data_uw v_type=G type=uw num_elts=128 align=GRF alias=<%0, 0>\n"
        ".decl tail_uw v_type=G type=uw num_elts=32 align=GRF alias=<%1, 0>\n"
        PREPARE_MAD_COMBINE()
        PREPARE_MAD_SHL16()
        "(P_mis) mad (M1, 16) data_ud(0,0)<1> data_uw(2,0)<2;1,0> " MAD_SHL16_ARG " data_uw(0,1)<2;1,0>\n"
        "(P_mis) mad (M1, 16) data_ud(2,0)<1> data_uw(4,0)<2;1,0> " MAD_SHL16_ARG " data_uw(2,1)<2;1,0>\n"
        "(P_mis) mad (M1, 16) data_ud(4,0)<1> data_uw(6,0)<2;1,0> " MAD_SHL16_ARG " data_uw(4,1)<2;1,0>\n"
        "(P_mis) mad (M1, 16) data_ud(6,0)<1> tail_uw(0,0)<2;1,0> " MAD_SHL16_ARG " data_uw(6,1)<2;1,0>\n"
    #else
        ".decl data_hf v_type=G type=hf num_elts=128 align=GRF alias=<%0, 0>\n"
        ".decl tail_hf v_type=G type=hf num_elts=32 align=GRF alias=<%1, 0>\n"
        "(P_mis) mov (M1, 16) data_hf(0,0)<2> data_hf(0,1)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(0,1)<2> data_hf(2,0)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(2,0)<2> data_hf(2,1)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(2,1)<2> data_hf(4,0)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(4,0)<2> data_hf(4,1)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(4,1)<2> data_hf(6,0)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(6,0)<2> data_hf(6,1)<2;1,0>\n"
        "(P_mis) mov (M1, 16) data_hf(6,1)<2> tail_hf(0,0)<2;1,0>\n"
    #endif
        "}\n"
        : "+rw"(data4)
        : "rw"(tail), "rw"(ptrtail));
    return data4;
}

// Broadcast value from lane index (0-3) of the caller's quad.
# define DEFINE_QUAD_BROADCAST(TYPE) \
static inline __attribute__((overloadable)) TYPE quad_broadcast(TYPE value, uint32_t index) { \
    TYPE result; \
    switch (index) { \
        case 0u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 0)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        case 1u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 1)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        case 2u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 2)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        case 3u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 3)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        default: \
            return (TYPE)0; \
    } \
    return result; \
}

DEFINE_QUAD_BROADCAST(int16_t)
DEFINE_QUAD_BROADCAST(uint16_t)
DEFINE_QUAD_BROADCAST(int)
DEFINE_QUAD_BROADCAST(uint)
DEFINE_QUAD_BROADCAST(half)
DEFINE_QUAD_BROADCAST(float)
#undef DEFINE_QUAD_BROADCAST

#else

static inline int quad_broadcast(int value, uint32_t index) {
    const uint32_t quad_base = (uint32_t)(get_sub_group_local_id()) & ~3u;
    return sub_group_shuffle(value, quad_base | index);
}

#endif


static inline uint4 u16_load_u32v4(const __global uint16_t * ptr) {
#if defined(INTEL_IP_VERSION)
# if 1
    return u16_load_u32v4_extra(ptr);
# elif USE_LSC
    float4 ret;
    __asm__("{\n"
        ".decl ld_lo v_type=G type=uq num_elts=16 align=GRF\n"
        ".decl ld_hi v_type=G type=uq num_elts=16 align=GRF\n"
        ".decl ld_lo_f v_type=G type=f num_elts=32 align=GRF alias=<ld_lo, 0>\n"
        ".decl ld_hi_f v_type=G type=f num_elts=32 align=GRF alias=<ld_hi, 0>\n"
        "lsc_load.ugm (M1, 16) ld_lo:d64 flat[%4.0]:a64\n"
        "lsc_load.ugm (M1, 16) ld_hi:d64 flat[%4.0+0x8]:a64\n"
        "mov (M1, 16) %0(0,0)<1> ld_lo_f(0,0)<2;1,0>\n"
        "mov (M1, 16) %1(0,0)<1> ld_lo_f(0,1)<2;1,0>\n"
        "mov (M1, 16) %2(0,0)<1> ld_hi_f(0,0)<2;1,0>\n"
        "mov (M1, 16) %3(0,0)<1> ld_hi_f(0,1)<2;1,0>\n"
        "}\n"
        : "=rw"(ret.x), "=rw"(ret.y), "=rw"(ret.z), "=rw"(ret.w)
        : "rw"((ulong) ptr));
    return as_uint4(ret);
# else
    const __global uint8_t * bytes = (const __global uint8_t *) ptr;
    return (uint4)(as_uint(vload4(0, bytes)),
                   as_uint(vload4(1, bytes)),
                   as_uint(vload4(2, bytes)),
                   as_uint(vload4(3, bytes)));
# endif
#else
    return (uint4)(as_uint((ushort2)(ptr[0], ptr[1])),
                   as_uint((ushort2)(ptr[2], ptr[3])),
                   as_uint((ushort2)(ptr[4], ptr[5])),
                   as_uint((ushort2)(ptr[6], ptr[7])));
#endif
}

static inline uint2 u16_load_u32v2(const __global uint16_t * ptr) {
#if defined(INTEL_IP_VERSION)
# if USE_LSC
    float2 ret;
    __asm__("{\n"
        ".decl ld_q v_type=G type=uq num_elts=16 align=GRF\n"
        ".decl ld_f v_type=G type=f num_elts=32 align=GRF alias=<ld_q, 0>\n"
        "lsc_load.ugm (M1, 16) ld_q:d64 flat[%2.0]:a64\n"
        "mov (M1, 16) %0(0,0)<1> ld_f(0,0)<2;1,0>\n"
        "mov (M1, 16) %1(0,0)<1> ld_f(0,1)<2;1,0>\n"
        "}\n"
        : "=rw"(ret.x), "=rw"(ret.y)
        : "rw"((ulong) ptr));
    return as_uint2(ret);
# else
    const __global uint8_t * bytes = (const __global uint8_t *) ptr;
    return (uint2)(as_uint(vload4(0, bytes)), as_uint(vload4(1, bytes)));
# endif
#else
    return (uint2)(as_uint((ushort2)(ptr[0], ptr[1])), as_uint((ushort2)(ptr[2], ptr[3])));
#endif
}

static inline uint32_t u16_load_u32(const __global uint16_t * ptr) {
    return as_uint(vload4(0, ((const __global uint8_t *) ptr)));
}

static inline ushort2 u16_load_u16v2(const __global uint16_t * ptr) {
    const uint32_t value = u16_load_u32(ptr);
#if defined(INTEL_IP_VERSION)
    ushort2 ret;
    __asm__("{\n"
        ".decl value_uw v_type=G type=uw num_elts=32 align=GRF alias=<%2, 0>\n"
        "mov (M1, 16) %0(0,0)<1> value_uw(0,0)<2;1,0>\n"
        "mov (M1, 16) %1(0,0)<1> value_uw(0,1)<2;1,0>\n"
        "}\n"
        : "=rw"(ret.x), "=rw"(ret.y)
        : "rw"(value));
    return ret;
#else
    return as_ushort2(value);
#endif
}

static inline uint2 share_per_simd8(uint32_t value) {
#if defined(INTEL_IP_VERSION)
    uint2 shared;
    // alias by byte offset: (1,0) depends on the GRF size
    __asm__("{\n"
            ".decl value_hi v_type=G type=ud num_elts=8 align=dword alias=<%2, 32>\n"
            "mov (M1, 16) %0(0,0)<1> %2(0,0)<0;8,1>\n"
            "mov (M1, 16) %1(0,0)<1> value_hi(0,0)<0;8,1>\n"
            "}\n"
            : "=rw"(shared.x), "=rw"(shared.y)
            : "rw"(value));
    return shared;
#else
    const uint32_t value_xor = sub_group_shuffle_xor(value, 8u);
    const bool is_high_half = (get_sub_group_local_id() & 8u) != 0u;
    return (uint2)(is_high_half ? value_xor : value,
                   is_high_half ? value : value_xor);
#endif
}

static inline void mix_share_per_simd8(uint32_t value, ushort2 * x, uint * y) {
#if defined(INTEL_IP_VERSION)
    ushort x0, x1;
    uint y0;
    __asm__("{\n"
        ".decl value_lo_uw v_type=G type=uw num_elts=16 align=GRF alias=<%3, 0>\n"
        ".decl value_ud v_type=G type=ud num_elts=16 align=GRF alias=<%3, 0>\n"
        "mov (M1, 16) %0(0,0)<1> value_lo_uw(0,0)<0;8,2>\n"
        "mov (M1, 16) %1(0,0)<1> value_lo_uw(0,1)<0;8,2>\n"
        "mov (M1, 16) %2(0,0)<1> value_ud(0,8)<0;8,1>\n"
        "}\n"
        : "=rw"(x0), "=rw"(x1), "=rw"(y0)
        : "rw"(value));
    *x = (ushort2)(x0, x1);
    *y = y0;
#else
    const uint2 shared = share_per_simd8(value);
    *x = as_ushort2(shared.x);
    *y = shared.y;
#endif
}


// SIMD16. Lanes {r, r+4, r+8, r+12} each give 2 uint; all 4 get the 8 uint in order.
static inline __attribute__((overloadable)) uint8 share_per_simd4(uint2 value) {
#if defined(INTEL_IP_VERSION)
    uint8 shared;
    __asm__("{\n"
            ".decl x_hi v_type=G type=ud num_elts=8 align=dword alias=<%8, 32>\n"
            ".decl y_hi v_type=G type=ud num_elts=8 align=dword alias=<%9, 32>\n"
            "mov (M1, 16) %0(0,0)<1> %8(0,0)<0;4,1>\n"
            "mov (M1, 16) %1(0,0)<1> %9(0,0)<0;4,1>\n"
            "mov (M1, 16) %2(0,0)<1> %8(0,4)<0;4,1>\n"
            "mov (M1, 16) %3(0,0)<1> %9(0,4)<0;4,1>\n"
            "mov (M1, 16) %4(0,0)<1> x_hi(0,0)<0;4,1>\n"
            "mov (M1, 16) %5(0,0)<1> y_hi(0,0)<0;4,1>\n"
            "mov (M1, 16) %6(0,0)<1> x_hi(0,4)<0;4,1>\n"
            "mov (M1, 16) %7(0,0)<1> y_hi(0,4)<0;4,1>\n"
            "}\n"
            : "=rw"(shared.s0), "=rw"(shared.s1), "=rw"(shared.s2), "=rw"(shared.s3),
              "=rw"(shared.s4), "=rw"(shared.s5), "=rw"(shared.s6), "=rw"(shared.s7)
            : "rw"(value.x), "rw"(value.y));
    return shared;
#else
    const uint32_t row = (uint32_t)(get_sub_group_local_id()) & 3u;
    return (uint8)(sub_group_shuffle(value.x, row), sub_group_shuffle(value.y, row),
                   sub_group_shuffle(value.x, row + 4u), sub_group_shuffle(value.y, row + 4u),
                   sub_group_shuffle(value.x, row + 8u), sub_group_shuffle(value.y, row + 8u),
                   sub_group_shuffle(value.x, row + 12u), sub_group_shuffle(value.y, row + 12u));
#endif
}


// SIMD16. Lanes {r, r+4, r+8, r+12} each give 1 uint; all 4 get the 4 uint in order.
static inline __attribute__((overloadable)) uint4 share_per_simd4(uint value) {
#if defined(INTEL_IP_VERSION)
    uint4 shared;
    __asm__("{\n"
            ".decl value_ud v_type=G type=ud num_elts=16 align=GRF alias=<%4, 0>\n"
            "mov (M1, 16) %0(0,0)<1> value_ud(0,0)<0;4,1>\n"
            "mov (M1, 16) %1(0,0)<1> value_ud(0,4)<0;4,1>\n"
            "mov (M1, 16) %2(0,0)<1> value_ud(0,8)<0;4,1>\n"
            "mov (M1, 16) %3(0,0)<1> value_ud(0,12)<0;4,1>\n"
            "}\n"
            : "=rw"(shared.x), "=rw"(shared.y), "=rw"(shared.z), "=rw"(shared.w)
            : "rw"(value));
    return shared;
#else
    const uint32_t row = (uint32_t)(get_sub_group_local_id()) & 3u;
    return (uint4)(sub_group_shuffle(value, row), sub_group_shuffle(value, row + 4u),
                   sub_group_shuffle(value, row + 8u), sub_group_shuffle(value, row + 12u));
#endif
}

static inline void mix_share_w3d4_per_simd4(uint32_t value, ushort3 * xy, uint2 * zw) {
#if defined(INTEL_IP_VERSION)
    ushort x1, y0, y1;
    uint z, w;
    __asm__("{\n"
        ".decl value_lo_uw v_type=G type=uw num_elts=16 align=GRF alias=<%5, 0>\n"
        ".decl value_ud v_type=G type=ud num_elts=16 align=GRF alias=<%5, 0>\n"
        "mov (M1, 16) %0(0,0)<1> value_lo_uw(0,1)<0;4,2>\n"
        "mov (M1, 16) %1(0,0)<1> value_lo_uw(0,8)<0;4,2>\n"
        "mov (M1, 16) %2(0,0)<1> value_lo_uw(0,9)<0;4,2>\n"
        "mov (M1, 16) %3(0,0)<1> value_ud(0,8)<0;4,1>\n"
        "mov (M1, 16) %4(0,0)<1> value_ud(0,12)<0;4,1>\n"
        "}\n"
        : "=rw"(x1), "=rw"(y0), "=rw"(y1), "=rw"(z), "=rw"(w)
        : "rw"(value));
    *xy = (ushort3)(x1, y0, y1);
    *zw = (uint2)(z, w);
#else
    const uint4 shared = share_per_simd4(value);
    *xy = ushort3(as_ushort2(shared.x).y, as_ushort2(shared.y));
    *zw = shared.zw;
#endif
}

static inline ushort3 u16_shareload_per_simd8_u16v3(const __global uint16_t * ptr) {
    const bool is_high_half = (get_sub_group_local_id() & 8u) != 0u;
    const uint32_t value = u16_load_u32(ptr + (is_high_half ? 1 : 0));
#if defined(INTEL_IP_VERSION)
    ushort3 ret;
    __asm__("{\n"
        ".decl value_lo_uw v_type=G type=uw num_elts=16 align=GRF alias=<%3, 0>\n"
        ".decl value_hi_uw v_type=G type=uw num_elts=16 align=dword alias=<%3, 32>\n"
        "mov (M1, 16) %0(0,0)<1> value_lo_uw(0,0)<0;8,2>\n"
        "mov (M1, 16) %1(0,0)<1> value_lo_uw(0,1)<0;8,2>\n"
        "mov (M1, 16) %2(0,0)<1> value_hi_uw(0,1)<0;8,2>\n"
        "}\n"
        : "=rw"(ret.x), "=rw"(ret.y), "=rw"(ret.z)
        : "rw"(value));
    return ret;
#else
    const uint32_t lane = (uint32_t)(get_sub_group_local_id()) & 7u;
    const ushort2 a = as_ushort2(sub_group_shuffle(value, lane));
    const ushort2 b = as_ushort2(sub_group_shuffle(value, lane + 8u));
    return (ushort3)(a.x, a.y, b.y);
#endif
}

static inline ushort4 u16_shareload_per_simd8_u16v4(const __global uint16_t * ptr) {
    const bool is_high_half = (get_sub_group_local_id() & 8u) != 0u;
    const uint32_t value = u16_load_u32(ptr + (is_high_half ? 2 : 0));
#if defined(INTEL_IP_VERSION)
    ushort4 ret;
    __asm__("{\n"
        ".decl value_lo_uw v_type=G type=uw num_elts=16 align=GRF alias=<%4, 0>\n"
        ".decl value_hi_uw v_type=G type=uw num_elts=16 align=dword alias=<%4, 32>\n"
        "mov (M1, 16) %0(0,0)<1> value_lo_uw(0,0)<0;8,2>\n"
        "mov (M1, 16) %1(0,0)<1> value_lo_uw(0,1)<0;8,2>\n"
        "mov (M1, 16) %2(0,0)<1> value_hi_uw(0,0)<0;8,2>\n"
        "mov (M1, 16) %3(0,0)<1> value_hi_uw(0,1)<0;8,2>\n"
        "}\n"
        : "=rw"(ret.x), "=rw"(ret.y), "=rw"(ret.z), "=rw"(ret.w)
        : "rw"(value));
    return ret;
#else
    const uint32_t lane = (uint32_t)(get_sub_group_local_id()) & 7u;
    const ushort2 a = as_ushort2(sub_group_shuffle(value, lane));
    const ushort2 b = as_ushort2(sub_group_shuffle(value, lane + 8u));
    return (ushort4)(a, b);
#endif
}


static inline uint32_t bitfieldExtract(uint32_t bits, uint32_t offset, uint32_t count) {
#ifdef cl_khr_extended_bit_ops
    return bitfield_extract_unsigned(bits, offset, count);
#else
    return (bits >> offset) & ((1u << count) - 1u);
#endif
}

static inline float clustered_add4(float value) {
#ifdef cl_khr_subgroup_clustered_reduce
    return sub_group_clustered_reduce_add(value, 4u);
#else
    value += sub_group_shuffle_xor(value, 1u);
    return value + sub_group_shuffle_xor(value, 2u);
#endif
}


#endif // GGML_ICL_OPENCL_COMMON_CL