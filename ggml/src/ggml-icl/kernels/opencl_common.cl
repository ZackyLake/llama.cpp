// These extensions do not require a pragma to enable them.
// #pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
// #pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
// #pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
// #pragma OPENCL EXTENSION cl_khr_subgroup_clustered_reduce : enable
// #pragma OPENCL EXTENSION cl_khr_extended_bit_ops : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef uchar uint8_t;
typedef ushort uint16_t;
typedef uint uint32_t;
typedef char int8_t;
typedef int int32_t;

#define OPENCL_UNROLL _Pragma("unroll")

#if defined(cl_khr_expect_assume) && defined(__has_builtin)
#if __has_builtin(__builtin_assume)
#define OPENCL_ASSUME(condition) __builtin_assume(condition)
#endif
#endif
#ifndef OPENCL_ASSUME
#define OPENCL_ASSUME(condition) ((void)0)
#endif

#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#elif defined(cl_intel_subgroups)
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define sub_group_shuffle intel_sub_group_shuffle
#define sub_group_shuffle_xor intel_sub_group_shuffle_xor
#define shuffle_xor_int4 intel_sub_group_shuffle_xor
#define shuffle_xor_uint2 intel_sub_group_shuffle_xor
#elif defined(cl_khr_subgroup_shuffle)
static inline int4 shuffle_xor_int4(int4 value, uint32_t mask) {
    return (int4)(sub_group_shuffle_xor(value.x, mask), sub_group_shuffle_xor(value.y, mask),
                  sub_group_shuffle_xor(value.z, mask), sub_group_shuffle_xor(value.w, mask));
}

static inline uint2 shuffle_xor_uint2(uint2 value, uint32_t mask) {
    return (uint2)(sub_group_shuffle_xor(value.x, mask), sub_group_shuffle_xor(value.y, mask));
}
#else
#error "ICL requires subgroup shuffle support"
#endif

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