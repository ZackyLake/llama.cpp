#include "types.cl"

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1
#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2
#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4
#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE 0x10
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC 0x20
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D 0x40

#ifdef MUL_MAT_ID
#define SGROW_IDS_ARG , const __global int32_t * ids
#else
#define SGROW_IDS_ARG
#endif

#define SGROW_BUFFER_ARGS const __global uint8_t * weights, const __global B_TYPEV4 * activations, \
    __global D_TYPE * output, const __global D_TYPE * fuse0, const __global D_TYPE * fuse1 SGROW_IDS_ARG