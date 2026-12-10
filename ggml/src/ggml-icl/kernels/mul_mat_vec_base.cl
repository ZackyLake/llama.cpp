#include "mul_mat_vec_iface.cl"

typedef struct {
    uint32_t ncols;
    uint32_t stride_a;
    uint32_t stride_b;
    uint32_t stride_d;

    uint32_t batch_stride_a;
    uint32_t batch_stride_b;
    uint32_t batch_stride_d;

    uint32_t fusion_flags;
    uint32_t scale_stride;
    uint32_t scale_expert_stride;

#ifdef MUL_MAT_ID
    uint32_t num_experts;
    uint32_t ne11;
    uint32_t expert_i1;
    uint32_t nbi1;
#else
    uint32_t ne11;
    uint32_t ne02;
    uint32_t ne12;
    uint32_t broadcast2;
    uint32_t broadcast3;
#endif
} sgrow_params;

typedef struct {
    const __global uint8_t * weights;
    const __global B_TYPEV4 * activations;
    __global D_TYPE * output;
    const __global D_TYPE * fuse0;
    const __global D_TYPE * fuse1;
#ifdef MUL_MAT_ID
    const __global int32_t * ids;
#endif
    sgrow_params params;
    uint32_t offset_a;
    uint32_t offset_b;
#ifdef MUL_MAT_ID
    uint32_t expert;
    bool skip_expert;
#endif
} sgrow_state;

#define p (state->params)
#define data_a ((const __global A_TYPE *) state->weights)
#ifdef A_TYPE_PACKED16
#define data_a_packed16 ((const __global A_TYPE_PACKED16 *) state->weights)
#endif
#ifdef A_TYPE_PACKED32
#define data_a_packed32 ((const __global A_TYPE_PACKED32 *) state->weights)
#endif
#define data_b (state->activations)
#define data_b_v4 data_b
#define data_d (state->output)
#define data_fuse0 (state->fuse0)
#define data_fuse1 (state->fuse1)
#ifdef MUL_MAT_ID
#define expert_id (state->expert)
#define expert_skip (state->skip_expert)
#endif

static inline void get_offsets(sgrow_state * state, uint32_t * a_offset, uint32_t * b_offset, uint32_t * d_offset) {
#ifdef MUL_MAT_ID
    const uint32_t expert_i0 = get_group_id(1);
    const int32_t expert = state->ids[expert_i0 + p.expert_i1 * p.nbi1];
    expert_skip = expert < 0 || (uint32_t) expert >= p.num_experts;
    expert_id   = expert_skip ? 0 : (uint32_t)(expert);
#else
    const uint32_t tiles_per_batch = p.ne11 / NUM_COLS;
    const uint32_t batch_idx = (uint32_t)get_group_id(1) / tiles_per_batch;
    const uint32_t column = ((uint32_t)get_group_id(1) % tiles_per_batch) * NUM_COLS;
    uint32_t batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint32_t i13 = batch_idx / p.ne12;
        const uint32_t i12 = batch_idx % p.ne12;

        const uint32_t i03 = i13 / p.broadcast3;
        const uint32_t i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }
#endif

    *a_offset =
#ifdef MUL_MAT_ID
            expert_id *
#else
            batch_idx_a *
#endif
#ifdef DATA_A_IQK_ROW
            p.batch_stride_a;
#else
            (p.batch_stride_a / QUANT_K);
#endif
    *b_offset =
#ifdef MUL_MAT_ID
            (expert_i0 % p.ne11) * p.stride_b + p.expert_i1 * p.batch_stride_b;
#else
            batch_idx * p.batch_stride_b + column * p.stride_b;
#endif
    *d_offset =
#ifdef MUL_MAT_ID
            expert_i0 * p.stride_d + p.expert_i1 * p.batch_stride_d;
#else
            batch_idx * p.batch_stride_d + column * p.stride_d;
#endif
}

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.scale_expert_stride + (row) * p.scale_stride) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id * p.scale_stride : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) * p.scale_stride : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= (FLOAT_TYPE)(data_fuse0[WEIGHT_SCALE_INDEX(row)]); \
    }