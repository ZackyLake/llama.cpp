#include "ggml-icl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#include <OpenCL/cl_ext.h>
#else
#include <CL/cl.h>
#include <CL/cl_ext.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

const std::map<std::string_view, std::string_view, std::less<>> & get_kernels();

static std::string_view get_kernel_file(std::string_view name) {
    const auto & kernels = get_kernels();
    const auto kernel = kernels.find(name);
    if (kernel == kernels.end()) {
        throw std::out_of_range("ICL: kernel file not found: " + std::string(name));
    }
    return kernel->second;
}

static const char * ggml_icl_matmul_define(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_K:   return "DATA_A_IQ2_K";
        case GGML_TYPE_IQ3_K:   return "DATA_A_IQ3_K";
        case GGML_TYPE_IQ4_K:   return "DATA_A_IQ4_K";
        case GGML_TYPE_IQ5_K:   return "DATA_A_IQ5_K";
        case GGML_TYPE_IQ6_K:   return "DATA_A_IQ6_K";
        case GGML_TYPE_IQ2_KS:  return "DATA_A_IQ2_KS";
        case GGML_TYPE_IQ2_KL:  return "DATA_A_IQ2_KL";
        case GGML_TYPE_IQ3_KS:  return "DATA_A_IQ3_KS";
        case GGML_TYPE_IQ4_KS:  return "DATA_A_IQ4_KS";
        case GGML_TYPE_IQ4_KSS: return "DATA_A_IQ4_KSS";
        case GGML_TYPE_IQ5_KS:  return "DATA_A_IQ5_KS";
        case GGML_TYPE_IQ1_KT:  return "DATA_A_IQ1_KT";
        case GGML_TYPE_IQ2_KT:  return "DATA_A_IQ2_KT";
        case GGML_TYPE_IQ3_KT:  return "DATA_A_IQ3_KT";
        case GGML_TYPE_IQ4_KT:  return "DATA_A_IQ4_KT";
        default: return nullptr;
    }
}

using ggml_icl_program = std::unique_ptr<std::remove_pointer_t<cl_program>, decltype(&clReleaseProgram)>;
using ggml_icl_kernel = std::unique_ptr<std::remove_pointer_t<cl_kernel>, decltype(&clReleaseKernel)>;
using ggml_icl_mem = std::unique_ptr<std::remove_pointer_t<cl_mem>, decltype(&clReleaseMemObject)>;
using ggml_icl_context_handle = std::shared_ptr<std::remove_pointer_t<cl_context>>;
using ggml_icl_queue_handle = std::unique_ptr<std::remove_pointer_t<cl_command_queue>, decltype(&clReleaseCommandQueue)>;

static void ggml_icl_check(cl_int status, const char * operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

static std::string ggml_icl_build_log(cl_program program, cl_device_id device) {
    size_t size = 0;
    if (!program || clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size) != CL_SUCCESS || size <= 1) {
        return {};
    }
    std::string log(size, '\0');
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n' || log.back() == '\r')) {
        log.pop_back();
    }
    return log;
}

static void ggml_icl_log_kernel_info(cl_kernel kernel, cl_device_id device) {
    const auto memory_size = [&](cl_kernel_work_group_info param) -> std::string {
        cl_ulong size = 0;
        if (clGetKernelWorkGroupInfo(kernel, device, param, sizeof(size), &size, nullptr) == CL_SUCCESS) {
            return std::to_string(size) + " B";
        }
        return "unavailable";
    };
    const auto local = memory_size(CL_KERNEL_LOCAL_MEM_SIZE);
    const auto private_mem = memory_size(CL_KERNEL_PRIVATE_MEM_SIZE);
#ifdef CL_KERNEL_SPILL_MEM_SIZE_INTEL
    const auto spill = memory_size(CL_KERNEL_SPILL_MEM_SIZE_INTEL);
#else
    const std::string spill = "unavailable";
#endif
    GGML_LOG_INFO("ICL: kernel memory: local=%s, private/work-item=%s, Intel spill/work-item=%s\n",
                  local.c_str(), private_mem.c_str(), spill.c_str());
}

struct ggml_icl_context {
    ggml_icl_context_handle context;
    ggml_icl_queue_handle queue { nullptr, clReleaseCommandQueue };
    cl_device_id device = nullptr;
    ggml_backend_dev_t backend_device = nullptr;
    bool svm_fine_grain_system = false;
    bool profile_sgrow = false;
    size_t sgrow_dispatches = 0;
    std::mutex mutex;
    std::map<std::pair<std::string, std::string>, ggml_icl_program> programs;

    ggml_icl_program make_source(std::string_view source) const {
        const char * text = source.data();
        const size_t size = source.size();
        cl_int status = CL_SUCCESS;
        ggml_icl_program program { clCreateProgramWithSource(context.get(), 1, &text, &size, &status), clReleaseProgram };
        if (status != CL_SUCCESS || !program) {
            throw std::runtime_error("clCreateProgramWithSource failed: " + std::to_string(status));
        }
        return program;
    }

    cl_program get_program(const std::string & file, const std::string & options, bool & compiled) {
        const auto key = std::make_pair(file, options);
        const auto cached = programs.find(key);
        compiled = cached == programs.end();
        if (!compiled) {
            return cached->second.get();
        }

        const auto source = make_source(get_kernel_file(file));
        std::vector<ggml_icl_program> headers;
        std::vector<cl_program> header_ids;
        std::vector<const char *> header_names;
        for (const auto & entry : get_kernels()) {
            if (entry.first != file) {
                headers.push_back(make_source(entry.second));
                header_ids.push_back(headers.back().get());
                header_names.push_back(entry.first.data());
            }
        }

        cl_program object = source.get();
        cl_int status = clCompileProgram(object, 1, &device, options.c_str(), (cl_uint) headers.size(),
                header_ids.empty() ? nullptr : header_ids.data(), header_names.empty() ? nullptr : header_names.data(), nullptr, nullptr);
        const auto compile_log = ggml_icl_build_log(object, device);
        if (status != CL_SUCCESS) {
            throw std::runtime_error("clCompileProgram failed: " + std::to_string(status) + "\n" + compile_log);
        }

        ggml_icl_program linked {
            clLinkProgram(context.get(), 1, &device, nullptr, 1, &object, nullptr, nullptr, &status), clReleaseProgram,
        };
        const auto link_log = ggml_icl_build_log(linked.get(), device);
        if (status != CL_SUCCESS || !linked) {
            throw std::runtime_error("clLinkProgram failed: " + std::to_string(status) + "\n" + link_log);
        }
        GGML_LOG_INFO("ICL: compiled %s (%s)\n", file.c_str(), options.c_str());
        if (!compile_log.empty()) {
            GGML_LOG_INFO("ICL: compiler log:\n%s\n", compile_log.c_str());
        }
        if (!link_log.empty()) {
            GGML_LOG_INFO("ICL: linker log:\n%s\n", link_log.c_str());
        }
        return programs.emplace(key, std::move(linked)).first->second.get();
    }
};

static bool ggml_icl_matmul_supported(const ggml_tensor * op) {
    if (!op || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }

    const ggml_tensor * weights = op->src[0];
    const ggml_tensor * input = op->src[1];
    if (!weights || !input || !ggml_icl_matmul_define(weights->type) ||
            input->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            ggml_is_empty(weights) || ggml_is_empty(input) || ggml_is_empty(op) ||
            !ggml_is_contiguous(weights) || input->nb[0] != sizeof(float) || !ggml_is_contiguous(op) ||
            weights->ne[0] != input->ne[0] || op->ne[0] != weights->ne[1]) {
        return false;
    }

    const auto * traits = ggml_get_type_traits(weights->type);
    constexpr int64_t index_limit = std::numeric_limits<cl_uint>::max() - 1024;
    if (weights->ne[0] % traits->blck_size != 0 || weights->ne[1] % 4 != 0 ||
            ggml_nelements(weights) > index_limit || ggml_nbytes(weights) > size_t(index_limit) ||
            ggml_nelements(input) > index_limit || ggml_nelements(op) > index_limit ||
            (traits->nrows_interleaved > 1 && weights->ne[1] % traits->nrows_interleaved != 0)) {
        return false;
    }

    const ggml_tensor * scale = op->src[op->op == GGML_OP_MUL_MAT_ID ? 3 : 2];
    if (scale && (scale->type != GGML_TYPE_F32 || ggml_is_empty(scale) ||
            scale->nb[0] % sizeof(float) != 0 || scale->nb[1] % sizeof(float) != 0 ||
            scale->nb[0] / sizeof(float) > size_t(index_limit) || scale->nb[1] / sizeof(float) > size_t(index_limit) ||
            ggml_nbytes(scale) / sizeof(float) > size_t(index_limit))) {
        return false;
    }

    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        return ids && ids->type == GGML_TYPE_I32 && ggml_is_contiguous_to_1(ids) &&
             ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0 &&
             ids->nb[1] / sizeof(int32_t) <= size_t(index_limit) && ggml_nbytes(ids) / sizeof(int32_t) <= size_t(index_limit) &&
               weights->ne[3] == 1 && input->ne[3] == 1 && op->ne[3] == 1 &&
               ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[1] == input->ne[2] &&
               ids->ne[0] % input->ne[1] == 0 && op->ne[1] == ids->ne[0] && op->ne[2] == ids->ne[1];
    }

    return input->ne[2] % weights->ne[2] == 0 && input->ne[3] % weights->ne[3] == 0 &&
           op->ne[1] == input->ne[1] && op->ne[2] == input->ne[2] && op->ne[3] == input->ne[3];
}

struct ggml_icl_glu_branch {
    const ggml_tensor * matmul = nullptr;
    const ggml_tensor * view = nullptr;
    const ggml_tensor * clamp = nullptr;
};

struct ggml_icl_glu_plan {
    const ggml_tensor * glu;
    ggml_icl_glu_branch gate;
    ggml_icl_glu_branch up;

    bool merged() const { return gate.view != nullptr; }
};

static bool ggml_icl_match_glu_branch(const ggml_tensor * node, ggml_icl_glu_branch & branch) {
    if (node && node->op == GGML_OP_CLAMP) {
        if (!node->src[0] || node->type != GGML_TYPE_F32 || !ggml_are_same_shape(node, node->src[0]) ||
                !(ggml_get_op_params_f32(node, 0) <= ggml_get_op_params_f32(node, 1))) {
            return false;
        }
        branch.clamp = node;
        node = node->src[0];
    }

    if (node && node->op == GGML_OP_VIEW) {
        branch.view = node;
        node = node->src[0];
    }
    if (!ggml_icl_matmul_supported(node)) {
        return false;
    }
    branch.matmul = node;

    if (branch.view) {
        const ggml_tensor * view = branch.view;
        if (view->type != node->type || view->view_src != node || node->ne[0] % 2 != 0 ||
                view->ne[0] != node->ne[0]/2 || view->nb[0] != node->nb[0] ||
                (view->view_offs != 0 && view->view_offs != (size_t) view->ne[0]*node->nb[0])) {
            return false;
        }
        for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
            if (view->ne[dim] != node->ne[dim] || view->nb[dim] != node->nb[dim]) {
                return false;
            }
        }
        const auto * traits = ggml_get_type_traits(node->src[0]->type);
        if (traits->nrows_interleaved > 1 && view->ne[0] % traits->nrows_interleaved != 0) {
            return false;
        }
    }
    return true;
}

static bool ggml_icl_match_glu(const ggml_tensor * glu, ggml_icl_glu_plan & plan) {
    if (glu->op != GGML_OP_GLU || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            !glu->src[0] || !glu->src[1] || ggml_get_op_params_i32(glu, 1) != 0 ||
            !ggml_are_same_shape(glu, glu->src[0]) || !ggml_are_same_shape(glu, glu->src[1])) {
        return false;
    }

    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_REGLU:
        case GGML_GLU_OP_GEGLU:
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_SWIGLU_OAI:
        case GGML_GLU_OP_SWIGLU_CLAMP:
            break;
        default:
            return false;
    }

    plan = { glu, {}, {} };
    if (!ggml_icl_match_glu_branch(glu->src[0], plan.gate) || !ggml_icl_match_glu_branch(glu->src[1], plan.up) ||
            (plan.gate.view != nullptr) != (plan.up.view != nullptr)) {
        return false;
    }

    const ggml_tensor * gate = plan.gate.matmul;
    const ggml_tensor * up = plan.up.matmul;
    if (plan.merged()) {
        return gate == up && plan.gate.view->view_offs == 0 &&
               plan.up.view->view_offs == (size_t) plan.up.view->ne[0]*up->nb[0];
    }

    return gate != up && gate->op == up->op && gate->src[1] == up->src[1] && gate->src[2] == up->src[2] &&
           gate->src[0]->type == up->src[0]->type && ggml_are_same_shape(gate->src[0], up->src[0]);
}

static constexpr int GGML_ICL_GLU_MAX_NODES = 6;

static bool ggml_icl_plan_glu(const ggml_cgraph * graph, int first, int last, ggml_icl_glu_plan & plan) {
    if (!ggml_icl_match_glu(graph->nodes[last], plan)) {
        return false;
    }

    std::array<const ggml_tensor *, GGML_ICL_GLU_MAX_NODES> members = {};
    int count = 0;
    members[count++] = plan.gate.matmul;
    if (plan.merged()) {
        members[count++] = plan.gate.view;
        members[count++] = plan.up.view;
    } else {
        members[count++] = plan.up.matmul;
    }
    if (plan.gate.clamp) {
        members[count++] = plan.gate.clamp;
    }
    if (plan.up.clamp) {
        members[count++] = plan.up.clamp;
    }
    members[count++] = plan.glu;

    if (last - first + 1 != count) {
        return false;
    }
    std::array<enum ggml_op, GGML_ICL_GLU_MAX_NODES> ops;
    for (int index = 0; index < count; ++index) {
        const ggml_tensor * node = graph->nodes[first + index];
        const auto member = std::find(members.begin(), members.begin() + count, node);
        if (member == members.begin() + count) {
            return false;
        }
        *member = nullptr;
        ops[index] = node->op;
    }
    return ggml_can_fuse_subgraph(graph, first, count, ops.data(), &last, 1);
}

static bool ggml_icl_is_metadata_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static ggml_status ggml_icl_compute_glu(const ggml_icl_glu_plan & plan) {
    GGML_LOG_ERROR("ICL: fused %s + %s kernel is not implemented\n",
            ggml_op_name(plan.gate.matmul->op), ggml_glu_op_name(ggml_get_glu_op(plan.glu)));
    return GGML_STATUS_FAILED;
}

struct ggml_icl_sgrow_params {
    cl_uint ncols;
    cl_uint stride_a;
    cl_uint stride_b;
    cl_uint stride_d;
    cl_uint batch_stride_a;
    cl_uint batch_stride_b;
    cl_uint batch_stride_d;
    cl_uint fusion_flags;
    cl_uint scale_stride;
    cl_uint scale_expert_stride;
};

enum class ggml_icl_buffer_kind {
    svm,
    memory,
};

struct ggml_icl_buffer_arg {
    ggml_icl_mem host_wrapper { nullptr, clReleaseMemObject };
    cl_mem memory = nullptr;
    void * svm_ptr = nullptr;
    cl_ulong offset = 0;
    ggml_icl_buffer_kind kind = ggml_icl_buffer_kind::memory;
};

static ggml_icl_buffer_arg ggml_icl_wrap_host_ptr(cl_context context, cl_mem_flags flags, size_t size, void * data) {
    ggml_icl_buffer_arg buffer;
    cl_int status = CL_SUCCESS;
    buffer.host_wrapper.reset(clCreateBuffer(context, flags | CL_MEM_USE_HOST_PTR, size, data, &status));
    ggml_icl_check(status, "clCreateBuffer(CL_MEM_USE_HOST_PTR)");
    buffer.memory = buffer.host_wrapper.get();
    return buffer;
}

static ggml_icl_buffer_arg ggml_icl_bind_host_ptr(const ggml_icl_context & ctx, cl_mem_flags flags, size_t size, void * data) {
    if (!ctx.svm_fine_grain_system) {
        return ggml_icl_wrap_host_ptr(ctx.context.get(), flags, size, data);
    }
    ggml_icl_buffer_arg buffer;
    buffer.kind = ggml_icl_buffer_kind::svm;
    buffer.svm_ptr = data;
    return buffer;
}

static void ggml_icl_set_buffer_arg(cl_kernel kernel, cl_uint index, const ggml_icl_buffer_arg & buffer) {
    if (buffer.kind == ggml_icl_buffer_kind::svm) {
        ggml_icl_check(clSetKernelArgSVMPointer(kernel, index, buffer.svm_ptr), "clSetKernelArgSVMPointer");
    } else {
        ggml_icl_check(clSetKernelArg(kernel, index, sizeof(buffer.memory), &buffer.memory), "clSetKernelArg(buffer)");
    }
}

static ggml_icl_buffer_arg ggml_icl_tensor_buffer_arg(const ggml_icl_context & ctx, cl_mem_flags flags, const ggml_tensor * tensor);

static void ggml_icl_dispatch_sgrow(ggml_icl_context & ctx, const ggml_tensor * dst) {
    std::lock_guard<std::mutex> lock(ctx.mutex);
    constexpr size_t block_size = 64;
    constexpr size_t rows_per_group = 4;
    constexpr size_t q8_values = 4 * QK8_1;
    const bool by_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * weights = dst->src[0];
    const ggml_tensor * input = dst->src[1];
    const ggml_tensor * ids = by_id ? dst->src[2] : nullptr;
    const ggml_tensor * scale = dst->src[by_id ? 3 : 2];
    const auto ncols = static_cast<cl_uint>(weights->ne[0]);
    const auto nrows = static_cast<cl_uint>(weights->ne[1]);
    const auto ne11 = static_cast<cl_uint>(input->ne[1]);
    const auto ne12 = static_cast<cl_uint>(input->ne[2]);
    const auto ne02 = static_cast<cl_uint>(weights->ne[2]);

    cl_uint cols_per_group = 1;
    if (!by_id) {
        for (cl_uint cols = 4; cols > 1; --cols) {
            if (ne11 % cols == 0) {
                cols_per_group = cols;
                break;
            }
        }
    }
    std::string options = "-cl-std=CL3.0 -D BLOCK_SIZE=" + std::to_string(block_size) +
                          " -D NUM_ROWS=" + std::to_string(rows_per_group) + " -D NUM_COLS=" + std::to_string(cols_per_group) + " -D " +
                          ggml_icl_matmul_define(weights->type);
    if (by_id) {
        options += " -D MUL_MAT_ID=1";
    }
    bool compiled = false;
    const cl_program program = ctx.get_program("mul_mat_vec_sgrow_iqk.cl", options, compiled);
    cl_int status = CL_SUCCESS;
    ggml_icl_kernel kernel { clCreateKernel(program, "mul_mat_vec_sgrow_iqk", &status), clReleaseKernel };
    ggml_icl_check(status, "clCreateKernel(mul_mat_vec_sgrow_iqk)");
    if (compiled) {
        ggml_icl_log_kernel_info(kernel.get(), ctx.device);
    }

    const bool row_metadata = ggml_get_type_traits(weights->type)->row_meta_size != 0;
    ggml_icl_sgrow_params params = {
        ncols, row_metadata ? static_cast<cl_uint>(weights->nb[1]) : ncols, ncols, nrows,
        row_metadata ? static_cast<cl_uint>(weights->nb[2]) : ncols * nrows,
        ncols * ne11, nrows * static_cast<cl_uint>(dst->ne[1]), 0, 0, 0,
    };
    if (scale) {
        constexpr cl_uint weight_scale = 0x10;
        constexpr cl_uint weight_scale_vec = 0x20;
        constexpr cl_uint weight_scale_2d = 0x40;
        const bool per_channel_expert = by_id && scale->ne[0] == nrows && scale->ne[1] == ne02;
        const bool per_channel_or_expert = ggml_nelements(scale) == (by_id ? ne02 : nrows);
        params.fusion_flags = weight_scale | (per_channel_expert ? weight_scale_2d :
                                             per_channel_or_expert ? weight_scale_vec : 0);
        params.scale_stride = static_cast<cl_uint>(scale->nb[0] / sizeof(float));
        params.scale_expert_stride = static_cast<cl_uint>(scale->nb[1] / sizeof(float));
    }

    const bool profile = ctx.profile_sgrow && !by_id && ++ctx.sgrow_dispatches % 64 == 0;
    const int64_t pack_start = profile ? ggml_time_us() : 0;
    std::vector<block_q8_1_x4> packed(ggml_nelements(input) / q8_values);
    const auto * input_data = static_cast<const char *>(input->data);
    const size_t blocks_per_row = ncols / q8_values;
    size_t packed_offset = 0;
    for (int64_t batch3 = 0; batch3 < input->ne[3]; ++batch3) {
        for (int64_t batch2 = 0; batch2 < input->ne[2]; ++batch2) {
            for (int64_t column = 0; column < input->ne[1]; ++column) {
                const auto * row = reinterpret_cast<const float *>(input_data + batch3 * input->nb[3] +
                        batch2 * input->nb[2] + column * input->nb[1]);
                auto * output = packed.data() + packed_offset;
                quantize_row_q8_1_x4_ref(row, output, ncols);
                for (size_t block = 0; block < blocks_per_row; ++block) {
                    std::array<ggml_half, 8> ds;
                    for (size_t subblock = 0; subblock < 4; ++subblock) {
                        ds[2 * subblock]     = output[block].d[subblock];
                        ds[2 * subblock + 1] = output[block].d[subblock + 4];
                    }
                    std::copy(ds.begin(), ds.end(), output[block].d);
                }
                packed_offset += blocks_per_row;
            }
        }
    }

    const int64_t pack_end = profile ? ggml_time_us() : 0;
    const auto weight_buffer = ggml_icl_tensor_buffer_arg(ctx, CL_MEM_READ_ONLY, weights);
    const auto input_buffer = ggml_icl_bind_host_ptr(ctx, CL_MEM_READ_ONLY, packed.size() * sizeof(packed[0]), packed.data());
    const auto output_buffer = ggml_icl_tensor_buffer_arg(ctx, CL_MEM_READ_WRITE, dst);
    const auto scale_buffer = ggml_icl_tensor_buffer_arg(ctx, CL_MEM_READ_ONLY, scale);
    const auto ids_buffer = ggml_icl_tensor_buffer_arg(ctx, CL_MEM_READ_ONLY, ids);
    const ggml_icl_buffer_arg unused_buffer;
    const ggml_icl_buffer_arg * arguments[] = { &weight_buffer, &input_buffer, &output_buffer, &scale_buffer, &unused_buffer, &ids_buffer };
    const cl_uint params_index = by_id ? 6 : 5;
    for (cl_uint index = 0; index < params_index; ++index) {
        ggml_icl_set_buffer_arg(kernel.get(), index, *arguments[index]);
    }
    const cl_ulong offsets[] = { weight_buffer.offset, output_buffer.offset, scale_buffer.offset, ids_buffer.offset };
    ggml_icl_check(clSetKernelArg(kernel.get(), params_index + 1, sizeof(offsets), offsets), "clSetKernelArg(buffer offsets)");

    const size_t local[] = { block_size, 1, 1 };
    const size_t global[] = { nrows / rows_per_group * block_size, by_id ? size_t(ids->ne[0]) : size_t(ggml_nrows(input)) / cols_per_group, 1 };
    std::unique_ptr<std::remove_pointer_t<cl_event>, decltype(&clReleaseEvent)> event { nullptr, clReleaseEvent };
    int64_t enqueue_start = 0;
    int64_t enqueue_end = 0;
    const auto enqueue = [&](const auto & kernel_params) {
        ggml_icl_check(clSetKernelArg(kernel.get(), params_index, sizeof(kernel_params), &kernel_params), "clSetKernelArg(params)");
        cl_event dispatched = nullptr;
        enqueue_start = profile ? ggml_time_us() : 0;
        const cl_int enqueue_status = clEnqueueNDRangeKernel(ctx.queue.get(), kernel.get(), 3, nullptr, global, local,
                                                            0, nullptr, profile ? &dispatched : nullptr);
        enqueue_end = profile ? ggml_time_us() : 0;
        event.reset(dispatched);
        ggml_icl_check(enqueue_status, "clEnqueueNDRangeKernel(mul_mat_vec_sgrow_iqk)");
    };
    try {
        if (by_id) {
            struct {
                ggml_icl_sgrow_params common;
                cl_uint num_experts, ne11, expert_i1, nbi1;
            } kernel_params { params, ne02, ne11, 0, static_cast<cl_uint>(ids->nb[1] / sizeof(int32_t)) };
            for (; kernel_params.expert_i1 < ne12; ++kernel_params.expert_i1) {
                enqueue(kernel_params);
            }
        } else {
            const struct {
                ggml_icl_sgrow_params common;
                cl_uint ne11, ne02, ne12, broadcast2, broadcast3;
            } kernel_params { params, ne11, ne02, ne12, ne12 / ne02, static_cast<cl_uint>(input->ne[3] / weights->ne[3]) };
            enqueue(kernel_params);
        }

        if (output_buffer.host_wrapper) {
            void * mapped = clEnqueueMapBuffer(ctx.queue.get(), output_buffer.memory, CL_TRUE, CL_MAP_READ,
                0, ggml_nbytes(dst), 0, nullptr, nullptr, &status);
            ggml_icl_check(status, "clEnqueueMapBuffer(output)");
            ggml_icl_check(clEnqueueUnmapMemObject(ctx.queue.get(), output_buffer.memory, mapped, 0, nullptr, nullptr),
                   "clEnqueueUnmapMemObject(output)");
        }
        const int64_t map_end = profile ? ggml_time_us() : 0;
        ggml_icl_check(clFinish(ctx.queue.get()), "clFinish");
        if (profile) {
            const int64_t finish = ggml_time_us();
            cl_ulong queued = 0, start = 0, end = 0;
            if (clGetEventProfilingInfo(event.get(), CL_PROFILING_COMMAND_QUEUED, sizeof(queued), &queued, nullptr) == CL_SUCCESS &&
                clGetEventProfilingInfo(event.get(), CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr) == CL_SUCCESS &&
                clGetEventProfilingInfo(event.get(), CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr) == CL_SUCCESS && end >= start && start >= queued) {
                GGML_LOG_INFO("ICL: sgrow %s m=%u n=%u k=%u: pack=%lld us, setup=%lld us, enqueue=%lld us, map=%lld us, unmap-finish=%lld us, queued-to-start=%.3f us, kernel=%.3f us\n",
                              ggml_type_name(weights->type), nrows, ne11, ncols, (long long) (pack_end - pack_start),
                              (long long) (enqueue_start - pack_end), (long long) (enqueue_end - enqueue_start),
                              (long long) (map_end - enqueue_end), (long long) (finish - map_end),
                              (start - queued) / 1000.0, (end - start) / 1000.0);
            } else {
                GGML_LOG_WARN("ICL: sgrow event profiling unavailable\n");
            }
        }
    } catch (...) {
        clFinish(ctx.queue.get());
        throw;
    }
}

static ggml_status ggml_icl_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    for (int index = 0; index < graph->n_nodes; ++index) {
        const ggml_tensor * node = graph->nodes[index];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_icl_is_metadata_op(node->op)) {
            continue;
        }

        if (ggml_icl_matmul_supported(node)) {
            for (int tail = index + 1; tail < graph->n_nodes && tail - index < GGML_ICL_GLU_MAX_NODES; ++tail) {
                ggml_icl_glu_plan plan = {};
                if (ggml_icl_plan_glu(graph, index, tail, plan)) {
                    return ggml_icl_compute_glu(plan);
                }
            }
            auto * ctx = static_cast<ggml_icl_context *>(backend->context);
            try {
                ggml_icl_dispatch_sgrow(*ctx, node);
            } catch (const std::exception & error) {
                GGML_LOG_ERROR("ICL: %s (%s) failed: %s\n", ggml_op_name(node->op), ggml_type_name(node->src[0]->type), error.what());
                return GGML_STATUS_FAILED;
            }
            continue;
        } else if (node->op == GGML_OP_GLU || node->op == GGML_OP_CLAMP) {
            GGML_LOG_ERROR("ICL: %s requires a valid matmul + GLU fusion plan\n", ggml_op_name(node->op));
        } else {
            GGML_LOG_ERROR("ICL: unsupported operation %s\n", ggml_op_name(node->op));
        }
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

struct ggml_icl_device_context {
    cl_platform_id platform;
    cl_device_id id;
    std::string name;
    std::string description;
    size_t memory;
    ggml_icl_context_handle context;
    ggml_icl_queue_handle queue { nullptr, clReleaseCommandQueue };
    cl_svm_mem_flags svm_alloc_flags = 0;
    bool svm_fine_grain_system;
    bool sgrow_supported;
    ggml_backend_buffer_type buffer_type = {};
    ggml_backend_device device;
};

struct ggml_icl_buffer_context {
    ggml_icl_device_context * device;
    void * ptr = nullptr;
    cl_mem memory = nullptr;
    ggml_icl_buffer_kind kind = ggml_icl_buffer_kind::memory;
};

static ggml_icl_buffer_arg ggml_icl_tensor_buffer_arg(const ggml_icl_context & ctx, cl_mem_flags flags, const ggml_tensor * tensor) {
    if (!tensor) {
        return {};
    }
    const auto * buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    const auto * device = static_cast<const ggml_icl_device_context *>(ctx.backend_device->context);
    if (!buffer || buffer->buft != &device->buffer_type) {
        return ggml_icl_bind_host_ptr(ctx, flags, ggml_nbytes(tensor), tensor->data);
    }

    const auto * storage = static_cast<const ggml_icl_buffer_context *>(buffer->context);
    ggml_icl_buffer_arg arg;
    arg.kind = storage->kind;
    if (arg.kind == ggml_icl_buffer_kind::svm) {
        arg.svm_ptr = tensor->data;
    } else {
        arg.memory = storage->memory;
        arg.offset = static_cast<const char *>(tensor->data) - static_cast<const char *>(storage->ptr);
    }
    return arg;
}

static const char * ggml_backend_icl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<ggml_icl_device_context *>(buft->context)->name.c_str();
}

static void * ggml_backend_icl_buffer_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<ggml_icl_buffer_context *>(buffer->context)->ptr;
}

static void ggml_backend_icl_buffer_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_icl_buffer_context *>(buffer->context);
    if (ctx->kind == ggml_icl_buffer_kind::svm) {
        clSVMFree(ctx->device->context.get(), ctx->ptr);
    } else {
        const cl_int status = clEnqueueUnmapMemObject(ctx->device->queue.get(), ctx->memory, ctx->ptr, 0, nullptr, nullptr);
        if (status == CL_SUCCESS) {
            clFinish(ctx->device->queue.get());
        } else {
            GGML_LOG_WARN("ICL: clEnqueueUnmapMemObject failed while freeing buffer (%d)\n", status);
        }
        clReleaseMemObject(ctx->memory);
    }
    delete ctx;
}

static void ggml_backend_icl_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void ggml_backend_icl_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void ggml_backend_icl_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void ggml_backend_icl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<ggml_icl_buffer_context *>(buffer->context);
    std::memset(ctx->ptr, value, buffer->size);
}

static const ggml_backend_buffer_i ggml_backend_icl_buffer_i = {
    /* .free_buffer     = */ ggml_backend_icl_buffer_free,
    /* .get_base        = */ ggml_backend_icl_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_icl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_icl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_icl_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_icl_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static ggml_backend_buffer_t ggml_backend_icl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * device = static_cast<ggml_icl_device_context *>(buft->context);
    auto * ctx = new ggml_icl_buffer_context { device };

    if (device->svm_alloc_flags) {
        ctx->kind = ggml_icl_buffer_kind::svm;
        ctx->ptr = clSVMAlloc(device->context.get(), device->svm_alloc_flags, size, TENSOR_ALIGNMENT);
    } else {
        cl_int status = CL_SUCCESS;
        ctx->memory = clCreateBuffer(device->context.get(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, nullptr, &status);
        if (status == CL_SUCCESS && ctx->memory) {
            ctx->ptr = clEnqueueMapBuffer(device->queue.get(), ctx->memory, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                    0, size, 0, nullptr, nullptr, &status);
            if (status != CL_SUCCESS) {
                ctx->ptr = nullptr;
            }
        }
    }

    if (!ctx->ptr) {
        GGML_LOG_ERROR("ICL: failed to allocate %zu bytes of host-visible memory\n", size);
        if (ctx->memory) {
            clReleaseMemObject(ctx->memory);
        }
        delete ctx;
        return nullptr;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_icl_buffer_i, ctx, size);
}

static size_t ggml_backend_icl_buffer_type_get_alignment(ggml_backend_buffer_type_t) {
    return TENSOR_ALIGNMENT;
}

static bool ggml_backend_icl_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_icl_buffer_type_i = {
    /* .get_name         = */ ggml_backend_icl_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_icl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_icl_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_icl_buffer_type_is_host,
};

static ggml_guid_t ggml_backend_icl_guid() {
    static ggml_guid guid = { 'G', 'G', 'M', 'L', '-', 'I', 'C', 'L' };
    return &guid;
}

static const char * ggml_backend_icl_device_name(ggml_backend_dev_t dev) {
    return static_cast<ggml_icl_device_context *>(dev->context)->name.c_str();
}

static const char * ggml_backend_icl_device_description(ggml_backend_dev_t dev) {
    return static_cast<ggml_icl_device_context *>(dev->context)->description.c_str();
}

static void ggml_backend_icl_device_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    constexpr size_t opencl_memory_margin = 1024ull*1024ull*1024ull;
    *total = static_cast<ggml_icl_device_context *>(dev->context)->memory;
    *free = *total > opencl_memory_margin ? *total - opencl_memory_margin : 0;
}

static enum ggml_backend_dev_type ggml_backend_icl_device_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static void ggml_backend_icl_device_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name = ggml_backend_icl_device_name(dev);
    props->description = ggml_backend_icl_device_description(dev);
    props->type = ggml_backend_icl_device_type(dev);
    ggml_backend_icl_device_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.buffer_from_host_ptr = static_cast<ggml_icl_device_context *>(dev->context)->svm_fine_grain_system;
    props->caps.mmap_support = true;
}

static const char * ggml_backend_icl_name(ggml_backend_t backend) {
    return ggml_backend_icl_device_name(backend->device);
}

static void ggml_backend_icl_free(ggml_backend_t backend) {
    delete static_cast<ggml_icl_context *>(backend->context);
    delete backend;
}

static ggml_backend_t ggml_backend_icl_device_init(ggml_backend_dev_t dev, const char *) {
    const auto * device = static_cast<const ggml_icl_device_context *>(dev->context);
    auto backend = std::make_unique<ggml_backend>();
    auto ctx = std::make_unique<ggml_icl_context>();
    cl_int status = CL_SUCCESS;
    ctx->context = device->context;
    if (!ctx->context) {
        GGML_LOG_ERROR("ICL: OpenCL context for %s is unavailable\n", device->name.c_str());
        return nullptr;
    }
    ctx->profile_sgrow = std::getenv("GGML_ICL_PROFILE_SGROW") != nullptr;
    ctx->queue.reset(clCreateCommandQueue(ctx->context.get(), device->id, ctx->profile_sgrow ? CL_QUEUE_PROFILING_ENABLE : 0, &status));
    if (status != CL_SUCCESS || !ctx->queue) {
        GGML_LOG_ERROR("ICL: failed to create OpenCL command queue for %s (%d)\n", device->name.c_str(), status);
        return nullptr;
    }

    static const ggml_backend_i iface = [] {
        ggml_backend_i result = {};
        result.get_name = ggml_backend_icl_name;
        result.free = ggml_backend_icl_free;
        result.graph_compute = ggml_icl_graph_compute;
        return result;
    }();
    ctx->device = device->id;
    ctx->backend_device = dev;
    ctx->svm_fine_grain_system = device->svm_fine_grain_system;
    *backend = { ggml_backend_icl_guid(), iface, dev, ctx.release() };
    return backend.release();
}

static ggml_backend_buffer_type_t ggml_backend_icl_device_buffer_type(ggml_backend_dev_t dev) {
    auto * device = static_cast<ggml_icl_device_context *>(dev->context);
    return device->svm_fine_grain_system ? ggml_backend_cpu_buffer_type() : &device->buffer_type;
}

static ggml_backend_buffer_t ggml_backend_icl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t) {
    auto * device = static_cast<ggml_icl_device_context *>(dev->context);
    if (!device->svm_fine_grain_system) {
        return nullptr;
    }
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool ggml_backend_icl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (!static_cast<const ggml_icl_device_context *>(dev->context)->sgrow_supported) {
        return ggml_icl_is_metadata_op(op->op);
    }
    switch (op->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return ggml_icl_matmul_supported(op);
        case GGML_OP_GLU: {
            ggml_icl_glu_plan plan = {};
            return ggml_icl_match_glu(op, plan);
        }
        case GGML_OP_CLAMP: {
            ggml_icl_glu_branch branch;
            return ggml_icl_match_glu_branch(op, branch);
        }
        default:
            return ggml_icl_is_metadata_op(op->op);
    }
}

static bool ggml_backend_icl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name == ggml_backend_icl_buffer_type_get_name) {
        return buft == &static_cast<ggml_icl_device_context *>(dev->context)->buffer_type;
    }
    return ggml_backend_buft_is_host(buft);
}

static bool ggml_icl_device_supports_sgrow(cl_device_id id, const std::string & device_extensions) {
    for (cl_device_info property : { CL_DEVICE_COMPILER_AVAILABLE, CL_DEVICE_LINKER_AVAILABLE, CL_DEVICE_ENDIAN_LITTLE }) {
        cl_bool supported = CL_FALSE;
        if (clGetDeviceInfo(id, property, sizeof(supported), &supported, nullptr) != CL_SUCCESS || supported != CL_TRUE) {
            return false;
        }
    }

    size_t size = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_VERSION, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return false;
    }
    std::string version(size, '\0');
    if (clGetDeviceInfo(id, CL_DEVICE_VERSION, version.size(), version.data(), nullptr) != CL_SUCCESS ||
            version.compare(0, 9, "OpenCL 3.") != 0) {
        return false;
    }

    const std::string extensions = " " + device_extensions + " ";
    const bool has_shuffle = extensions.find(" cl_khr_subgroup_shuffle ") != std::string::npos ||
                             extensions.find(" cl_intel_subgroups ") != std::string::npos;
    if (!has_shuffle ||
            extensions.find(" cl_intel_required_subgroup_size ") == std::string::npos ||
            extensions.find(" cl_khr_fp16 ") == std::string::npos ||
            extensions.find(" cl_khr_integer_dot_product ") == std::string::npos) {
        return false;
    }

#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR
    constexpr cl_device_info CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR = 0x1073;
    constexpr cl_bitfield CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR = 1 << 0;
#endif
    cl_bitfield dot_capabilities = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR, sizeof(dot_capabilities), &dot_capabilities, nullptr) != CL_SUCCESS ||
            (dot_capabilities & CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR) == 0) {
        return false;
    }

#ifdef CL_DEVICE_SUB_GROUP_SIZES_INTEL
    if (clGetDeviceInfo(id, CL_DEVICE_SUB_GROUP_SIZES_INTEL, 0, nullptr, &size) != CL_SUCCESS || size % sizeof(size_t) != 0 || size == 0) {
        return false;
    }
    std::vector<size_t> subgroup_sizes(size / sizeof(size_t));
    if (clGetDeviceInfo(id, CL_DEVICE_SUB_GROUP_SIZES_INTEL, size, subgroup_sizes.data(), nullptr) != CL_SUCCESS ||
            std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 16) == subgroup_sizes.end()) {
        return false;
    }
#endif
    return true;
}

static std::vector<std::unique_ptr<ggml_icl_device_context>> ggml_icl_probe_devices(ggml_backend_reg_t reg) {
    static const ggml_backend_device_i iface = [] {
        ggml_backend_device_i result = {};
        result.get_name = ggml_backend_icl_device_name;
        result.get_description = ggml_backend_icl_device_description;
        result.get_memory = ggml_backend_icl_device_memory;
        result.get_type = ggml_backend_icl_device_type;
        result.get_props = ggml_backend_icl_device_props;
        result.init_backend = ggml_backend_icl_device_init;
        result.get_buffer_type = ggml_backend_icl_device_buffer_type;
        result.buffer_from_host_ptr = ggml_backend_icl_device_buffer_from_host_ptr;
        result.supports_op = ggml_backend_icl_device_supports_op;
        result.supports_buft = ggml_backend_icl_device_supports_buft;
        return result;
    }();

    std::vector<std::unique_ptr<ggml_icl_device_context>> devices;
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) {
        return devices;
    }

    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), &platform_count) != CL_SUCCESS) {
        return devices;
    }
    platforms.resize(std::min<size_t>(platform_count, platforms.size()));

    for (cl_platform_id platform : platforms) {
        cl_uint device_count = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count) != CL_SUCCESS || device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> ids(device_count);
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count, ids.data(), &device_count) != CL_SUCCESS) {
            continue;
        }
        ids.resize(std::min<size_t>(device_count, ids.size()));

        for (cl_device_id id : ids) {
            cl_bool unified = CL_FALSE;
            cl_bool available = CL_FALSE;
            if (clGetDeviceInfo(id, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr) != CL_SUCCESS ||
                    unified != CL_TRUE ||
                    clGetDeviceInfo(id, CL_DEVICE_AVAILABLE, sizeof(available), &available, nullptr) != CL_SUCCESS ||
                    available != CL_TRUE) {
                continue;
            }

            auto device = std::make_unique<ggml_icl_device_context>();
            device->platform = platform;
            device->id = id;
            cl_device_svm_capabilities svm_capabilities = 0;
            const cl_int svm_status = clGetDeviceInfo(id, CL_DEVICE_SVM_CAPABILITIES, sizeof(svm_capabilities), &svm_capabilities, nullptr);
            if (svm_status == CL_SUCCESS && (svm_capabilities & (CL_DEVICE_SVM_COARSE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_BUFFER))) {
                device->svm_alloc_flags = CL_MEM_READ_WRITE;
                if (svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) {
                    device->svm_alloc_flags |= CL_MEM_SVM_FINE_GRAIN_BUFFER;
                }
            }
            device->svm_fine_grain_system = svm_status == CL_SUCCESS &&
                    (svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) != 0;
            device->name = "ICL" + std::to_string(devices.size());
            const cl_context_properties context_properties[] = {
                CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0,
            };
            cl_int context_status = CL_SUCCESS;
            cl_context context = clCreateContext(context_properties, 1, &id, nullptr, nullptr, &context_status);
            if (context_status != CL_SUCCESS || !context) {
                GGML_LOG_WARN("ICL: failed to create OpenCL context for %s (%d)\n", device->name.c_str(), context_status);
                continue;
            }
            device->context = ggml_icl_context_handle(context, clReleaseContext);
            device->queue.reset(clCreateCommandQueue(context, id, 0, &context_status));
            if (context_status != CL_SUCCESS || !device->queue) {
                GGML_LOG_WARN("ICL: failed to create allocation queue for %s (%d)\n", device->name.c_str(), context_status);
                continue;
            }
            size_t description_size = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_NAME, 0, nullptr, &description_size) == CL_SUCCESS && description_size > 1) {
                std::vector<char> description(description_size);
                if (clGetDeviceInfo(id, CL_DEVICE_NAME, description.size(), description.data(), nullptr) == CL_SUCCESS) {
                    device->description = description.data();
                }
            }
            if (device->description.empty()) {
                device->description = "OpenCL integrated GPU";
            }
            size_t extensions_size = 0;
            std::string extensions;
            if (clGetDeviceInfo(id, CL_DEVICE_EXTENSIONS, 0, nullptr, &extensions_size) == CL_SUCCESS && extensions_size > 0) {
                extensions.resize(extensions_size);
                if (clGetDeviceInfo(id, CL_DEVICE_EXTENSIONS, extensions.size(), extensions.data(), nullptr) == CL_SUCCESS) {
                    extensions.pop_back();
                } else {
                    extensions.clear();
                }
            }
            GGML_LOG_INFO("ICL: %s (%s) OpenCL extensions: %s\n", device->name.c_str(), device->description.c_str(),
                    extensions.empty() ? "(none or unavailable)" : extensions.c_str());
            const auto svm_support = [svm_status, svm_capabilities](cl_device_svm_capabilities capability) {
                return svm_status == CL_SUCCESS ? ((svm_capabilities & capability) != 0 ? "yes" : "no") : "unavailable";
            };
            GGML_LOG_INFO("ICL: %s OpenCL 2.0 SVM: coarse-grain buffer=%s, fine-grain buffer=%s, fine-grain system=%s, atomics=%s\n",
                    device->name.c_str(),
                    svm_support(CL_DEVICE_SVM_COARSE_GRAIN_BUFFER),
                    svm_support(CL_DEVICE_SVM_FINE_GRAIN_BUFFER),
                    svm_support(CL_DEVICE_SVM_FINE_GRAIN_SYSTEM),
                    svm_support(CL_DEVICE_SVM_ATOMICS));
            device->sgrow_supported = ggml_icl_device_supports_sgrow(id, extensions);
            cl_ulong global_memory = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_memory), &global_memory, nullptr) == CL_SUCCESS) {
                device->memory = (size_t) std::min<cl_ulong>(global_memory, std::numeric_limits<size_t>::max());
            }
            device->device = { iface, reg, device.get() };
            device->buffer_type = {
                /* .iface   = */ ggml_backend_icl_buffer_type_i,
                /* .device  = */ &device->device,
                /* .context = */ device.get(),
            };
            devices.push_back(std::move(device));
        }
    }
    return devices;
}

static const auto & ggml_icl_devices(ggml_backend_reg_t reg) {
    static const auto devices = ggml_icl_probe_devices(reg);
    return devices;
}

static size_t ggml_backend_icl_reg_device_count(ggml_backend_reg_t reg) {
    return ggml_icl_devices(reg).size();
}

static ggml_backend_dev_t ggml_backend_icl_reg_device(ggml_backend_reg_t reg, size_t index) {
    const auto & devices = ggml_icl_devices(reg);
    return index < devices.size() ? &devices[index]->device : nullptr;
}

ggml_backend_reg_t ggml_backend_icl_reg(void) {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        { [](ggml_backend_reg_t) { return "ICL"; }, ggml_backend_icl_reg_device_count, ggml_backend_icl_reg_device, nullptr },
        nullptr,
    };
    return &reg;
}

ggml_backend_t ggml_backend_icl_init(size_t device) {
    ggml_backend_dev_t dev = ggml_backend_icl_reg_device(ggml_backend_icl_reg(), device);
    return dev ? ggml_backend_icl_device_init(dev, nullptr) : nullptr;
}

bool ggml_backend_is_icl(ggml_backend_t backend) {
    return backend && ggml_guid_matches(backend->guid, ggml_backend_icl_guid());
}

GGML_BACKEND_DL_IMPL(ggml_backend_icl_reg)