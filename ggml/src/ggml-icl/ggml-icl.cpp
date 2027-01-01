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
#ifdef _WIN32
#include <malloc.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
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

using ocl_program = std::unique_ptr<std::remove_pointer_t<cl_program>, decltype(&clReleaseProgram)>;
using ocl_kernel = std::unique_ptr<std::remove_pointer_t<cl_kernel>, decltype(&clReleaseKernel)>;
using ocl_mem = std::unique_ptr<std::remove_pointer_t<cl_mem>, decltype(&clReleaseMemObject)>;
using ocl_event = std::unique_ptr<std::remove_pointer_t<cl_event>, decltype(&clReleaseEvent)>;
using ocl_context = std::shared_ptr<std::remove_pointer_t<cl_context>>;
using ocl_queue = std::unique_ptr<std::remove_pointer_t<cl_command_queue>, decltype(&clReleaseCommandQueue)>;

static void ggml_icl_check(cl_int status, const char * operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

static ocl_event ggml_icl_check_event(cl_int status, cl_event event, const char * operation) {
    ocl_event result { event, clReleaseEvent };
    ggml_icl_check(status, operation);
    return result;
}

class ggml_icl_buffer {
public:
    virtual ~ggml_icl_buffer() = default;

    virtual cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const = 0;
    virtual ocl_event acquire_from_cpu(cl_command_queue) { return { nullptr, clReleaseEvent }; }
    virtual void pass_to_cpu(cl_command_queue, size_t, size_t) {}

    const size_t size;
    void * host_ptr = nullptr;

protected:
    explicit ggml_icl_buffer(size_t size) : size(size) {}
};

class ggml_icl_system_buffer final : public ggml_icl_buffer {
public:
    ggml_icl_system_buffer(void * ptr, size_t size) : ggml_icl_buffer(size) {
        host_ptr = ptr;
    }

    cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const override {
        ggml_icl_check(clSetKernelArgSVMPointer(kernel, index, static_cast<char *>(host_ptr) + offset), "clSetKernelArgSVMPointer");
        return 0;
    }
};

class ggml_icl_svm_buffer final : public ggml_icl_buffer {
public:
    ggml_icl_svm_buffer(cl_context context, cl_command_queue cleanup_queue, cl_svm_mem_flags flags, size_t size) :
        ggml_icl_buffer(size), context(context), cleanup_queue(cleanup_queue),
        fine((flags & CL_MEM_SVM_FINE_GRAIN_BUFFER) != 0) {
        host_ptr = clSVMAlloc(context, flags, size, 0);
        if (!host_ptr) {
            throw std::bad_alloc();
        }
    }

    ~ggml_icl_svm_buffer() override {
        if (mapped) {
            const cl_int status = clEnqueueSVMUnmap(cleanup_queue, host_ptr, 0, nullptr, nullptr);
            if (status != CL_SUCCESS || clFinish(cleanup_queue) != CL_SUCCESS) {
                GGML_LOG_ERROR("ICL: failed to unmap SVM buffer before release\n");
                return;
            }
        }
        clSVMFree(context, host_ptr);
    }

    cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const override {
        ggml_icl_check(clSetKernelArgSVMPointer(kernel, index, static_cast<char *>(host_ptr) + offset), "clSetKernelArgSVMPointer");
        return 0;
    }

    ocl_event acquire_from_cpu(cl_command_queue queue) override {
        if (!mapped) {
            return { nullptr, clReleaseEvent };
        }
        cl_event output = nullptr;
        const cl_int status = clEnqueueSVMUnmap(queue, host_ptr, 0, nullptr, &output);
        auto event = ggml_icl_check_event(status, output, "clEnqueueSVMUnmap");
        mapped = false;
        return event;
    }

    void pass_to_cpu(cl_command_queue queue, size_t, size_t) override {
        if (!fine && !mapped) {
            ggml_icl_check(clEnqueueSVMMap(queue, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, host_ptr, size, 0, nullptr, nullptr), "clEnqueueSVMMap");
            mapped = true;
        }
    }

private:
    cl_context context;
    cl_command_queue cleanup_queue;
    bool fine;
    bool mapped = false;
};

static void * portable_aligned_malloc(size_t align, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, align);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

static void portable_aligned_free(void * ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

class ggml_icl_mem_buffer : public ggml_icl_buffer {
public:
    ~ggml_icl_mem_buffer() override {
        release();
    }

    cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const override {
        const cl_mem arg = memory.get();
        ggml_icl_check(clSetKernelArg(kernel, index, sizeof(arg), &arg), "clSetKernelArg(buffer)");
        return offset;
    }

    ocl_event acquire_from_cpu(cl_command_queue queue) override {
        if (!mapped_ptr) {
            return { nullptr, clReleaseEvent };
        }
        cl_event output = nullptr;
        const cl_int status = clEnqueueUnmapMemObject(queue, memory.get(), mapped_ptr, 0, nullptr, &output);
        auto event = ggml_icl_check_event(status, output, "clEnqueueUnmapMemObject");
        mapped_ptr = nullptr;
        return event;
    }

    void pass_to_cpu(cl_command_queue queue, size_t begin, size_t end) override {
        void * destination = cpu_ptr;
        if (!destination && !parent_memory) {
            destination = host_ptr;
        }
        if (!destination) {
            return;
        }
        map(queue);
        if (begin < end && destination != mapped_ptr) {
            std::memcpy(static_cast<char *>(destination) + begin, static_cast<const char *>(mapped_ptr) + begin, end - begin);
        }
    }

    ocl_event initialize_from_host(cl_command_queue queue, const void * host) const {
        if (!host) {
            return { nullptr, clReleaseEvent };
        }
        cl_event output = nullptr;
        const cl_int status = clEnqueueWriteBuffer(queue, memory.get(), CL_FALSE, 0, size, host, 0, nullptr, &output);
        return ggml_icl_check_event(status, output, "clEnqueueWriteBuffer");
    }

protected:
    ggml_icl_mem_buffer(size_t size, cl_command_queue cleanup_queue, size_t mapped_size, bool readonly, void * cpu_ptr) :
        ggml_icl_buffer(size), cleanup_queue(cleanup_queue), mapped_size(mapped_size), readonly(readonly), cpu_ptr(cpu_ptr) {}

    static size_t round_to_4k(size_t size) {
        constexpr size_t page_size = 4096;
        const size_t requested = std::max<size_t>(size, 1);
        if (requested > std::numeric_limits<size_t>::max() - (page_size - 1)) {
            throw std::bad_alloc();
        }
        return (requested + page_size - 1) & ~(page_size - 1);
    }

    void release() {
        if (mapped_ptr) {
            const cl_int status = clEnqueueUnmapMemObject(cleanup_queue, memory.get(), mapped_ptr, 0, nullptr, nullptr);
            if (status != CL_SUCCESS || clFinish(cleanup_queue) != CL_SUCCESS) {
                GGML_LOG_ERROR("ICL: failed to unmap OpenCL buffer before release\n");
            }
            mapped_ptr = nullptr;
        }
        memory.reset();
        parent_memory.reset();
    }

    void map(cl_command_queue queue) {
        if (!mapped_ptr) {
            cl_int status = CL_SUCCESS;
            void * ptr = clEnqueueMapBuffer(queue, memory.get(), CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                0, mapped_size, 0, nullptr, nullptr, &status);
            ggml_icl_check(status, "clEnqueueMapBuffer");
            mapped_ptr = ptr;
        }
    }

    cl_command_queue cleanup_queue;
    const size_t mapped_size;
    const bool readonly;
    ocl_mem parent_memory { nullptr, clReleaseMemObject };
    ocl_mem memory { nullptr, clReleaseMemObject };
    void * cpu_ptr;
    void * mapped_ptr = nullptr;
};

class hostptr_cl_mem_buffer final : public ggml_icl_mem_buffer {
public:
    hostptr_cl_mem_buffer(cl_context context, cl_command_queue cleanup_queue, size_t size, void * host, bool readonly) :
        ggml_icl_mem_buffer(size, cleanup_queue, size, readonly, host) {
        if (!host || size == 0) {
            throw std::invalid_argument("hostptr_cl_mem_buffer requires a non-empty host pointer");
        }

        constexpr uintptr_t page_size = 4096;
        const uintptr_t address = reinterpret_cast<uintptr_t>(host);
        const uintptr_t parent_address = address & ~(page_size - 1);
        const size_t offset = static_cast<size_t>(address - parent_address);
        if (size > std::numeric_limits<size_t>::max() - offset) {
            throw std::bad_alloc();
        }
        const size_t parent_size = round_to_4k(offset + size);

        cl_int status = CL_SUCCESS;
        const cl_mem_flags flags = (readonly ? CL_MEM_READ_ONLY : CL_MEM_READ_WRITE) | CL_MEM_USE_HOST_PTR;
        ocl_mem parent {
            clCreateBuffer(context, flags, parent_size,
                    reinterpret_cast<void *>(parent_address), &status), clReleaseMemObject,
        };
        if (status != CL_SUCCESS || !parent) {
            ggml_icl_check(status, "clCreateBuffer(host pointer)");
            throw std::runtime_error("clCreateBuffer(host pointer) returned null");
        }

        const cl_buffer_region region = { offset, size };
        ocl_mem subbuffer {
            clCreateSubBuffer(parent.get(), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status), clReleaseMemObject,
        };
        if (status != CL_SUCCESS || !subbuffer) {
            ggml_icl_check(status, "clCreateSubBuffer");
            throw std::runtime_error("clCreateSubBuffer returned null");
        }

        memory = std::move(subbuffer);
        parent_memory = std::move(parent);
        host_ptr = host;
    }
};

class private_icl_mem_buffer final : public ggml_icl_mem_buffer {
public:
    private_icl_mem_buffer(cl_context context, cl_command_queue cleanup_queue, size_t size) :
        ggml_icl_mem_buffer(size, cleanup_queue, size, false, nullptr) {
        cl_int status = CL_SUCCESS;
        ocl_mem object {
            clCreateBuffer(context, CL_MEM_READ_WRITE, size, nullptr, &status), clReleaseMemObject,
        };
        if (status != CL_SUCCESS || !object) {
            ggml_icl_check(status, "clCreateBuffer");
            throw std::runtime_error("clCreateBuffer returned null");
        }
        memory = std::move(object);
    }

    ocl_event acquire_from_cpu(cl_command_queue) override {
        return { nullptr, clReleaseEvent };
    }

    void pass_to_cpu(cl_command_queue, size_t, size_t) override {
        GGML_ASSERT(false);
    }
};

class pinned_cl_mem_buffer final : public ggml_icl_mem_buffer {
public:
    pinned_cl_mem_buffer(cl_context context, cl_command_queue cleanup_queue, size_t size, bool visible, void * host,
                         size_t host_alignment) :
        ggml_icl_mem_buffer(size, cleanup_queue, round_to_4k(size), false, visible ? host : nullptr),
        backing(nullptr, portable_aligned_free) {
        if (visible) {
            backing.reset(portable_aligned_malloc(std::max<size_t>(4096, host_alignment), mapped_size));
            if (!backing) {
                throw std::bad_alloc();
            }
        }
        cl_mem_flags flags = CL_MEM_READ_WRITE;
        if (backing) {
            flags |= CL_MEM_USE_HOST_PTR;
        }
        cl_int status = CL_SUCCESS;
        cl_mem object = clCreateBuffer(context, flags, mapped_size, backing.get(), &status);
        if (status != CL_SUCCESS || !object) {
            ggml_icl_check(status, "clCreateBuffer");
            throw std::runtime_error("clCreateBuffer returned null");
        }
        memory.reset(object);
        host_ptr = backing.get();
    }

    ~pinned_cl_mem_buffer() override {
        release();
    }

private:
    std::unique_ptr<void, decltype(&portable_aligned_free)> backing;
};

struct ggml_icl_buffer_allocation {
    std::unique_ptr<ggml_icl_buffer> buffer;
    ocl_event ready { nullptr, clReleaseEvent };
};

struct ggml_icl_graph_memory;
struct ggml_icl_device_instance;
struct ggml_icl_quantize_task;

struct ggml_icl_activation {
    const ggml_tensor * tensor;
    size_t version;
    const ggml_icl_quantize_task * quantized = nullptr;
};

struct ggml_icl_task {
    struct quantize_request {
        ggml_icl_activation * activation;
        ggml_type type;
        bool required;
        bool nofuse = false;
    };

    static constexpr int first_task_error = 256;

    enum class task_type {
        Quantize,
        MulMat,
        Binary,
        ReduceAdd,
        Glu,
        Clamp,
        MoeGateUp,
        MoeDownSum,
    };

    virtual ~ggml_icl_task() = default;
    virtual std::optional<int> configure(ggml_icl_device_instance &) { return std::nullopt; }
    virtual std::vector<quantize_request> query_inputs_quantize() { return {}; }
    virtual std::vector<const ggml_tensor *> inputs() const = 0;
    virtual const ggml_tensor * written_output() const { return output; }
    virtual void compile_kernel(ggml_icl_device_instance & device) = 0;
    virtual void prepare(ggml_icl_graph_memory & memory);
    virtual void submit(ggml_icl_graph_memory & memory) = 0;
    virtual bool try_fuse_output_quantize(std::unique_ptr<ggml_icl_quantize_task> &, ggml_type) { return false; }

    const char * const name;
    const ggml_tensor * output;
    const task_type type;
    int output_index = -1;
    std::vector<const ggml_icl_task *> dependencies;
    ocl_event first_evt { nullptr, clReleaseEvent };
    ocl_event evt { nullptr, clReleaseEvent };

protected:
    ggml_icl_task(const char * name, const ggml_tensor * output, task_type type) :
        name(name), output(output), type(type) {}
    explicit ggml_icl_task(const ggml_tensor * output, task_type type) :
        ggml_icl_task(ggml_op_name(output->op), output, type) {}
};

using ggml_icl_tasks = std::vector<std::unique_ptr<ggml_icl_task>>;

template<typename Task, typename... Args>
static Task & ggml_icl_add_task(ggml_icl_tasks & tasks, Args &&... args) {
    auto task = std::make_unique<Task>(std::forward<Args>(args)...);
    auto & result = *task;
    tasks.push_back(std::move(task));
    return result;
}

static constexpr size_t ggml_icl_q8_1_x4_values = 4 * QK8_1;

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

struct ggml_icl_instance;

struct ggml_icl_platform_context {
    ggml_icl_platform_context(cl_platform_id plat, ocl_context ctx, bool has_priority_hints,
            ggml_icl_instance & instance) :
        platform(plat), context(std::move(ctx)), priority_hints(has_priority_hints),
        instance(instance) {}

    cl_platform_id platform;
    ocl_context context;
    bool priority_hints;
    ggml_icl_instance & instance;

    void record_allocation(std::string_view type) const;

    std::unique_ptr<ggml_icl_buffer> make_zerocopy_buffer(cl_command_queue cleanup_queue, size_t size,
            void * host, bool system_svm, bool readonly) const {
        GGML_ASSERT(host);
        if (system_svm) {
            record_allocation("system");
            return std::make_unique<ggml_icl_system_buffer>(host, size);
        }

        auto buffer = std::make_unique<hostptr_cl_mem_buffer>(context.get(), cleanup_queue, size, host, readonly);
        record_allocation("hostptr");
        return buffer;
    }

    ggml_icl_buffer_allocation make_buffer_with_host(cl_command_queue cleanup_queue, size_t size,
            void * host, bool system_svm, size_t host_alignment) const {
        try {
            auto buffer = make_zerocopy_buffer(cleanup_queue, size, host, system_svm, false);
            return { std::move(buffer), { nullptr, clReleaseEvent } };
        } catch (const std::exception & error) {
            if (system_svm) {
                throw;
            }
            GGML_LOG_WARN("ICL: host pointer buffer creation failed, falling back to pinned memory: %s\n", error.what());
        }

        auto buffer = std::make_unique<pinned_cl_mem_buffer>(context.get(), cleanup_queue, size, true, host, host_alignment);
        record_allocation("pinned");
        auto ready = buffer->initialize_from_host(cleanup_queue, host);
        return { std::move(buffer), std::move(ready) };
    }

    ggml_icl_buffer_allocation make_buffer_without_host(cl_command_queue cleanup_queue, cl_svm_mem_flags svm_flags,
            size_t size, size_t host_alignment) const {
        if (svm_flags) {
            try {
                auto buffer = std::make_unique<ggml_icl_svm_buffer>(context.get(), cleanup_queue, svm_flags, size);
                record_allocation("svm");
                return { std::move(buffer), { nullptr, clReleaseEvent } };
            } catch (const std::bad_alloc &) {
                GGML_LOG_WARN("ICL: SVM allocation failed, falling back to a host-backed OpenCL buffer\n");
            }
        }
        auto buffer = std::make_unique<pinned_cl_mem_buffer>(context.get(), cleanup_queue, size, true, nullptr, host_alignment);
        record_allocation("pinned");
        return { std::move(buffer), { nullptr, clReleaseEvent } };
    }
};



struct ggml_icl_device_instance {
    struct intel_hw_configs {
        cl_uint slices = 0;
        cl_uint subslices_per_slice = 0;
        cl_uint eus_per_subslice = 0;
        cl_uint threads_per_eu = 0;
    };

    explicit ggml_icl_device_instance(cl_device_id id);

    cl_device_id id = nullptr;
    std::string name;
    std::string description;
    std::string opencl_version;
    std::string extensions; // space-padded for whole-token matching
    std::optional<cl_uint> ip_version;
    const char * opencl_c_std = nullptr;
    size_t memory = 0;
    size_t max_alloc_size = std::numeric_limits<size_t>::max();
    size_t host_ptr_alignment = 1;
    size_t local_mem_size = 0;
    size_t max_work_group_size = 0;
    std::vector<size_t> max_work_item_sizes;
    cl_svm_mem_flags svm_alloc_flags = 0;
    std::optional<cl_device_svm_capabilities> svm_capabilities;
    std::optional<intel_hw_configs> intel_hw_config;
    bool out_of_order = false;
    bool throttle_hints = false;
    bool host_unified_memory = false;
    bool device_available = false;
    bool compiler_available = false;
    bool linker_available = false;
    bool endian_little = false;
    bool svm_fine_grain_system = false;
    bool enable_zerocopy_host_buffer = false;
    bool integer_dot_product_4x8 = false;
    bool subgroup_size_16 = false;
    bool subgroup_independent_forward_progress = false;
    bool intel_split_work_group_barrier = false;

    size_t get_max_sg_count(size_t sg_size, size_t shared_slm = 0, size_t sg_slm = 0) const {
        GGML_ASSERT(sg_size > 0);
        GGML_ASSERT(max_work_group_size % sg_size == 0);
        size_t max_sg_count = max_work_group_size / sg_size;
        if (intel_hw_config) {
            const auto & hw_config = *intel_hw_config;
            const size_t intel_sg_count = static_cast<size_t>(hw_config.threads_per_eu) * hw_config.eus_per_subslice;
            max_sg_count = std::min(max_sg_count, intel_sg_count);
        }
        if (shared_slm > local_mem_size) {
            return 0;
        }
        if (sg_slm > 0) {
            max_sg_count = std::min(max_sg_count, (local_mem_size - shared_slm) / sg_slm);
        }
        return max_sg_count;
    }

    std::shared_ptr<ggml_icl_platform_context> platform;
    ocl_queue buffer_queue { nullptr, clReleaseCommandQueue };
    ggml_backend_buffer_type buffer_type = {};
    ggml_backend_device device;
    std::map<std::pair<std::string, std::string>, ocl_program> programs;

    cl_context context() const {
        return platform->context.get();
    }

    ocl_program make_source(std::string_view source) const {
        const char * text = source.data();
        const size_t size = source.size();
        cl_int status = CL_SUCCESS;
        ocl_program program { clCreateProgramWithSource(context(), 1, &text, &size, &status), clReleaseProgram };
        if (status != CL_SUCCESS || !program) {
            throw std::runtime_error("clCreateProgramWithSource failed: " + std::to_string(status));
        }
        return program;
    }

    cl_program get_program(const std::string & file, const std::string & options) {
        std::string build_options = std::string("-cl-std=") + opencl_c_std;
        if (!options.empty()) {
            build_options += " " + options;
        }
        if (ip_version) {
            build_options += " -D INTEL_IP_VERSION=" + std::to_string(*ip_version);
        }
        const auto key = std::make_pair(file, build_options);
        const auto cached = programs.find(key);
        if (cached != programs.end()) {
            return cached->second.get();
        }

        const auto source = make_source(get_kernel_file(file));
        std::vector<ocl_program> headers;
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
        cl_int status = clCompileProgram(object, 1, &id, build_options.c_str(), (cl_uint) headers.size(),
                header_ids.empty() ? nullptr : header_ids.data(), header_names.empty() ? nullptr : header_names.data(), nullptr, nullptr);
        const auto compile_log = ggml_icl_build_log(object, id);
        if (status != CL_SUCCESS) {
            throw std::runtime_error("clCompileProgram failed: " + std::to_string(status) + "\n" + compile_log);
        }

        ocl_program linked {
            clLinkProgram(context(), 1, &id, nullptr, 1, &object, nullptr, nullptr, &status), clReleaseProgram,
        };
        const auto link_log = ggml_icl_build_log(linked.get(), id);
        if (status != CL_SUCCESS || !linked) {
            throw std::runtime_error("clLinkProgram failed: " + std::to_string(status) + "\n" + link_log);
        }
        GGML_LOG_INFO("ICL: compiled %s (%s)\n", file.c_str(), build_options.c_str());
        if (!compile_log.empty()) {
            GGML_LOG_INFO("ICL: compiler log:\n%s\n", compile_log.c_str());
        }
        if (!link_log.empty()) {
            GGML_LOG_INFO("ICL: linker log:\n%s\n", link_log.c_str());
        }

        cl_uint kernel_count = 0;
        cl_int kernel_status = clCreateKernelsInProgram(linked.get(), 0, nullptr, &kernel_count);
        if (kernel_status == CL_SUCCESS && kernel_count > 0) {
            std::vector<cl_kernel> raw_kernels(kernel_count, nullptr);
            std::vector<ocl_kernel> kernels;
            kernels.reserve(kernel_count);
            kernel_status = clCreateKernelsInProgram(linked.get(), kernel_count, raw_kernels.data(), nullptr);
            for (auto & kernel : raw_kernels) {
                kernels.emplace_back(kernel, clReleaseKernel);
            }
            if (kernel_status == CL_SUCCESS) {
                const auto query_work_group_info = [this](cl_kernel kernel, cl_kernel_work_group_info param, auto & value) {
                    return clGetKernelWorkGroupInfo(kernel, id, param, sizeof(value), &value, nullptr) == CL_SUCCESS;
                };
                const auto memory_size = [&query_work_group_info](cl_kernel kernel, cl_kernel_work_group_info param) -> std::string {
                    cl_ulong size = 0;
                    return query_work_group_info(kernel, param, size) ? std::to_string(size) + " B" : "n/a";
                };
                for (const auto & kernel : kernels) {
                    size_t name_size = 0;
                    std::string name = "unknown";
                    if (clGetKernelInfo(kernel.get(), CL_KERNEL_FUNCTION_NAME, 0, nullptr, &name_size) == CL_SUCCESS && name_size > 0) {
                        name.resize(name_size);
                        if (clGetKernelInfo(kernel.get(), CL_KERNEL_FUNCTION_NAME, name.size(), name.data(), nullptr) == CL_SUCCESS) {
                            if (!name.empty() && name.back() == '\0') {
                                name.pop_back();
                            }
                        } else {
                            name = "unknown";
                        }
                    }
                    const auto local = memory_size(kernel.get(), CL_KERNEL_LOCAL_MEM_SIZE);
                    const auto private_mem = memory_size(kernel.get(), CL_KERNEL_PRIVATE_MEM_SIZE);
                    std::string intel_memory;
                    if (ip_version) {
#ifndef CL_KERNEL_REGISTER_COUNT_INTEL
                        constexpr cl_kernel_work_group_info CL_KERNEL_REGISTER_COUNT_INTEL = 0x425B;
#endif
                        cl_uint register_count = 0;
                        const std::string registers =
                            query_work_group_info(kernel.get(), CL_KERNEL_REGISTER_COUNT_INTEL, register_count) ?
                            std::to_string(register_count) : "n/a";
#ifndef CL_KERNEL_SPILL_MEM_SIZE_INTEL
                        constexpr cl_kernel_work_group_info CL_KERNEL_SPILL_MEM_SIZE_INTEL = 0x4109;
#endif
                        std::string spill = memory_size(kernel.get(), CL_KERNEL_SPILL_MEM_SIZE_INTEL);
                        intel_memory = ", registers=" + registers + ", spill=" + spill;
                    }
                    GGML_LOG_INFO("ICL: kernel %s memory: local=%s, private/item=%s%s\n",
                            name.c_str(), local.c_str(), private_mem.c_str(), intel_memory.c_str());
                }
            }
        }

        return programs.emplace(key, std::move(linked)).first->second.get();
    }

    ocl_kernel get_kernel(const std::string & file, const char * name, const std::string & options) {
        const cl_program program = get_program(file, options);
        cl_int status = CL_SUCCESS;
        ocl_kernel kernel { clCreateKernel(program, name, &status), clReleaseKernel };
        ggml_icl_check(status, "clCreateKernel");
        return kernel;
    }
};

static size_t ggml_backend_icl_reg_device_count(ggml_backend_reg_t reg);
static ggml_backend_dev_t ggml_backend_icl_reg_device(ggml_backend_reg_t reg, size_t index);

struct ggml_icl_task_dispatch_stats {
    size_t count = 0;
    std::uint64_t time_ns = 0;
};

struct ggml_icl_instance {
    ggml_icl_instance();
    ggml_icl_instance(const ggml_icl_instance &) = delete;
    ggml_icl_instance & operator=(const ggml_icl_instance &) = delete;

    ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        { [](ggml_backend_reg_t) { return "ICL"; }, ggml_backend_icl_reg_device_count, ggml_backend_icl_reg_device, nullptr },
        this,
    };
    std::vector<std::unique_ptr<ggml_icl_device_instance>> devices;
    int profile = [] {
        const char * value = std::getenv("GGML_ICL_PROFILE");
        const auto val = std::clamp(value ? std::atoi(value) : 0, 0, 7);
        printf("profile[%s]=%d(%d)\n", value, val, val&3);
        return val;
    }();
    std::map<std::string_view, ggml_icl_task_dispatch_stats> task_dispatches;
    std::map<std::string_view, size_t> memory_allocations;
    std::mutex memory_allocations_mutex;
    size_t compute_calls = 0;

    void profile_dispatches() {
        if (compute_calls == 0) {
            return;
        }
        std::string line = "ICL " + std::to_string(compute_calls) + " computes:";
        for (const auto & [name, stats] : task_dispatches) {
            line += " " + std::string(name) + "[" + std::to_string(stats.count) + "]";
            if (stats.time_ns > 0) {
                const double avg_us = static_cast<double>(stats.time_ns) / stats.count / 1000.0;
                line += "(" + std::to_string(avg_us) + ")";
            }
        }
        GGML_LOG_INFO("%s\n", line.c_str());
        std::string allocation_line = "ICL memory allocations:";
        bool has_allocations = false;
        {
            std::lock_guard<std::mutex> lock(memory_allocations_mutex);
            for (const auto & [type, count] : memory_allocations) {
                allocation_line += " " + std::string(type) + "[" + std::to_string(count) + "]";
                has_allocations = true;
            }
            memory_allocations.clear();
        }
        if (has_allocations) {
            GGML_LOG_INFO("%s\n", allocation_line.c_str());
        }
        compute_calls = 0;
        task_dispatches.clear();
    }
};

void ggml_icl_platform_context::record_allocation(std::string_view type) const {
    std::lock_guard<std::mutex> lock(instance.memory_allocations_mutex);
    ++instance.memory_allocations[type];
}

struct ggml_icl_device_context {
    ggml_icl_device_context(ggml_icl_instance & inst, ggml_icl_device_instance & dev, ocl_queue q) :
        instance(inst), device(&dev), queue(std::move(q)) {}

    ggml_icl_instance & instance;
    ggml_icl_device_instance * device;
    ocl_queue queue;
    std::mutex ownership_mutex;
};

struct ggml_icl_event {
    cl_context context = nullptr;
    ocl_event event { nullptr, clReleaseEvent };
};

static const char * ggml_icl_input_options(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return "-D INPUT_TYPE=fp32";
        case GGML_TYPE_F16:  return "-D INPUT_TYPE=fp16";
        case GGML_TYPE_BF16: return "-D INPUT_TYPE=bf16";
        default: return nullptr;
    }
}

static const char * ggml_icl_activation_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return "fp32";
        case GGML_TYPE_F16:  return "fp16";
        case GGML_TYPE_BF16: return "bf16";
        default: return nullptr;
    }
}

static std::optional<uint32_t> ggml_icl_get_env_uint(const char * name) {
    const char * const value = std::getenv(name);
    if (!value) {
        return std::nullopt;
    }

    uint32_t result = 0;
    const char * const value_end = value + std::strlen(value);
    const auto [end, error] = std::from_chars(value, value_end, result);
    if (error != std::errc{} || end != value_end) {
        throw std::runtime_error(std::string(name) + " must be a non-negative integer");
    }
    return result;
}

static constexpr size_t ggml_icl_sgrow_k = 256;

static bool ggml_icl_matmul_supported(const ggml_tensor * op) {
    if (!op || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }

    const ggml_tensor * weights = op->src[0];
    const ggml_tensor * input = op->src[1];
    if (!weights || !input || !ggml_icl_matmul_define(weights->type) ||
            !ggml_icl_activation_type(input->type) || op->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t input_size = ggml_element_size(input);
    if (ggml_is_empty(weights) || ggml_is_empty(input) || ggml_is_empty(op) ||
            !ggml_is_contiguous(weights) || input->nb[0] != input_size || !ggml_is_contiguous(op) ||
            input->view_offs % input_size != 0 || input->nb[1] % input_size != 0 ||
            input->nb[2] % input_size != 0 || input->nb[3] % input_size != 0 ||
            input->ne[0] % ggml_icl_sgrow_k != 0 ||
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

static bool ggml_icl_elementwise_rows(const ggml_tensor * tensor, ggml_type type) {
    if (!tensor || tensor->type != type || ggml_is_empty(tensor) || !ggml_icl_input_options(type)) {
        return false;
    }
    const size_t size = ggml_element_size(tensor);
    return tensor->nb[0] == size && tensor->view_offs % size == 0 &&
           tensor->nb[1] % size == 0 && tensor->nb[2] % size == 0 && tensor->nb[3] % size == 0 &&
           tensor->ne[1] <= std::numeric_limits<cl_uint>::max() && tensor->ne[2] <= std::numeric_limits<cl_uint>::max();
}

static bool ggml_icl_glu_supported(const ggml_tensor * op) {
    const ggml_tensor * gate = op->src[0];
    const ggml_tensor * up = op->src[1];
    if (!ggml_icl_elementwise_rows(op, op->type) || !ggml_icl_elementwise_rows(gate, op->type)) {
        return false;
    }
    const auto activation = ggml_get_glu_op(op);
    if (static_cast<unsigned>(activation) >= GGML_GLU_OP_COUNT ||
            ((activation == GGML_GLU_OP_SWIGLU_OAI || activation == GGML_GLU_OP_SWIGLU_CLAMP) &&
             !(ggml_get_op_params_f32(op, 3) >= 0.0f))) {
        return false;
    }
    if (up) {
        return ggml_icl_elementwise_rows(up, op->type) && ggml_are_same_shape(op, gate) && ggml_are_same_shape(op, up);
    }
    return op->ne[0] == gate->ne[0]/2 && op->ne[1] == gate->ne[1] &&
           op->ne[2] == gate->ne[2] && op->ne[3] == gate->ne[3];
}

static bool ggml_icl_clamp_supported(const ggml_tensor * op) {
    return ggml_icl_elementwise_rows(op, op->type) && ggml_icl_elementwise_rows(op->src[0], op->type) && ggml_are_same_shape(op, op->src[0]) &&
           ggml_get_op_params_f32(op, 0) <= ggml_get_op_params_f32(op, 1);
}

static bool ggml_icl_binary_supported(const ggml_tensor * op) {
    const ggml_tensor * lhs = op->src[0];
    const ggml_tensor * rhs = op->src[1];
        if (!ggml_icl_elementwise_rows(op, op->type) || !ggml_icl_elementwise_rows(lhs, op->type) ||
            !ggml_icl_elementwise_rows(rhs, op->type) || !ggml_are_same_shape(op, lhs)) {
        return false;
    }
    if (op->op == GGML_OP_ADD_ID) {
        const ggml_tensor * ids = op->src[2];
        return ids && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
               ids->view_offs % sizeof(int32_t) == 0 && ids->nb[1] % sizeof(int32_t) == 0 &&
               ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] && ids->ne[2] == 1 && ids->ne[3] == 1 &&
               rhs->ne[0] == op->ne[0];
    }
    return (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) && ggml_can_repeat(rhs, op);
}

static bool ggml_icl_overlaps(const ggml_tensor * lhs, const ggml_tensor * rhs) {
    const auto left = reinterpret_cast<uintptr_t>(lhs->data);
    const auto right = reinterpret_cast<uintptr_t>(rhs->data);
    return left <= right ? right - left < ggml_nbytes(lhs) : left - right < ggml_nbytes(rhs);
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

static const ggml_tensor * ggml_icl_storage(const ggml_tensor * tensor) {
    while (tensor->view_src) {
        tensor = tensor->view_src;
    }
    return tensor;
}

static ggml_backend_buffer_t ggml_icl_storage_buffer(const ggml_tensor * tensor, const ggml_tensor * root) {
    return root->buffer ? root->buffer : tensor->buffer;
}

struct ggml_icl_mulmat_params {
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

struct ggml_icl_buffer_arg {
    ggml_icl_buffer * buffer = nullptr;
    size_t offset = 0;
    cl_event ready = nullptr;
};

struct ggml_icl_graph_memory {
    struct access {
        bool icl_allocated = false;
        size_t write_begin = std::numeric_limits<size_t>::max();
        size_t write_end = 0;
        ocl_event ready { nullptr, clReleaseEvent };
    };

    ggml_icl_device_context & ctx;
    struct borrowed_buffer {
        std::unique_ptr<ggml_icl_buffer> buffer;
        ocl_event ready { nullptr, clReleaseEvent };
    };
    std::map<void *, borrowed_buffer> borrowed;
    std::map<ggml_icl_buffer *, access> acquired;
    std::set<ggml_backend_buffer_t> writable_buffers;

    explicit ggml_icl_graph_memory(ggml_icl_device_context & ctx) : ctx(ctx) {}

    void mark_output(const ggml_tensor * tensor) {
        if (const auto buffer = ggml_icl_storage_buffer(tensor, ggml_icl_storage(tensor))) {
            writable_buffers.insert(buffer);
        }
    }

    void prepare_binding(const ggml_tensor * tensor, bool write = false) {
        if (!tensor) {
            return;
        }
        auto [it, first_binding] = bindings.try_emplace(tensor);
        auto & binding = it->second;
        if (first_binding) {
            binding = acquire_tensor(tensor);
        }
        if (write) {
            auto & usage = acquired.at(binding.buffer);
            usage.write_begin = std::min(usage.write_begin, binding.offset);
            usage.write_end = std::max(usage.write_end, binding.offset + ggml_nbytes(tensor));
        }
    }

    ggml_icl_buffer_arg get_binding(const ggml_tensor * tensor) const {
        return tensor ? bindings.at(tensor) : ggml_icl_buffer_arg{};
    }

    void pass_to_cpu() const {
        for (const auto & entry : acquired) {
            const auto & access = entry.second;
            if (access.icl_allocated || access.write_begin < access.write_end) {
                entry.first->pass_to_cpu(ctx.queue.get(), access.write_begin, access.write_end);
            }
        }
    }

private:
    std::map<const ggml_tensor *, ggml_icl_buffer_arg> bindings;

    ggml_icl_buffer_arg acquire_tensor(const ggml_tensor * tensor);
};

void ggml_icl_task::prepare(ggml_icl_graph_memory & memory) {
    for (const auto * input : inputs()) {
        memory.prepare_binding(input);
    }
    for (const auto & request : query_inputs_quantize()) {
        if (!request.activation->quantized) {
            GGML_ASSERT(!request.required);
            memory.prepare_binding(request.activation->tensor);
        }
    }
    memory.prepare_binding(written_output(), true);
}

struct ggml_icl_dispatch {
    ggml_icl_graph_memory & memory;
    ggml_icl_task & task;
    cl_kernel kernel;
    std::vector<cl_event> waits;

    ggml_icl_dispatch(ggml_icl_graph_memory & memory, ggml_icl_task & task, cl_kernel kernel) :
        memory(memory), task(task), kernel(kernel) {
        GGML_ASSERT(kernel);
        for (const auto * dep : task.dependencies) {
            GGML_ASSERT(dep->evt);
            wait_for(dep->evt.get());
        }
    }

    void wait_for(cl_event event) {
        if (event && std::find(waits.begin(), waits.end(), event) == waits.end()) {
            waits.push_back(event);
        }
    }

    template<typename T>
    void arg(cl_uint index, const T & value) const {
        ggml_icl_check(clSetKernelArg(kernel, index, sizeof(value), &value), "clSetKernelArg");
    }

    cl_ulong buffer(cl_uint index, const ggml_icl_buffer_arg & value) {
        if (value.buffer) {
            wait_for(value.ready);
            return value.buffer->bind(kernel, index, value.offset);
        }
        arg(index, cl_mem{});
        return 0;
    }

    cl_ulong buffer(cl_uint index, const ggml_tensor * tensor) {
        return buffer(index, memory.get_binding(tensor));
    }

    void enqueue(cl_uint dimensions, const size_t * global, const size_t * local = nullptr) {
        if (task.evt) {
            waits.assign(1, task.evt.get());
        }
        cl_event output = nullptr;
        auto & ctx = memory.ctx;
        const cl_int status = clEnqueueNDRangeKernel(ctx.queue.get(), kernel, dimensions, nullptr, global, local,
                static_cast<cl_uint>(waits.size()), waits.empty() ? nullptr : waits.data(), &output);
        auto event = ggml_icl_check_event(status, output, "clEnqueueNDRangeKernel");
        if ((ctx.instance.profile & 3) != 0 && !task.first_evt) {
            task.first_evt = std::move(task.evt);
        }
        task.evt = std::move(event);
    }
};

static void ggml_icl_profile_graph(const ggml_icl_tasks & tasks) {
    cl_ulong queued = std::numeric_limits<cl_ulong>::max();
    cl_ulong start = queued;
    cl_ulong end = 0;
    for (const auto & entry : tasks) {
        const auto & task = *entry;
        const cl_event first = task.first_evt ? task.first_evt.get() : task.evt.get();
        cl_ulong task_queued = 0, task_start = 0, task_end = 0;
        if (clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_QUEUED, sizeof(task_queued), &task_queued, nullptr) != CL_SUCCESS ||
            clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, sizeof(task_start), &task_start, nullptr) != CL_SUCCESS ||
            clGetEventProfilingInfo(task.evt.get(), CL_PROFILING_COMMAND_END, sizeof(task_end), &task_end, nullptr) != CL_SUCCESS) {
            GGML_LOG_WARN("ICL: graph event profiling unavailable\n");
            return;
        }
        queued = std::min(queued, task_queued);
        start = std::min(start, task_start);
        end = std::max(end, task_end);
    }
    if (end >= start && start >= queued) {
        GGML_LOG_INFO("ICL: graph (%zu tasks): queued-to-start=%.3f us, start-to-end=%.3f us\n",
                tasks.size(), (start - queued)/1000.0, (end - start)/1000.0);
    } else {
        GGML_LOG_WARN("ICL: graph event profiling unavailable\n");
    }
}


static constexpr cl_uint GGML_ICL_BIAS0 = 0x1;
static constexpr cl_uint GGML_ICL_BIAS1 = 0x2;
static constexpr cl_uint GGML_ICL_SCALE0 = 0x4;
static constexpr cl_uint GGML_ICL_SCALE1 = 0x8;
static constexpr cl_uint GGML_ICL_SCALE0_PER_TOKEN = 0x80;
static constexpr cl_uint GGML_ICL_SCALE1_PER_TOKEN = 0x100;

static cl_ulong ggml_icl_element_offset(const ggml_tensor * tensor, cl_ulong offset) {
    const size_t size = ggml_element_size(tensor);
    if (reinterpret_cast<uintptr_t>(tensor->data) % size != 0 || offset % size != 0) {
        throw std::runtime_error("unaligned elementwise tensor");
    }
    return offset / size;
}

static std::array<cl_ulong, 4> ggml_icl_elementwise_layout(const ggml_tensor * tensor, cl_ulong offset) {
    const size_t size = ggml_element_size(tensor);
    return { ggml_icl_element_offset(tensor, offset), tensor->nb[1] / size, tensor->nb[2] / size, tensor->nb[3] / size };
}

struct ggml_icl_quantize_task final : ggml_icl_task {
    const ggml_tensor * input;
    const ggml_icl_task * producer = this;
    std::unique_ptr<ggml_icl_buffer> packed;
    ocl_kernel kernel { nullptr, clReleaseKernel };

    explicit ggml_icl_quantize_task(const ggml_tensor * input) :
        ggml_icl_task("quantize_q8_1_x4", nullptr, ggml_icl_task::task_type::Quantize), input(input) {}

    void compile_kernel(ggml_icl_device_instance & device) override {
        kernel = device.get_kernel("quantize_q8_1_x4.cl", "quantize_q8_1_x4", ggml_icl_input_options(input->type));
    }

    void allocate_packed(ggml_icl_graph_memory & memory) {
        const size_t blocks_per_row = input->ne[0] / ggml_icl_q8_1_x4_values;
        const size_t rows = ggml_nrows(input);
        auto & ctx = memory.ctx;
        packed = std::make_unique<private_icl_mem_buffer>(ctx.device->context(), ctx.queue.get(),
            rows * blocks_per_row * sizeof(block_q8_1_x4));
    }

    std::vector<const ggml_tensor *> inputs() const override { return { input }; }

    void prepare(ggml_icl_graph_memory & memory) override {
        allocate_packed(memory);
        ggml_icl_task::prepare(memory);
    }

    void submit(ggml_icl_graph_memory & memory) override {
        ggml_icl_dispatch dispatch(memory, *this, kernel.get());
        const auto offset = dispatch.buffer(0, input);
        dispatch.buffer(1, { packed.get(), 0 });
        const size_t input_size = ggml_element_size(input);
        GGML_ASSERT(offset % input_size == 0);
        dispatch.arg(2, std::array<cl_ulong, 4>{ offset / input_size, input->nb[1] / input_size,
                                               input->nb[2] / input_size, input->nb[3] / input_size });
        dispatch.arg(3, static_cast<cl_uint>(input->ne[1]));
        dispatch.arg(4, static_cast<cl_uint>(input->ne[2]));
        const size_t local[] = { 16, 1 };
        const size_t global[] = { size_t(input->ne[0]) / ggml_icl_q8_1_x4_values * local[0], size_t(ggml_nrows(input)) };
        dispatch.enqueue(2, global, local);
    }
};

struct ggml_icl_mulmat_task;
struct ggml_icl_glu_task;

struct sgrow_kernel {
    static constexpr size_t sgsize = 16;
    static constexpr size_t rows_per_group = 4;

    // MmidDual: two subgroups per id, one for each weights tensor
    enum class Mode { Mm, Mmid, MmidDual };

    Mode mode = Mode::Mm;
    size_t ncols = 0;
    size_t ne11 = 0;
    cl_uint cols_per_group = 1;
    size_t mmid_exp_batch = 1;
    size_t k_coop = 1;
    size_t num_subgroups = 1; // per k_coop, along dim 1
    size_t act_share = 0;
    bool support_non_quant = false;
    std::string kernel_file;
    bool noasm = false;
    bool default_ver = true;
    ocl_kernel kernel { nullptr, clReleaseKernel };

    void compile(ggml_icl_device_instance & device, const ggml_icl_mulmat_task & mulmat, bool reduce = false);
    void submit_mm(ggml_icl_graph_memory & memory, ggml_icl_mulmat_task & mulmat) const;
    void submit_mmid(ggml_icl_graph_memory & memory, ggml_icl_task & task, const ggml_icl_mulmat_task & mulmat) const;
    void submit_mmid_dual(ggml_icl_graph_memory & memory, ggml_icl_task & task, const ggml_icl_mulmat_task & mulmat,
                          const ggml_icl_glu_task & glu, const ggml_icl_mulmat_task * up) const;

private:
    struct buffer_offsets {
        cl_ulong weights, output, fuse0, fuse1, ids, input;
    };
    buffer_offsets bind_buffers(ggml_icl_dispatch & dispatch, const ggml_icl_mulmat_task & mulmat) const;
    void bind_mmid_params(ggml_icl_dispatch & dispatch, cl_uint index, const ggml_icl_mulmat_task & mulmat) const;
    void enqueue(ggml_icl_dispatch & dispatch, size_t groups, size_t batches) const;

public:

    sgrow_kernel() = default;

    // num_ids is not used for Mode::Mm
    sgrow_kernel(Mode mode, size_t ncols, size_t ne11, size_t num_ids = 0) : mode(mode), ncols(ncols), ne11(ne11) {
        GGML_ASSERT(ncols % ggml_icl_sgrow_k == 0);
        const bool by_id = mode != Mode::Mm;
        const bool dual = mode == Mode::MmidDual;
        if (by_id) {
            const size_t max_batch = dual ? 16 : 32;
            mmid_exp_batch = std::max<size_t>(1, std::min<size_t>(num_ids, max_batch));
            while (mmid_exp_batch > 1 && num_ids % mmid_exp_batch != 0) {
                --mmid_exp_batch;
            }
            static const auto requested_batch = ggml_icl_get_env_uint("sgrowidbatch");
            if (requested_batch) {
                if (*requested_batch == 0 || num_ids % *requested_batch != 0) {
                    throw std::runtime_error("sgrowidbatch must be a positive divisor of ids->ne[0]");
                }
                mmid_exp_batch = *requested_batch;
            }
        } else {
            for (cl_uint cols = 4; cols > 1; --cols) {
                if (ne11 % cols == 0) {
                    cols_per_group = cols;
                    break;
                }
            }
        }
        static const auto k_coop_env = ggml_icl_get_env_uint("sgrowkcoop");
        k_coop = k_coop_env.value_or(dual ? 1 : 4 / mmid_exp_batch + (4 % mmid_exp_batch != 0));
        if (k_coop == 0) {
            throw std::runtime_error("sgrowkcoop must be greater than zero");
        }
        num_subgroups = dual ? 2 * mmid_exp_batch : mmid_exp_batch;

        static const char * const ver = std::getenv("sgrowver");
        static const bool ver_noasm = ver && std::string_view(ver) == "noasm";
        static const std::string ver_file = std::string("mul_mat_vec_sgrow") + (ver && !ver_noasm ? ver : "") + "_iqk.cl";
        kernel_file = ver_file;
        noasm = ver_noasm;
        default_ver = !ver;
    }

    void configure_act_share(const ggml_icl_device_instance & device, const ggml_tensor * input, const ggml_tensor * output) {
        GGML_ASSERT(mode == Mode::MmidDual);
        act_share = 0;
        static const bool act_share_enabled = [] {
            const char * value = std::getenv("sgrowactshare");
            return !(value && (std::string_view(value) == "false" || std::string_view(value) == "0"));
        }();
        const bool act_shared_device_support = device.ip_version.has_value() && device.intel_split_work_group_barrier;
        if (act_share_enabled && default_ver && act_shared_device_support && ne11 == 1 && k_coop == 1 && mmid_exp_batch > 1) {
            static constexpr size_t act_slice_values = ggml_icl_sgrow_k;
            static constexpr size_t act_slice_bytes = sgsize * (sizeof(cl_int4) + sizeof(cl_float));
            const auto fits = [slm_size = device.local_mem_size](size_t values) {
                return values / act_slice_values * act_slice_bytes <= slm_size;
            };
            if (fits(ncols)) {
                act_share = ncols;
            } else {
                const size_t step = num_subgroups * act_slice_values;
                for (size_t values = step; values < ncols && fits(values); values += step) {
                    act_share = values;
                }
            }
        }
        support_non_quant = act_share != 0 && ggml_icl_activation_type(input->type) &&
                            ggml_is_contiguous(input) && !ggml_icl_overlaps(input, output);
    }

    std::string options(ggml_type weights_type) const {
        std::string result = "-D NUM_K_COOP=" + std::to_string(k_coop) +
                             " -D NUM_COLS=" + std::to_string(cols_per_group) + " -D " +
                             ggml_icl_matmul_define(weights_type);
        if (mode != Mode::Mm) {
            result += " -D MMID_EXP_BATCH=" + std::to_string(mmid_exp_batch);
            result += " -D MUL_MAT_ID=1";
        }
        if (mode == Mode::MmidDual) {
            result += " -D MUL_MAT_ID_DUAL=1";
        }
        if (noasm) {
            result += " -D SGROW_NOASM=1";
        }

        if (act_share != 0) {
            result += " -D MMID_ACT_SHARE=" + std::to_string(act_share);
        }

        return result;
    }
};

static ggml_icl_mulmat_params ggml_icl_make_mulmat_params(const ggml_tensor * mat, cl_uint batch_stride_d, cl_uint fusion_flags) {
    const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * weights = mat->src[0];
    const ggml_tensor * scale = mat->src[by_id ? 3 : 2];
    const auto ncols = static_cast<cl_uint>(weights->ne[0]);
    const auto nrows = static_cast<cl_uint>(weights->ne[1]);
    const auto ne11 = static_cast<cl_uint>(mat->src[1]->ne[1]);
    const auto ne02 = static_cast<cl_uint>(weights->ne[2]);

    const bool row_metadata = ggml_get_type_traits(weights->type)->row_meta_size != 0;
    ggml_icl_mulmat_params params = {
        ncols, row_metadata ? static_cast<cl_uint>(weights->nb[1]) : ncols, ncols, nrows,
        row_metadata ? static_cast<cl_uint>(weights->nb[2]) : ncols * nrows,
        ncols * ne11, batch_stride_d, fusion_flags, 0, 0,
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
    return params;
}

struct ggml_icl_binary_task final : ggml_icl_task {
    ocl_kernel kernel { nullptr, clReleaseKernel };

    explicit ggml_icl_binary_task(const ggml_tensor * output) :
        ggml_icl_task(output, ggml_icl_task::task_type::Binary) {}

    void compile_kernel(ggml_icl_device_instance & device) override {
        kernel = device.get_kernel("elementwise.cl", "icl_binary", ggml_icl_input_options(output->type));
    }

    std::vector<const ggml_tensor *> inputs() const override {
        return { output->src[0], output->src[1], output->op == GGML_OP_ADD_ID ? output->src[2] : nullptr };
    }

    void submit(ggml_icl_graph_memory & memory) override {
        const ggml_tensor * dst = output;
        const ggml_tensor * lhs = dst->src[0];
        const ggml_tensor * rhs = dst->src[1];
        const ggml_tensor * ids = dst->op == GGML_OP_ADD_ID ? dst->src[2] : nullptr;
        ggml_icl_dispatch dispatch(memory, *this, kernel.get());
        const auto lhs_offset = dispatch.buffer(0, lhs);
        const auto rhs_offset = dispatch.buffer(1, rhs);
        const auto out_offset = dispatch.buffer(2, dst);
        const auto ids_offset = dispatch.buffer(3, ids);
        dispatch.arg(4, ggml_icl_elementwise_layout(lhs, lhs_offset));
        dispatch.arg(5, ggml_icl_elementwise_layout(rhs, rhs_offset));
        dispatch.arg(6, ggml_icl_elementwise_layout(dst, out_offset));
        dispatch.arg(7, std::array<cl_ulong, 2>{ ids ? ggml_icl_element_offset(ids, ids_offset) : 0, ids ? ids->nb[1] / sizeof(int32_t) : 0 });
        dispatch.arg(8, std::array<cl_ulong, 4>{ cl_ulong(rhs->ne[0]), cl_ulong(rhs->ne[1]), cl_ulong(rhs->ne[2]), cl_ulong(rhs->ne[3]) });
        dispatch.arg(9, static_cast<cl_uint>(dst->ne[1]));
        dispatch.arg(10, static_cast<cl_uint>(dst->ne[2]));
        dispatch.arg(11, static_cast<cl_uint>(dst->op == GGML_OP_MUL));
        const size_t global[] = { size_t(dst->ne[0]), size_t(ggml_nrows(dst)) };
        dispatch.enqueue(2, global);
    }
};

struct ggml_icl_reduceadd_task final : ggml_icl_task {
    const ggml_tensor * input;
    ocl_kernel kernel { nullptr, clReleaseKernel };

    ggml_icl_reduceadd_task(const ggml_tensor * input, const ggml_tensor * output) :
        ggml_icl_task("reduceadd", output, ggml_icl_task::task_type::ReduceAdd), input(input) {}

    void compile_kernel(ggml_icl_device_instance & device) override {
        kernel = device.get_kernel("elementwise.cl", "icl_reduceadd", ggml_icl_input_options(input->type));
    }

    std::vector<const ggml_tensor *> inputs() const override { return { input }; }

    void submit(ggml_icl_graph_memory & memory) override {
        ggml_icl_dispatch dispatch(memory, *this, kernel.get());
        const auto input_offset = dispatch.buffer(0, input);
        const auto output_offset = dispatch.buffer(1, output);
        dispatch.arg(2, ggml_icl_elementwise_layout(input, input_offset));
        dispatch.arg(3, ggml_icl_elementwise_layout(output, output_offset));
        dispatch.arg(4, static_cast<cl_uint>(input->ne[1]));
        const size_t global[] = { size_t(output->ne[0]), size_t(output->ne[1]) };
        dispatch.enqueue(2, global);
    }
};

struct ggml_icl_glu_task final : ggml_icl_task {
    const ggml_tensor * gate;
    const ggml_tensor * up;
    ggml_glu_op activation;
    bool swapped;
    float alpha;
    float limit;
    bool tiled = false;
    std::unique_ptr<ggml_icl_quantize_task> quantized;
    ocl_kernel kernel { nullptr, clReleaseKernel };

    ggml_icl_glu_task(const ggml_tensor * output, ggml_glu_op op, float clamp_limit,
                      const ggml_tensor * gate_src, const ggml_tensor * up_src) :
        ggml_icl_task(output, ggml_icl_task::task_type::Glu), gate(gate_src), up(up_src), activation(op),
        swapped(!up && ggml_get_op_params_i32(output, 1) != 0),
        alpha(op == GGML_GLU_OP_SWIGLU_CLAMP ? 1.0f : ggml_get_op_params_f32(output, 2)), limit(clamp_limit) {}

    explicit ggml_icl_glu_task(const ggml_tensor * output) :
        ggml_icl_glu_task(output, ggml_get_glu_op(output), ggml_get_op_params_f32(output, 3), output->src[0], output->src[1]) {}

    std::optional<int> configure(ggml_icl_device_instance &) override {
        constexpr size_t lanes = 16;
        constexpr size_t elements_per_lane = 8;
        tiled = output->ne[0] % (lanes * elements_per_lane) == 0;
        return std::nullopt;
    }

    bool try_fuse_output_quantize(std::unique_ptr<ggml_icl_quantize_task> & task, ggml_type type) override {
        if (type != GGML_TYPE_Q8_1_X4 || !tiled || quantized || task->input != output) {
            return false;
        }
        task->producer = this;
        quantized = std::move(task);
        return true;
    }

    void compile_kernel(ggml_icl_device_instance & device) override {
        const char * kernel_name = quantized ? "icl_glu8x16_q8_1_x4" : tiled ? "icl_glu8x16" : "icl_glu";
        kernel = device.get_kernel("glu.cl", kernel_name, ggml_icl_input_options(output->type));
    }

    std::vector<const ggml_tensor *> inputs() const override { return { gate, up }; }
    const ggml_tensor * written_output() const override { return quantized ? nullptr : output; }

    void prepare(ggml_icl_graph_memory & memory) override {
        ggml_icl_task::prepare(memory);
        if (quantized) {
            quantized->allocate_packed(memory);
        }
    }

    void submit(ggml_icl_graph_memory & memory) override {
        static_assert(GGML_GLU_OP_REGLU == 0 && GGML_GLU_OP_GEGLU == 1 && GGML_GLU_OP_SWIGLU == 2 &&
                      GGML_GLU_OP_SWIGLU_OAI == 3 && GGML_GLU_OP_GEGLU_ERF == 4 && GGML_GLU_OP_GEGLU_QUICK == 5 &&
                      GGML_GLU_OP_SWIGLU_CLAMP == 6 && GGML_GLU_OP_COUNT == 7, "ICL GLU kernel enum mismatch");

        const ggml_tensor * dst = output;
        const ggml_tensor * up_tensor = up ? up : gate;
        constexpr size_t lanes = 16;
        constexpr size_t elements_per_lane = 8;
        ggml_icl_dispatch dispatch(memory, *this, kernel.get());
        auto gate_layout = ggml_icl_elementwise_layout(gate, dispatch.buffer(0, gate));
        auto up_layout = ggml_icl_elementwise_layout(up_tensor, dispatch.buffer(1, up_tensor));
        if (!up) {
            (swapped ? gate_layout : up_layout)[0] += dst->ne[0];
        }

        dispatch.arg(3, gate_layout);
        dispatch.arg(4, up_layout);
        cl_uint arg = 5;
        if (quantized) {
            dispatch.buffer(2, { quantized->packed.get(), 0 });
        } else {
            const auto out_offset = dispatch.buffer(2, dst);
            dispatch.arg(arg++, ggml_icl_elementwise_layout(dst, out_offset));
        }
        dispatch.arg(arg++, static_cast<cl_uint>(dst->ne[1]));
        dispatch.arg(arg++, static_cast<cl_uint>(dst->ne[2]));
        dispatch.arg(arg++, static_cast<cl_uint>(activation));
        dispatch.arg(arg++, alpha);
        dispatch.arg(arg, limit);
        const size_t local[] = { lanes, 1 };
        const size_t global[] = { size_t(dst->ne[0]) / (tiled ? elements_per_lane : 1), size_t(ggml_nrows(dst)) };
        dispatch.enqueue(2, global, tiled ? local : nullptr);
    }
};

struct ggml_icl_clamp_task final : ggml_icl_task {
    ocl_kernel kernel { nullptr, clReleaseKernel };

    explicit ggml_icl_clamp_task(const ggml_tensor * output) :
        ggml_icl_task(output, ggml_icl_task::task_type::Clamp) {}

    void compile_kernel(ggml_icl_device_instance & device) override {
        kernel = device.get_kernel("elementwise.cl", "icl_clamp", ggml_icl_input_options(output->type));
    }

    std::vector<const ggml_tensor *> inputs() const override { return { output->src[0] }; }

    void submit(ggml_icl_graph_memory & memory) override {
        const ggml_tensor * dst = output;
        ggml_icl_dispatch dispatch(memory, *this, kernel.get());
        const auto src_offset = dispatch.buffer(0, dst->src[0]);
        const auto out_offset = dispatch.buffer(1, dst);
        dispatch.arg(2, ggml_icl_elementwise_layout(dst->src[0], src_offset));
        dispatch.arg(3, ggml_icl_elementwise_layout(dst, out_offset));
        dispatch.arg(4, static_cast<cl_uint>(dst->ne[1]));
        dispatch.arg(5, static_cast<cl_uint>(dst->ne[2]));
        dispatch.arg(6, ggml_get_op_params_f32(dst, 0));
        dispatch.arg(7, ggml_get_op_params_f32(dst, 1));
        const size_t global[] = { size_t(dst->ne[0]), size_t(ggml_nrows(dst)) };
        dispatch.enqueue(2, global);
    }
};

struct ggml_icl_mulmat_task final : ggml_icl_task {
    const ggml_tensor * mat;
    ggml_icl_activation activation;
    std::array<const ggml_tensor *, 2> fuse {};
    cl_uint fusion_flags = 0;
    sgrow_kernel sgrow;

    ggml_icl_mulmat_task(const ggml_tensor * mat, size_t version) :
        ggml_icl_task(mat, task_type::MulMat), mat(mat), activation { mat->src[1], version } {}

    std::optional<int> configure(ggml_icl_device_instance &) override {
        const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
        sgrow = sgrow_kernel(by_id ? sgrow_kernel::Mode::Mmid : sgrow_kernel::Mode::Mm,
                             mat->src[0]->ne[0], mat->src[1]->ne[1], by_id ? mat->src[2]->ne[0] : 0);
        return std::nullopt;
    }

    std::vector<quantize_request> query_inputs_quantize() override {
        return { { &activation, GGML_TYPE_Q8_1_X4, true } };
    }

    void compile_kernel(ggml_icl_device_instance & device) override {
        sgrow.compile(device, *this);
    }

    std::vector<const ggml_tensor *> inputs() const override {
        const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
        const ggml_tensor * scale = mat->src[by_id ? 3 : 2];
        return { mat->src[0], scale ? scale : fuse[0], fuse[1], by_id ? mat->src[2] : nullptr };
    }

    void submit(ggml_icl_graph_memory & memory) override {
        if (mat->op == GGML_OP_MUL_MAT_ID) {
            sgrow.submit_mmid(memory, *this, *this);
        } else {
            sgrow.submit_mm(memory, *this);
        }
    }
};

struct ggml_icl_moe_down_sum_task final : ggml_icl_task {
    enum class ConfigureError : int { KCoop = first_task_error, ExpertBatch, TooManyExperts, Columns };
    std::unique_ptr<ggml_icl_mulmat_task> down;
    std::unique_ptr<ggml_icl_reduceadd_task> sum;
    sgrow_kernel sgrow;

    ggml_icl_moe_down_sum_task(std::unique_ptr<ggml_icl_mulmat_task> down, std::unique_ptr<ggml_icl_reduceadd_task> sum) :
        ggml_icl_task("moe_down_sum", sum->output, task_type::MoeDownSum), down(std::move(down)), sum(std::move(sum)) {}

    std::optional<int> configure(ggml_icl_device_instance &) override {
        const auto * mat = down->mat;
        GGML_ASSERT(mat->op == GGML_OP_MUL_MAT_ID);
        sgrow = sgrow_kernel(sgrow_kernel::Mode::Mmid, mat->src[0]->ne[0], mat->src[1]->ne[1], mat->src[2]->ne[0]);
        if (sgrow.k_coop != 1) {
            return static_cast<int>(ConfigureError::KCoop);
        }
        if (sgrow.mmid_exp_batch <= 1 || sgrow.mmid_exp_batch != size_t(down->mat->src[2]->ne[0])) {
            return static_cast<int>(ConfigureError::ExpertBatch);
        }
        if (sgrow.mmid_exp_batch > sgrow_kernel::sgsize) {
            return static_cast<int>(ConfigureError::TooManyExperts);
        }
        if (sgrow.cols_per_group != 1) {
            return static_cast<int>(ConfigureError::Columns);
        }
        return std::nullopt;
    }

    std::vector<quantize_request> query_inputs_quantize() override {
        return { { &down->activation, GGML_TYPE_Q8_1_X4, true } };
    }

    std::vector<const ggml_tensor *> inputs() const override { return down->inputs(); }
    void compile_kernel(ggml_icl_device_instance & device) override { sgrow.compile(device, *down, true); }
    void submit(ggml_icl_graph_memory & memory) override { sgrow.submit_mmid(memory, *this, *down); }
};

// GLU(MUL_MAT_ID(gate), MUL_MAT_ID(up)) with a shared input and shared ids
struct ggml_icl_moe_gateup_task final : ggml_icl_task {
    enum class ConfigureError : int {
        Disabled = first_task_error,
        KCoop,
        WorkGroupSize,
    };

    // run separately if they cannot be fused, gate and up have the same fuse
    std::unique_ptr<ggml_icl_mulmat_task> gateup;
    std::unique_ptr<ggml_icl_mulmat_task> gate;
    std::unique_ptr<ggml_icl_mulmat_task> up;
    std::unique_ptr<ggml_icl_glu_task> glu;
    sgrow_kernel sgrow;

    ggml_icl_moe_gateup_task(std::unique_ptr<ggml_icl_mulmat_task> gate_task, std::unique_ptr<ggml_icl_mulmat_task> up_task,
                             std::unique_ptr<ggml_icl_glu_task> glu_task) :
        ggml_icl_task("moe_gateup", glu_task->output, ggml_icl_task::task_type::MoeGateUp),
        gate(std::move(gate_task)), up(std::move(up_task)), glu(std::move(glu_task)) {
        const ggml_tensor * gate_mat = gate->mat;
        const ggml_tensor * up_mat = up->mat;
        GGML_ASSERT(gate_mat->op == GGML_OP_MUL_MAT_ID && up_mat->op == GGML_OP_MUL_MAT_ID);
        GGML_ASSERT(gate_mat->src[1] == up_mat->src[1] && gate_mat->src[2] == up_mat->src[2] && gate_mat->src[3] == up_mat->src[3]);
        GGML_ASSERT(gate_mat->src[0]->type == up_mat->src[0]->type && ggml_are_same_shape(gate_mat->src[0], up_mat->src[0]));
        GGML_ASSERT(gate_mat->src[0]->nb[1] == up_mat->src[0]->nb[1] && gate_mat->src[0]->nb[2] == up_mat->src[0]->nb[2]);
        GGML_ASSERT(ggml_are_same_shape(output, gate_mat) && ggml_is_contiguous(output));
    }

    ggml_icl_moe_gateup_task(std::unique_ptr<ggml_icl_mulmat_task> gateup_task,
                             std::unique_ptr<ggml_icl_glu_task> glu_task) :
        ggml_icl_task("moe_gateup", glu_task->output, ggml_icl_task::task_type::MoeGateUp),
        gateup(std::move(gateup_task)), glu(std::move(glu_task)) {
        GGML_ASSERT(gateup->mat->op == GGML_OP_MUL_MAT_ID);
    }

    static bool is_fusion_enabled() {
        static const bool gateup_enabled = [] {
            const char * value = std::getenv("sgrowgateup");
            return !(value && (std::string_view(value) == "false" || std::string_view(value) == "0"));
        }();
        return gateup_enabled;
    }

    std::optional<int> configure(ggml_icl_device_instance & device) override {
        if (!is_fusion_enabled()) {
            return static_cast<int>(ConfigureError::Disabled);
        }

        const auto * mat = primary().mat;
        sgrow = sgrow_kernel(sgrow_kernel::Mode::MmidDual, mat->src[0]->ne[0], mat->src[1]->ne[1], mat->src[2]->ne[0]);
        sgrow.configure_act_share(device, primary().activation.tensor, output);
        if (sgrow.k_coop != 1) {
            return static_cast<int>(ConfigureError::KCoop);
        }
        if (sgrow_kernel::sgsize * sgrow.num_subgroups > device.max_work_group_size) {
            return static_cast<int>(ConfigureError::WorkGroupSize);
        }
        return std::nullopt;
    }

    ggml_icl_mulmat_task & primary() const { return gateup ? *gateup : *gate; }

    std::vector<quantize_request> query_inputs_quantize() override {
        return { { &primary().activation, GGML_TYPE_Q8_1_X4, !sgrow.support_non_quant } };
    }

    void compile_kernel(ggml_icl_device_instance & device) override {
        sgrow.compile(device, primary());
    }

    std::vector<const ggml_tensor *> inputs() const override {
        auto result = primary().inputs();
        if (up) {
            result.push_back(up->mat->src[0]);
        }
        return result;
    }

    void submit(ggml_icl_graph_memory & memory) override {
        sgrow.submit_mmid_dual(memory, *this, primary(), *glu, up.get());
    }
};

void sgrow_kernel::compile(ggml_icl_device_instance & device, const ggml_icl_mulmat_task & mulmat, bool reduce) {
    auto flags = options(mulmat.mat->src[0]->type);
    if (!mulmat.activation.quantized) {
        GGML_ASSERT(support_non_quant);
        flags += " -D ACT_NOTQUANT_TYPE=";
        flags += ggml_icl_activation_type(mulmat.activation.tensor->type);
    }
    if (reduce) {
        flags += " -D MMID_REDUCE_EXPERTS=1";
    }
    const char * name = mode == Mode::MmidDual ? "mul_mat_id_dual_vec_sgrow_iqk" :
                        mode == Mode::Mmid ? "mul_mat_id_vec_sgrow_iqk" : "mul_mat_vec_sgrow_iqk";
    kernel = device.get_kernel(kernel_file, name, flags);
}

sgrow_kernel::buffer_offsets sgrow_kernel::bind_buffers(ggml_icl_dispatch & dispatch, const ggml_icl_mulmat_task & mulmat) const {
    const bool by_id = mode != Mode::Mm;
    const auto * mat = mulmat.mat;
    const auto * scale = mat->src[by_id ? 3 : 2];
    const auto * packed = mulmat.activation.quantized;
    buffer_offsets offsets {};
    offsets.weights = dispatch.buffer(0, mat->src[0]);
    offsets.input = packed ? dispatch.buffer(1, { packed->packed.get(), 0 }) : dispatch.buffer(1, mat->src[1]);
    offsets.output = dispatch.buffer(2, dispatch.task.output);
    offsets.fuse0 = dispatch.buffer(3, scale ? scale : mulmat.fuse[0]);
    offsets.fuse1 = dispatch.buffer(4, mulmat.fuse[1]);
    if (by_id) {
        offsets.ids = dispatch.buffer(5, mat->src[2]);
    }
    return offsets;
}

void sgrow_kernel::bind_mmid_params(ggml_icl_dispatch & dispatch, cl_uint index, const ggml_icl_mulmat_task & mulmat) const {
    const auto * mat = mulmat.mat;
    const auto & task = dispatch.task;
    const auto nrows = static_cast<cl_uint>(task.output->ne[0]);
    const bool reduce = task.type == ggml_icl_task::task_type::MoeDownSum;
    auto params = ggml_icl_make_mulmat_params(mat, reduce ? nrows : nrows * cl_uint(task.output->ne[1]), mulmat.fusion_flags);
    params.stride_d = nrows;
    const struct {
        ggml_icl_mulmat_params common;
        cl_uint num_experts, ne11, nbi1;
    } kernel_params { params, cl_uint(mat->src[0]->ne[2]), cl_uint(ne11), cl_uint(mat->src[2]->nb[1] / sizeof(int32_t)) };
    dispatch.arg(index, kernel_params);
}

void sgrow_kernel::enqueue(ggml_icl_dispatch & dispatch, size_t groups, size_t batches) const {
    const size_t local[] = { sgsize * k_coop, num_subgroups, 1 };
    const size_t global[] = { size_t(dispatch.task.output->ne[0]) / rows_per_group * local[0], groups, batches };
    dispatch.enqueue(3, global, local);
}

void sgrow_kernel::submit_mm(ggml_icl_graph_memory & memory, ggml_icl_mulmat_task & mulmat) const {
    GGML_ASSERT(mode == Mode::Mm && mulmat.activation.quantized);
    ggml_icl_dispatch dispatch(memory, mulmat, kernel.get());
    const auto offsets = bind_buffers(dispatch, mulmat);
    const auto * weights = mulmat.mat->src[0];
    const auto * input = mulmat.mat->src[1];
    const auto ne02 = cl_uint(weights->ne[2]);
    const auto ne12 = cl_uint(input->ne[2]);
    const auto stride = cl_uint(mulmat.output->ne[0]) * cl_uint(mulmat.output->ne[1]);
    const struct {
        ggml_icl_mulmat_params common;
        cl_uint ne11, ne02, ne12, broadcast2, broadcast3;
    } params { ggml_icl_make_mulmat_params(mulmat.mat, stride, mulmat.fusion_flags), cl_uint(ne11), ne02, ne12,
               ne12 / ne02, cl_uint(input->ne[3] / weights->ne[3]) };
    dispatch.arg(5, params);
    dispatch.arg(6, std::array<cl_ulong, 5>{ offsets.weights, offsets.output, offsets.fuse0, offsets.fuse1, 0 });
    enqueue(dispatch, size_t(ggml_nrows(input)) / cols_per_group, 1);
}

void sgrow_kernel::submit_mmid(ggml_icl_graph_memory & memory, ggml_icl_task & task, const ggml_icl_mulmat_task & mulmat) const {
    GGML_ASSERT(mode == Mode::Mmid && mulmat.activation.quantized);
    ggml_icl_dispatch dispatch(memory, task, kernel.get());
    const auto offsets = bind_buffers(dispatch, mulmat);
    bind_mmid_params(dispatch, 6, mulmat);
    dispatch.arg(7, std::array<cl_ulong, 5>{ offsets.weights, offsets.output, offsets.fuse0, offsets.fuse1, offsets.ids });
    enqueue(dispatch, mulmat.mat->src[2]->ne[0], mulmat.mat->src[1]->ne[2]);
}

void sgrow_kernel::submit_mmid_dual(ggml_icl_graph_memory & memory, ggml_icl_task & task, const ggml_icl_mulmat_task & mulmat,
                                    const ggml_icl_glu_task & glu, const ggml_icl_mulmat_task * up) const {
    GGML_ASSERT(mode == Mode::MmidDual);
    ggml_icl_dispatch dispatch(memory, task, kernel.get());
    auto offsets = bind_buffers(dispatch, mulmat);
    const auto * mat = mulmat.mat;
    const auto * weights = mat->src[0];
    auto second = dispatch.buffer(6, up ? up->mat->src[0] : weights);
    if (!up) {
        offsets.weights += (glu.gate->view_offs / mat->nb[0]) * weights->nb[1];
        second += (glu.up->view_offs / mat->nb[0]) * weights->nb[1];
    }
    bind_mmid_params(dispatch, 7, mulmat);
    const cl_ulong dual_offsets[] = { offsets.weights, offsets.output, offsets.fuse0, offsets.fuse1, offsets.ids, second, offsets.input };
    const size_t count = mulmat.activation.quantized ? 6 : 7;
    ggml_icl_check(clSetKernelArg(kernel.get(), 8, count * sizeof(cl_ulong), dual_offsets), "clSetKernelArg(offsets)");
    dispatch.arg(9, static_cast<cl_uint>(glu.activation));
    dispatch.arg(10, glu.alpha);
    dispatch.arg(11, glu.limit);
    enqueue(dispatch, 2 * size_t(mat->src[2]->ne[0]), mat->src[1]->ne[2]);
}

class ggml_icl_task_planner {
public:
    ggml_icl_task_planner(ggml_icl_device_instance & device, const ggml_cgraph * graph) : device(device), graph(graph) {}

    ggml_icl_tasks build() {
        // Record the version read by each input before fusion removes graph nodes.
        analyze_graph();
        // Build fused candidates and keep the child tasks needed for fallback.
        build_greedy();
        // Split unsupported candidates. Only configured tasks have quantization requests.
        configure_tasks();
        // Bind raw or packed inputs and insert standalone quantizers. Task order is now final.
        resolve_quantization();
        // Link physical buffer accesses and packed producers to the events to wait for.
        build_dependencies();
        // Kernel options depend on the final input and output formats.
        for (const auto & task : tasks) {
            task->compile_kernel(device);
        }
        return std::move(tasks);
    }

private:
    using task_type = ggml_icl_task::task_type;
    using tensor_ref = std::pair<const ggml_tensor *, size_t>;
    struct consumer {
        size_t index;
        ggml_icl_task::quantize_request request;
    };

    ggml_icl_device_instance & device;
    const ggml_cgraph * graph;
    ggml_icl_tasks tasks;
    std::map<const ggml_tensor *, int> node_indices;
    std::vector<std::array<size_t, GGML_MAX_SRC>> versions;
    std::map<tensor_ref, std::vector<consumer>> requests;

    void analyze_graph();
    void build_greedy();
    void configure_tasks();
    void resolve_quantization();
    void build_dependencies();
    bool can_replace_output(size_t producer, const tensor_ref & source) const;
    bool match_swiglu_clamp(int index, const ggml_tensor *& gate, const ggml_tensor *& up, float & limit);
    void fuse_mulmat(int & index, ggml_icl_mulmat_task & task, std::unique_ptr<ggml_icl_reduceadd_task> & reduction);
    int match_moe_gateup(int start, const ggml_tensor *& gate, const ggml_tensor *& up,
                         const ggml_tensor *& bias, const ggml_tensor *& gateup) const;
    void build_moe_gateup(int start, int end, const ggml_tensor * gate, const ggml_tensor * up,
                          const ggml_tensor * bias, const ggml_tensor * gateup);
    void split_moe_gateup(size_t index, int error);
    void split_moe_down_sum(size_t index, int error);
};

void ggml_icl_task_planner::fuse_mulmat(int & index, ggml_icl_mulmat_task & task,
                                        std::unique_ptr<ggml_icl_reduceadd_task> & reduction) {
    const ggml_tensor * mat = task.mat;
    const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
    if (mat->src[by_id ? 3 : 2]) {
        return;
    }

    for (size_t slot = 0; slot < task.fuse.size() && index + 1 < graph->n_nodes; ++slot) {
        const ggml_tensor * prev = task.output;
        const ggml_tensor * next = graph->nodes[index + 1];
        if ((next->op != GGML_OP_ADD && next->op != GGML_OP_ADD_ID && next->op != GGML_OP_MUL) ||
                !ggml_can_fuse(graph, index, { prev->op, next->op }) ||
                !ggml_icl_binary_supported(next) || !ggml_is_contiguous(next)) {
            break;
        }

        const ggml_tensor * rhs = next->src[next->src[0] == prev ? 1 : 0];
        cl_uint flag;
        if (!by_id && next->op == GGML_OP_ADD && ggml_are_same_stride(prev, rhs) && ggml_are_same_shape(prev, rhs)) {
            flag = slot == 0 ? GGML_ICL_BIAS0 : GGML_ICL_BIAS1;
        } else if (by_id && slot == 0 && next->op == GGML_OP_ADD_ID && next->src[0] == prev &&
                next->src[2] == mat->src[2] && ggml_is_contiguous(rhs) && rhs->ne[1] >= mat->src[0]->ne[2]) {
            flag = GGML_ICL_BIAS0;
        } else if (by_id && next->op == GGML_OP_MUL && next->src[0] == prev &&
                (slot == 0 || task.fusion_flags == GGML_ICL_BIAS0) && ggml_is_contiguous(rhs) &&
                rhs->ne[0] == 1 && rhs->ne[1] == next->ne[1] &&
                (rhs->ne[2] == 1 || rhs->ne[2] == next->ne[2]) && rhs->ne[3] == 1) {
            flag = slot == 0 ? GGML_ICL_SCALE0 : GGML_ICL_SCALE1;
            if (rhs->ne[2] > 1) {
                flag |= slot == 0 ? GGML_ICL_SCALE0_PER_TOKEN : GGML_ICL_SCALE1_PER_TOKEN;
            }
        } else {
            break;
        }

        if (ggml_icl_overlaps(next, mat->src[0]) || (by_id && ggml_icl_overlaps(next, mat->src[2])) ||
                ggml_icl_overlaps(next, rhs) || (slot != 0 && ggml_icl_overlaps(next, task.fuse[0]))) {
            break;
        }
        task.fuse[slot] = rhs;
        task.fusion_flags |= flag;
        task.output = next;
        ++index;
        task.output_index = index;
    }

    if (!by_id || task.output != graph->nodes[index] || task.output->ne[1] <= 1 ||
            task.output->ne[1] > graph->n_nodes - index ||
            (task.output->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(graph, index, static_cast<int32_t>(task.output->ne[1]))) {
        return;
    }

    const size_t n_experts = static_cast<size_t>(task.output->ne[1]);
    std::vector<const ggml_tensor *> expert_views(n_experts, nullptr);
    std::vector<bool> added_experts(n_experts, false);
    size_t n_views = 0;
    size_t n_adds = 0;
    int next_index = index + 1;
    const auto find_expert = [&expert_views](const ggml_tensor * tensor) {
        for (size_t expert = 0; expert < expert_views.size(); ++expert) {
            if (expert_views[expert] == tensor) {
                return expert;
            }
        }
        return expert_views.size();
    };

    const ggml_tensor * sum = nullptr;
    int last_add_index = -1;

    for (; next_index < graph->n_nodes && (n_views < n_experts || n_adds < n_experts - 1); ++next_index) {
        const ggml_tensor * node = graph->nodes[next_index];
        if (ggml_icl_is_metadata_op(node->op)) {
            if (node->op != GGML_OP_VIEW || node->view_src != task.output ||
                    node->ne[0] != task.output->ne[0] || node->ne[1] != task.output->ne[2] ||
                    node->ne[2] != 1 || node->ne[3] != 1 || node->nb[1] != task.output->nb[2] ||
                    task.output->nb[1] == 0 || node->view_offs % task.output->nb[1] != 0 ||
                    (node->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(graph, next_index) != 1) {
                return;
            }

            const size_t expert = node->view_offs / task.output->nb[1];
            if (expert >= n_experts || expert_views[expert] != nullptr) {
                return;
            }
            expert_views[expert] = node;
            ++n_views;
            continue;
        }

        const ggml_tensor * add = node;
        if (add->op != GGML_OP_ADD || !ggml_icl_binary_supported(add) || !ggml_is_contiguous(add) ||
                add->ne[0] != task.output->ne[0] || add->ne[1] != task.output->ne[2] ||
                add->ne[2] != 1 || add->ne[3] != 1) {
            return;
        }

        if (sum == nullptr) {
            const size_t expert0 = find_expert(add->src[0]);
            const size_t expert1 = find_expert(add->src[1]);
            if (expert0 == n_experts || expert1 == n_experts || expert0 == expert1) {
                return;
            }
            added_experts[expert0] = true;
            added_experts[expert1] = true;
        } else {
            const ggml_tensor * expert_view = add->src[0] == sum ? add->src[1] :
                                              add->src[1] == sum ? add->src[0] : nullptr;
            const size_t expert = find_expert(expert_view);
            if (!expert_view || expert == n_experts || added_experts[expert]) {
                return;
            }
            added_experts[expert] = true;
        }

        sum = add;
        last_add_index = next_index;
        ++n_adds;
        if (n_adds < n_experts - 1 && !ggml_node_has_n_uses(graph, next_index, 1)) {
            return;
        }
    }

    if (n_views != n_experts || n_adds != n_experts - 1 ||
            std::find(added_experts.begin(), added_experts.end(), false) != added_experts.end()) {
        return;
    }

    if (ggml_icl_overlaps(sum, mat->src[0]) || ggml_icl_overlaps(sum, mat->src[2]) ||
            (task.fuse[0] && ggml_icl_overlaps(sum, task.fuse[0])) || (task.fuse[1] && ggml_icl_overlaps(sum, task.fuse[1]))) {
        return;
    }

    reduction = std::make_unique<ggml_icl_reduceadd_task>(task.output, sum);
    reduction->output_index = last_add_index;
    index = last_add_index;
}

using ggml_icl_chain = std::vector<ggml_tensor *>;
static constexpr int ggml_icl_chain_window = 64;

static bool ggml_icl_find_glu_chain(const ggml_cgraph * graph, const std::map<const ggml_tensor *, int> & index,
        int glu_index, ggml_icl_chain & chain);
static bool ggml_icl_internal_node(const ggml_cgraph * graph, int index, int32_t uses);

static bool ggml_icl_moe_gateup_views_disjoint(const ggml_tensor * mat, const ggml_tensor * gate, const ggml_tensor * up) {
    if (!mat || !gate || !up || gate->op != GGML_OP_VIEW || up->op != GGML_OP_VIEW ||
            gate->view_src != mat || up->view_src != mat ||
            gate->src[0] != mat || up->src[0] != mat || !ggml_are_same_shape(gate, up) ||
            gate->ne[0] <= 0 || gate->ne[0] > std::numeric_limits<int64_t>::max() / 2 ||
            mat->ne[0] != 2 * gate->ne[0] || mat->ne[1] != gate->ne[1] ||
            mat->ne[2] != gate->ne[2] || mat->ne[3] != gate->ne[3] ||
            !ggml_icl_elementwise_rows(gate, GGML_TYPE_F32) || !ggml_icl_elementwise_rows(up, GGML_TYPE_F32)) {
        return false;
    }

    const size_t element_size = ggml_element_size(mat);
    const size_t row_size = ggml_row_size(mat->type, gate->ne[0]);
    if (mat->nb[0] != element_size || row_size > std::numeric_limits<size_t>::max() / 2 ||
            mat->nb[1] != 2 * row_size || gate->nb[0] != mat->nb[0] || up->nb[0] != mat->nb[0] ||
            gate->nb[1] != mat->nb[1] || up->nb[1] != mat->nb[1] ||
            gate->nb[2] != mat->nb[2] || up->nb[2] != mat->nb[2] ||
            gate->nb[3] != mat->nb[3] || up->nb[3] != mat->nb[3]) {
        return false;
    }

    return (gate->view_offs == 0 && up->view_offs == row_size) ||
           (up->view_offs == 0 && gate->view_offs == row_size);
}

// returns the index of the GLU if the glu chain at start can run as one moe_gateup task, otherwise -1
int ggml_icl_task_planner::match_moe_gateup(int start, const ggml_tensor *& gate, const ggml_tensor *& up,
                        const ggml_tensor *& bias, const ggml_tensor *& gateup) const {
    gateup = nullptr;
    if (graph->nodes[start]->op != GGML_OP_MUL_MAT_ID) {
        return -1;
    }

    const ggml_tensor * mat = graph->nodes[start];
    const int merged_end = std::min(graph->n_nodes, start + 2 * ggml_icl_chain_window);
    for (int end = start + 1; end < merged_end; ++end) {
        const ggml_tensor * glu = graph->nodes[end];
        if (glu->op != GGML_OP_GLU || !glu->src[1]) {
            continue;
        }
        const ggml_tensor * gate_view = glu->src[0];
        const ggml_tensor * up_view = glu->src[1];
        // the graph may repeat nodes, so search the views only between start and the GLU
        int gate_index = -1;
        int up_index = -1;
        bool only_metadata_between = true;
        for (int i = start + 1; only_metadata_between && i < end; ++i) {
            if (graph->nodes[i] == gate_view) {
                gate_index = i;
            } else if (graph->nodes[i] == up_view) {
                up_index = i;
            } else {
                only_metadata_between = ggml_icl_is_metadata_op(graph->nodes[i]->op);
            }
        }
        if (!ggml_icl_matmul_supported(mat) || !ggml_icl_glu_supported(glu) || !ggml_is_contiguous(glu) ||
                !ggml_icl_moe_gateup_views_disjoint(mat, gate_view, up_view) ||
                !only_metadata_between || gate_index < 0 || up_index < 0 ||
                !ggml_icl_internal_node(graph, start, 2) ||
                !ggml_icl_internal_node(graph, gate_index, 1) ||
                !ggml_icl_internal_node(graph, up_index, 1) ||
                gate_view->ne[0] % static_cast<int64_t>(sgrow_kernel::rows_per_group) != 0) {
            continue;
        }
        gate = gate_view;
        up = up_view;
        bias = nullptr;
        gateup = mat;
        return end;
    }

    // 2 MUL_MAT_ID, up to 2 ADD_ID and the GLU
    int end = start + 2;
    while (end < graph->n_nodes && end < start + 4 && graph->nodes[end]->op != GGML_OP_GLU) {
        ++end;
    }
    ggml_icl_chain chain;
    if (end >= graph->n_nodes || !ggml_icl_find_glu_chain(graph, node_indices, end, chain) ||
            chain.size() != size_t(end - start + 1) || !std::equal(chain.begin(), chain.end(), graph->nodes + start)) {
        return -1;
    }

    const ggml_tensor * glu = graph->nodes[end];
    const ggml_tensor * gate_add = glu->src[0]->op == GGML_OP_ADD_ID ? glu->src[0] : nullptr;
    const ggml_tensor * up_add = glu->src[1]->op == GGML_OP_ADD_ID ? glu->src[1] : nullptr;
    gate = gate_add ? gate_add->src[0] : glu->src[0];
    up = up_add ? up_add->src[0] : glu->src[1];

    if (!ggml_icl_matmul_supported(gate) || !ggml_icl_matmul_supported(up) ||
            !ggml_icl_glu_supported(glu) || !ggml_is_contiguous(glu) ||
            gate->src[1] != up->src[1] || gate->src[2] != up->src[2] || gate->src[3] != up->src[3] ||
            gate->src[0]->type != up->src[0]->type || !ggml_are_same_shape(gate->src[0], up->src[0])) {
        return -1;
    }

    // the kernel applies one bias to both gate and up
    bias = gate_add ? gate_add->src[1] : nullptr;
    if (bias != (up_add ? up_add->src[1] : nullptr)) {
        return -1;
    }
    const int second = start + (bias ? 2 : 1);
    if (versions[start][1] != versions[second][1] || versions[start][2] != versions[second][2] ||
            versions[start][3] != versions[second][3] || (bias && versions[start + 1][1] != versions[second + 1][1])) {
        return -1;
    }
    if (bias && (gate->src[3] || !ggml_icl_binary_supported(gate_add) || !ggml_icl_binary_supported(up_add) ||
            !ggml_is_contiguous(bias) || bias->ne[1] < gate->src[0]->ne[2])) {
        return -1;
    }

    // glu->src are written only if the task is split
    for (const ggml_tensor * src : { (const ggml_tensor *) gate->src[0], (const ggml_tensor *) up->src[0],
                                     (const ggml_tensor *) gate->src[2], (const ggml_tensor *) gate->src[3], bias }) {
        if (src && (ggml_icl_overlaps(glu, src) || ggml_icl_overlaps(glu->src[0], src) || ggml_icl_overlaps(glu->src[1], src))) {
            return -1;
        }
    }
    return end;
}

void ggml_icl_task_planner::analyze_graph() {
    versions.resize(graph->n_nodes);
    std::vector<int> writes;
    for (int index = 0; index < graph->n_nodes; ++index) {
        const auto * node = graph->nodes[index];
        node_indices.emplace(node, index);
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_icl_is_metadata_op(node->op) || ggml_is_empty(node)) {
            continue;
        }
        for (int slot = 0; slot < GGML_MAX_SRC; ++slot) {
            const auto * input = node->src[slot];
            if (!input) {
                continue;
            }
            for (auto it = writes.rbegin(); it != writes.rend(); ++it) {
                if (ggml_icl_overlaps(input, graph->nodes[*it])) {
                    versions[index][slot] = size_t(*it) + 1;
                    break;
                }
            }
        }
        writes.push_back(index);
    }
}

void ggml_icl_task_planner::build_dependencies() {
    struct access {
        const ggml_icl_task * writer = nullptr;
        std::set<const ggml_icl_task *> readers;
    };
    std::map<uintptr_t, access> ranges;
    const auto ensure_access_boundary = [&](uintptr_t address) {
        const auto next = ranges.lower_bound(address);
        if (next != ranges.end() && next->first == address) {
            return next;
        }
        return ranges.emplace_hint(next, address, next == ranges.begin() ? access{} : std::prev(next)->second);
    };
    const auto get_tensor_access_range = [&](const ggml_tensor * tensor) {
        const auto begin = reinterpret_cast<uintptr_t>(tensor->data);
        const size_t bytes = ggml_nbytes(tensor);
        if (!begin || bytes > std::numeric_limits<uintptr_t>::max() - begin) {
            throw std::runtime_error("invalid tensor address range");
        }
        const auto first = ensure_access_boundary(begin);
        return std::make_pair(first, ensure_access_boundary(begin + bytes));
    };
    const auto link = [&](std::set<const ggml_icl_task *> & dependencies, ggml_icl_task & task, const ggml_tensor * tensor, bool write = false) {
        if (!tensor) {
            return;
        }
        const auto [first, last] = get_tensor_access_range(tensor);
        for (auto it = first; it != last; ++it) {
            auto & range = it->second;
            if (range.writer) {
                dependencies.insert(range.writer);
            }
            if (write) {
                dependencies.insert(range.readers.begin(), range.readers.end());
                range = { &task, {} };
            } else {
                range.readers.insert(&task);
            }
        }
    };

    for (const auto & task : tasks) {
        std::set<const ggml_icl_task *> dependencies;
        for (const auto * input : task->inputs()) {
            link(dependencies, *task, input);
        }
        for (const auto & request : task->query_inputs_quantize()) {
            const auto & activation = *request.activation;
            if (activation.quantized) {
                dependencies.insert(activation.quantized->producer);
            } else {
                GGML_ASSERT(!request.required);
                link(dependencies, *task, activation.tensor);
            }
        }
        link(dependencies, *task, task->written_output(), true);
        dependencies.erase(task.get());
        task->dependencies.assign(dependencies.begin(), dependencies.end());
    }
}

bool ggml_icl_task_planner::match_swiglu_clamp(int index, const ggml_tensor *& gate, const ggml_tensor *& up, float & limit) {
    const auto * glu = graph->nodes[index];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || !glu->src[1] || glu->src[0] == glu->src[1]) {
        return false;
    }
    const auto find_clamp = [&](int slot) {
        const auto * tensor = glu->src[slot];
        const int origin = static_cast<int>(versions[index][slot]) - 1;
        if (tensor->op != GGML_OP_CLAMP || origin < 0 || graph->nodes[origin] != tensor || !ggml_icl_internal_node(graph, origin, 1)) {
            return tasks.end();
        }
        for (int middle = origin + 1; middle < index; ++middle) {
            const auto * node = graph->nodes[middle];
            if (ggml_icl_overlaps(node, tensor->src[0])) {
                return tasks.end();
            }
            for (const auto * src : node->src) {
                if (src && ggml_icl_overlaps(src, tensor)) {
                    return tasks.end();
                }
            }
        }
        return std::find_if(tasks.begin(), tasks.end(), [&](const auto & task) {
            return task->type == task_type::Clamp && task->output_index == origin;
        });
    };
    const auto gate_task = find_clamp(0);
    const auto up_task = find_clamp(1);
    if (gate_task == tasks.end() || up_task == tasks.end()) {
        return false;
    }
    const auto * gate_clamp = glu->src[0];
    const auto * up_clamp = glu->src[1];
    const float gate_min = ggml_get_op_params_f32(gate_clamp, 0);
    const float gate_max = ggml_get_op_params_f32(gate_clamp, 1);
    const float up_min = ggml_get_op_params_f32(up_clamp, 0);
    const float up_max = ggml_get_op_params_f32(up_clamp, 1);
    if (gate_min > -std::numeric_limits<float>::max() || up_min != -up_max || gate_max != up_max || !(gate_max > 1e-6f) ||
            !ggml_icl_elementwise_rows(gate_clamp->src[0], glu->type) || !ggml_icl_elementwise_rows(up_clamp->src[0], glu->type) ||
            !ggml_are_same_shape(glu, gate_clamp->src[0]) || !ggml_are_same_shape(glu, up_clamp->src[0])) {
        return false;
    }
    gate = gate_clamp->src[0];
    up = up_clamp->src[0];
    limit = gate_max;
    const auto first = std::min(gate_task, up_task);
    tasks.erase(std::max(gate_task, up_task));
    tasks.erase(first);
    return true;
}

void ggml_icl_task_planner::build_moe_gateup(int start, int end, const ggml_tensor * gate, const ggml_tensor * up,
                                             const ggml_tensor * bias, const ggml_tensor * gateup) {
    auto glu = std::make_unique<ggml_icl_glu_task>(graph->nodes[end]);
    glu->output_index = end;
    if (gateup) {
        auto mat = std::make_unique<ggml_icl_mulmat_task>(gateup, versions[start][1]);
        mat->output_index = start;
        ggml_icl_add_task<ggml_icl_moe_gateup_task>(tasks, std::move(mat), std::move(glu));
        return;
    }
    const auto make_mulmat = [&](const ggml_tensor * mat, const ggml_tensor * dst) {
        const int index = graph->nodes[start] == mat ? start : start + (bias ? 2 : 1);
        auto mulmat = std::make_unique<ggml_icl_mulmat_task>(mat, versions[index][1]);
        if (bias) {
            mulmat->fuse[0] = bias;
            mulmat->fusion_flags = GGML_ICL_BIAS0;
        }
        mulmat->output = dst;
        mulmat->output_index = index + (bias ? 1 : 0);
        return mulmat;
    };
    auto gate_task = make_mulmat(gate, glu->gate);
    auto up_task = make_mulmat(up, glu->up);
    ggml_icl_add_task<ggml_icl_moe_gateup_task>(tasks, std::move(gate_task), std::move(up_task), std::move(glu));
}

void ggml_icl_task_planner::build_greedy() {
    for (int index = 0; index < graph->n_nodes; ++index) {
        const ggml_tensor * node = graph->nodes[index];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_icl_is_metadata_op(node->op) || ggml_is_empty(node)) {
            continue;
        }

        const ggml_tensor * moe_gate = nullptr;
        const ggml_tensor * moe_up = nullptr;
        const ggml_tensor * moe_bias = nullptr;
        const ggml_tensor * moe_gateup = nullptr;
        const int moe_end = match_moe_gateup(index, moe_gate, moe_up, moe_bias, moe_gateup);

        if (moe_end >= 0) {
            build_moe_gateup(index, moe_end, moe_gate, moe_up, moe_bias, moe_gateup);
            index = moe_end;
        } else if (ggml_icl_matmul_supported(node)) {
            auto mulmat = std::make_unique<ggml_icl_mulmat_task>(node, versions[index][1]);
            mulmat->output_index = index;
            std::unique_ptr<ggml_icl_reduceadd_task> reduction;
            fuse_mulmat(index, *mulmat, reduction);
            if (reduction) {
                ggml_icl_add_task<ggml_icl_moe_down_sum_task>(tasks, std::move(mulmat), std::move(reduction));
            } else {
                tasks.push_back(std::move(mulmat));
            }
        } else if (ggml_icl_binary_supported(node)) {
            ggml_icl_add_task<ggml_icl_binary_task>(tasks, node);
        } else if (node->op == GGML_OP_GLU && ggml_icl_glu_supported(node)) {
            const ggml_tensor * gate = nullptr;
            const ggml_tensor * up = nullptr;
            float limit = 0.0f;
            if (match_swiglu_clamp(index, gate, up, limit)) {
                ggml_icl_add_task<ggml_icl_glu_task>(tasks, node, GGML_GLU_OP_SWIGLU_CLAMP, limit, gate, up);
            } else {
                ggml_icl_add_task<ggml_icl_glu_task>(tasks, node);
            }
        } else if (node->op == GGML_OP_CLAMP && ggml_icl_clamp_supported(node)) {
            ggml_icl_add_task<ggml_icl_clamp_task>(tasks, node);
        } else {
            throw std::runtime_error(std::string("unsupported operation ") + ggml_op_name(node->op));
        }
        tasks.back()->output_index = index;
    }
}

void ggml_icl_task_planner::split_moe_gateup(size_t index, int error) {
    auto & moe = static_cast<ggml_icl_moe_gateup_task &>(*tasks[index]);
    if (error != static_cast<int>(ggml_icl_moe_gateup_task::ConfigureError::Disabled)) {
        GGML_LOG_INFO("ICL: unfusing %s (configure error %d)\n", moe.name, error);
    }
    auto glu = std::move(moe.glu);
    if (moe.gateup) {
        auto gateup = std::move(moe.gateup);
        tasks[index] = std::move(gateup);
    } else {
        auto first = std::move(moe.gate);
        auto second = std::move(moe.up);
        if (first->output_index > second->output_index) {
            std::swap(first, second);
        }
        tasks[index] = std::move(first);
        ++index;
        tasks.insert(tasks.begin() + index, std::move(second));
    }
    tasks.insert(tasks.begin() + index + 1, std::move(glu));
}

void ggml_icl_task_planner::split_moe_down_sum(size_t index, int error) {
    auto & moe = static_cast<ggml_icl_moe_down_sum_task &>(*tasks[index]);
    GGML_LOG_INFO("ICL: unfusing %s (configure error %d)\n", moe.name, error);
    auto down = std::move(moe.down);
    auto sum = std::move(moe.sum);
    tasks[index] = std::move(down);
    tasks.insert(tasks.begin() + index + 1, std::move(sum));
}

void ggml_icl_task_planner::configure_tasks() {
    for (size_t task_index = 0; task_index < tasks.size();) {
        ggml_icl_task & task = *tasks[task_index];
        const auto error = task.configure(device);
        if (!error) {
            for (const auto & request : task.query_inputs_quantize()) {
                const auto & activation = *request.activation;
                requests[{ activation.tensor, activation.version }].push_back({ task_index, request });
            }
            ++task_index;
            continue;
        }

        // Retry the same index after the first child replaces the fused task.
        GGML_ASSERT(*error >= ggml_icl_task::first_task_error);
        switch (task.type) {
            case task_type::MoeGateUp:
                split_moe_gateup(task_index, *error);
                break;
            case task_type::MoeDownSum:
                split_moe_down_sum(task_index, *error);
                break;
            default:
                GGML_ASSERT(false);
        }
    }
}

bool ggml_icl_task_planner::can_replace_output(size_t producer, const tensor_ref & source) const {
    // A fused producer writes only packed data. Check original uses before checking aliases.
    const auto * tensor = source.first;
    const int origin = tasks[producer]->output_index;
    int32_t uses = 0;
    for (int index = origin + 1; index < graph->n_nodes; ++index) {
        const auto * node = graph->nodes[index];
        if (ggml_icl_is_metadata_op(node->op)) {
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_icl_overlaps(tensor, node)) {
                return false;
            }
            continue;
        }
        if (node->src[1] == tensor && versions[index][1] == source.second &&
                (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) {
            ++uses;
        }
    }
    if (!ggml_node_has_n_uses(graph, origin, uses)) {
        return false;
    }
    for (size_t index = producer + 1; index < tasks.size(); ++index) {
        const auto & task = tasks[index];
        for (const auto * input : task->inputs()) {
            if (input && ggml_icl_overlaps(tensor, input)) {
                return false;
            }
        }
        for (const auto & request : task->query_inputs_quantize()) {
            const auto & activation = *request.activation;
            if ((activation.tensor != tensor || activation.version != source.second) && ggml_icl_overlaps(tensor, activation.tensor)) {
                return false;
            }
        }
        const auto * output = task->output;
        if (ggml_is_contiguous(output) && output->data == tensor->data && ggml_nbytes(output) >= ggml_nbytes(tensor)) {
            break;
        }
    }
    return true;
}

void ggml_icl_task_planner::resolve_quantization() {
    std::map<tensor_ref, size_t> producers;
    for (size_t index = 0; index < tasks.size(); ++index) {
        const auto & task = tasks[index];
        producers[{ task->output, size_t(task->output_index) + 1 }] = index;
    }
    std::multimap<size_t, std::unique_ptr<ggml_icl_quantize_task>> insertions;
    for (const auto & [source, consumers] : requests) {
        const auto producer = producers.find(source);
        const auto type = consumers.front().request.type;
        // Try producer fusion even when all consumers can read raw data.
        const bool compatible = std::all_of(consumers.begin(), consumers.end(), [type](const consumer & entry) {
            return !entry.request.nofuse && entry.request.type == type;
        });
        if (compatible && producer != producers.end() && producer->second < consumers.front().index && can_replace_output(producer->second, source)) {
            auto quantize = std::make_unique<ggml_icl_quantize_task>(source.first);
            auto * result = quantize.get();
            if (tasks[producer->second]->try_fuse_output_quantize(quantize, type)) {
                GGML_ASSERT(!quantize);
                for (const auto & entry : consumers) {
                    entry.request.activation->quantized = result;
                }
                continue;
            }
        }
        std::set<ggml_type> required;
        for (const auto & entry : consumers) {
            if (entry.request.required) {
                required.insert(entry.request.type);
            }
        }
        for (const auto format : required) {
            GGML_ASSERT(format == GGML_TYPE_Q8_1_X4);
            auto quantize = std::make_unique<ggml_icl_quantize_task>(source.first);
            size_t first = tasks.size();
            for (const auto & entry : consumers) {
                if (entry.request.type == format) {
                    first = std::min(first, entry.index);
                    entry.request.activation->quantized = quantize.get();
                }
            }
            insertions.emplace(first, std::move(quantize));
        }
    }
    // Insert from the end to keep earlier consumer indices valid.
    for (auto it = insertions.rbegin(); it != insertions.rend(); ++it) {
        tasks.insert(tasks.begin() + it->first, std::move(it->second));
    }
}

static void ggml_icl_submit_tasks(ggml_icl_graph_memory & memory, ggml_icl_tasks & tasks, const ggml_icl_task *& current) {
    for (const auto & task : tasks) {
        current = task.get();
        task->submit(memory);
    }
    current = nullptr;
}

static ggml_status ggml_icl_compute_tasks(ggml_icl_device_context & ctx, ggml_icl_tasks & tasks) {
    if (tasks.empty()) {
        return GGML_STATUS_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(ctx.ownership_mutex);
    ggml_icl_graph_memory memory(ctx);
    const ggml_icl_task * current = nullptr;
    try {
        if (!ctx.device->svm_fine_grain_system) {
            for (const auto & task : tasks) {
                if (const auto * output = task->written_output()) {
                    memory.mark_output(output);
                }
            }
        }
        for (const auto & task : tasks) {
            current = task.get();
            task->prepare(memory);
        }
        ggml_icl_submit_tasks(memory, tasks, current);
        std::vector<cl_event> events;
        events.reserve(tasks.size());
        for (const auto & task : tasks) {
            GGML_ASSERT(task->evt);
            events.push_back(task->evt.get());
        }
        ggml_icl_check(clWaitForEvents(static_cast<cl_uint>(events.size()), events.data()), "clWaitForEvents(graph)");
        memory.pass_to_cpu();
        if ((ctx.instance.profile & 3) >= 2) {
            ggml_icl_profile_graph(tasks);
        }
        for (const auto & task : tasks) {
            auto & stats = ctx.instance.task_dispatches[task->name];
            ++stats.count;
            if ((ctx.instance.profile & 3) != 0) {
                const cl_event first = task->first_evt ? task->first_evt.get() : task->evt.get();
                cl_ulong start = 0;
                cl_ulong end = 0;
                if (clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr) == CL_SUCCESS &&
                    clGetEventProfilingInfo(task->evt.get(), CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr) == CL_SUCCESS &&
                    end >= start) {
                    stats.time_ns += end - start;
                }
            }
        }
    } catch (const std::exception & error) {
        clFinish(ctx.queue.get());
        try {
            memory.pass_to_cpu();
        } catch (const std::exception & restore_error) {
            GGML_LOG_ERROR("ICL: unable to restore CPU buffer ownership: %s\n", restore_error.what());
        }
        GGML_LOG_ERROR("ICL: %s failed: %s\n", current ? current->name : "graph sync", error.what());
        return GGML_STATUS_FAILED;
    }
    if (++ctx.instance.compute_calls == 5000) {
        ctx.instance.profile_dispatches();
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_icl_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    try {
        auto * ctx = static_cast<ggml_icl_device_context *>(backend->context);
        auto tasks = ggml_icl_task_planner(*ctx->device, graph).build();
        return ggml_icl_compute_tasks(*ctx, tasks);
    } catch (const std::exception & error) {
        GGML_LOG_ERROR("ICL: task planning failed: %s\n", error.what());
        return GGML_STATUS_FAILED;
    }
}

static bool ggml_icl_is_src_of(const ggml_tensor * dst, const ggml_tensor * src) {
    const auto base = [](const ggml_tensor * tensor) { return tensor->view_src ? tensor->view_src : tensor; };
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (dst->src[s] == src) {
            return true;
        }
        if (ggml_icl_is_metadata_op(dst->op) || ggml_icl_is_metadata_op(src->op)) {
            continue;
        }
        if (dst->src[s] && base(dst->src[s]) == base(src)) {
            return true;
        }
        if (src->src[s] && base(dst) == base(src->src[s])) {
            return true;
        }
    }
    return base(dst) == base(src);
}

static bool ggml_icl_internal_node(const ggml_cgraph * graph, int index, int32_t uses) {
    return ggml_node_get_use_count(graph, index) == uses && !(graph->nodes[index]->flags & GGML_TENSOR_FLAG_OUTPUT);
}

// MUL_MAT_ID, optional ADD_ID, MUL, one VIEW per expert and the ADDs that sum them
static bool ggml_icl_find_down_chain(const ggml_cgraph * graph, int start, ggml_icl_chain & chain) {
    ggml_tensor * mat = graph->nodes[start];
    if (mat->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const int last = std::min(graph->n_nodes, start + 1 + ggml_icl_chain_window);
    const auto find = [&](int from, const auto & match) {
        for (int i = from; i < last; ++i) {
            if (match(graph->nodes[i])) {
                return i;
            }
        }
        return -1;
    };

    std::vector<int> head { start };
    const ggml_tensor * prev = mat;
    const int add_id = find(start + 1, [&](const ggml_tensor * n) {
        return n->op == GGML_OP_ADD_ID && n->src[0] == mat && n->src[2] == mat->src[2];
    });
    if (add_id >= 0) {
        head.push_back(add_id);
        prev = graph->nodes[add_id];
    }
    const int mul = find(head.back() + 1, [&](const ggml_tensor * n) {
        return n->op == GGML_OP_MUL && n->src[0] == prev && n->src[1] != prev;
    });
    if (mul < 0) {
        return false;
    }
    head.push_back(mul);

    const ggml_tensor * mul_node = graph->nodes[mul];
    const int64_t n_experts = mul_node->ne[1];
    if (n_experts < 2) {
        return false;
    }
    for (size_t i = 0; i + 1 < head.size(); ++i) {
        if (!ggml_icl_internal_node(graph, head[i], 1)) {
            return false;
        }
    }
    if (!ggml_icl_internal_node(graph, mul, static_cast<int32_t>(n_experts))) {
        return false;
    }

    std::vector<int> views;
    std::vector<int> adds;
    std::set<const ggml_tensor *> pending;
    for (int i = mul + 1; i < last && (views.size() < size_t(n_experts) || adds.size() + 1 < size_t(n_experts)); ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_VIEW && node->src[0] == mul_node) {
            views.push_back(i);
            pending.insert(node);
        } else if (node->op == GGML_OP_ADD && node->src[0] != node->src[1] &&
                pending.erase(node->src[0]) && pending.erase(node->src[1])) {
            adds.push_back(i);
            pending.insert(node);
        }
    }
    if (views.size() != size_t(n_experts) || adds.size() + 1 != size_t(n_experts) || pending.size() != 1 ||
            *pending.begin() != graph->nodes[adds.back()]) {
        return false;
    }
    for (int i : views) {
        if (!ggml_icl_internal_node(graph, i, 1)) {
            return false;
        }
    }
    for (size_t i = 0; i + 1 < adds.size(); ++i) {
        if (!ggml_icl_internal_node(graph, adds[i], 1)) {
            return false;
        }
    }

    chain.clear();
    for (const auto * indices : { &head, &views, &adds }) {
        for (int i : *indices) {
            chain.push_back(graph->nodes[i]);
        }
    }
    return true;
}

// two MUL_MAT_ID (or MUL_MAT) with an optional ADD_ID (or ADD) each, and the GLU that combines them
static bool ggml_icl_find_glu_chain(const ggml_cgraph * graph, const std::map<const ggml_tensor *, int> & index,
        int glu_index, ggml_icl_chain & chain) {
    ggml_tensor * glu = graph->nodes[glu_index];
    if (glu->op != GGML_OP_GLU || !glu->src[1] || glu->src[0] == glu->src[1]) {
        return false;
    }

    ggml_tensor * gate_view = glu->src[0];
    ggml_tensor * up_view = glu->src[1];
    ggml_tensor * merged_mat = gate_view->op == GGML_OP_VIEW ? gate_view->view_src : nullptr;
    if (merged_mat && merged_mat->op == GGML_OP_MUL_MAT_ID && up_view->op == GGML_OP_VIEW &&
            up_view->view_src == merged_mat && ggml_icl_matmul_supported(merged_mat) &&
            ggml_icl_glu_supported(glu) && ggml_is_contiguous(glu) &&
            ggml_icl_moe_gateup_views_disjoint(merged_mat, gate_view, up_view) &&
            gate_view->ne[0] % static_cast<int64_t>(sgrow_kernel::rows_per_group) == 0) {
        const auto mat_index = index.find(merged_mat);
        const auto gate_index = index.find(gate_view);
        const auto up_index = index.find(up_view);
        if (mat_index != index.end() && gate_index != index.end() && up_index != index.end() &&
                ggml_icl_internal_node(graph, mat_index->second, 2) &&
                ggml_icl_internal_node(graph, gate_index->second, 1) &&
                ggml_icl_internal_node(graph, up_index->second, 1)) {
            chain = { merged_mat, gate_view, up_view, glu };
            return true;
        }
    }

    struct side_nodes {
        ggml_tensor * mat = nullptr;
        ggml_tensor * bias = nullptr;
    };
    std::array<side_nodes, 2> sides;
    for (int side = 0; side < 2; ++side) {
        ggml_tensor * node = glu->src[side];
        side_nodes & nodes = sides[side];
        if (node->op == GGML_OP_ADD_ID) {
            nodes = { node->src[0], node };
            if (nodes.mat->op != GGML_OP_MUL_MAT_ID || node->src[2] != nodes.mat->src[2]) {
                return false;
            }
        } else if (node->op == GGML_OP_ADD) {
            nodes = { node->src[0]->op == GGML_OP_MUL_MAT ? node->src[0] : node->src[1], node };
            if (nodes.mat->op != GGML_OP_MUL_MAT) {
                return false;
            }
        } else if (node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_MUL_MAT) {
            nodes = { node, nullptr };
        } else {
            return false;
        }
    }
    if (sides[0].mat->op != sides[1].mat->op || sides[0].mat == sides[1].mat) {
        return false;
    }
    if (index.at(sides[0].mat) > index.at(sides[1].mat)) {
        std::swap(sides[0], sides[1]);
    }

    ggml_icl_chain nodes;
    for (const side_nodes & side : sides) {
        for (ggml_tensor * node : { side.mat, side.bias }) {
            if (!node) {
                continue;
            }
            if (!ggml_icl_internal_node(graph, index.at(node), 1)) {
                return false;
            }
            nodes.push_back(node);
        }
    }
    nodes.push_back(glu);

    // only the expected edges may connect the nodes, as the other nodes would have to be computed in between
    size_t edges = 0;
    for (const ggml_tensor * node : nodes) {
        for (const ggml_tensor * src : node->src) {
            edges += src && std::find(nodes.begin(), nodes.end(), src) != nodes.end();
        }
    }
    if (edges != 2 + (nodes.size() - 3)) {
        return false;
    }
    chain = std::move(nodes);
    return true;
}

// Moves the nodes of the chain next to each other, in the chain's order. The nodes in between go before the chain or
// after it, and the graph is not changed if one of them can't.
static bool ggml_icl_gather_chain(std::vector<ggml_tensor *> & order, const ggml_icl_chain & chain) {
    const std::set<const ggml_tensor *> members(chain.begin(), chain.end());
    size_t lo = order.size();
    size_t hi = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        if (members.count(order[i])) {
            lo = std::min(lo, i);
            hi = std::max(hi, i);
        }
    }
    if (hi - lo + 1 > size_t(ggml_icl_chain_window) * 2) {
        return false;
    }

    std::vector<ggml_tensor *> before;
    std::vector<ggml_tensor *> after;
    for (size_t i = lo; i <= hi; ++i) {
        ggml_tensor * node = order[i];
        if (members.count(node)) {
            continue;
        }
        bool behind = false;
        for (size_t j = lo; j < i && !behind; ++j) {
            const bool in_chain = members.count(order[j]) || std::find(after.begin(), after.end(), order[j]) != after.end();
            behind = in_chain && ggml_icl_is_src_of(node, order[j]);
        }
        if (!behind) {
            before.push_back(node);
            continue;
        }
        for (size_t j = i + 1; j <= hi; ++j) {
            if (members.count(order[j]) && (ggml_icl_is_src_of(order[j], node) || ggml_icl_is_src_of(node, order[j]))) {
                return false;
            }
        }
        after.push_back(node);
    }

    auto out = order.begin() + lo;
    out = std::copy(before.begin(), before.end(), out);
    out = std::copy(chain.begin(), chain.end(), out);
    std::copy(after.begin(), after.end(), out);
    return true;
}

static void ggml_icl_graph_optimize(ggml_backend_t, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    std::map<const ggml_tensor *, int> index;
    for (int i = 0; i < graph->n_nodes; ++i) {
        index.emplace(graph->nodes[i], i);
    }

    std::vector<ggml_icl_chain> chains;
    std::set<const ggml_tensor *> claimed;
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_icl_chain chain;
        const bool found = graph->nodes[i]->op == GGML_OP_GLU ? ggml_icl_find_glu_chain(graph, index, i, chain) :
                           ggml_icl_find_down_chain(graph, i, chain);
        if (found && std::none_of(chain.begin(), chain.end(), [&](const ggml_tensor * node) { return claimed.count(node) != 0; })) {
            claimed.insert(chain.begin(), chain.end());
            chains.push_back(std::move(chain));
        }
    }

    std::vector<ggml_tensor *> order(graph->nodes, graph->nodes + graph->n_nodes);
    for (const ggml_icl_chain & chain : chains) {
        if (!ggml_icl_gather_chain(order, chain)) {
            continue;
        }
        // keep the inputs of the chain from being reused by its result
        if (params && params->add_alloc_dep) {
            std::set<const ggml_tensor *> seen(chain.begin(), chain.end());
            for (const ggml_tensor * node : chain) {
                for (ggml_tensor * src : node->src) {
                    if (src && seen.insert(src).second) {
                        params->add_alloc_dep(params->user_data, src, chain.back());
                    }
                }
            }
        }
    }
    std::copy(order.begin(), order.end(), graph->nodes);
}

ggml_icl_buffer_arg ggml_icl_graph_memory::acquire_tensor(const ggml_tensor * tensor) {
    const ggml_tensor * root = ggml_icl_storage(tensor);
    const auto buffer = ggml_icl_storage_buffer(tensor, root);
    const bool icl_allocated = buffer && buffer->buft == &ctx.device->buffer_type;

    const bool shared = icl_allocated || (buffer && writable_buffers.count(buffer) != 0);
    void * base = shared ? ggml_backend_buffer_get_base(buffer) : root->data;
    const size_t size = shared ? ggml_backend_buffer_get_size(buffer) : ggml_nbytes(root);
    const uintptr_t address = reinterpret_cast<uintptr_t>(tensor->data);
    const uintptr_t start = reinterpret_cast<uintptr_t>(base);
    const size_t offset = address - start;
    const size_t bytes = ggml_nbytes(tensor);
    if (!base || address < start || offset > size || bytes > size - offset) {
        throw std::runtime_error("tensor outside its host buffer");
    }
    if (!icl_allocated) {
        auto & wrapper = borrowed[base];
        if (!wrapper.buffer) {
            auto allocation = ctx.device->platform->make_buffer_with_host(ctx.queue.get(), size, base,
                    ctx.device->svm_fine_grain_system, ctx.device->host_ptr_alignment);
            wrapper.buffer = std::move(allocation.buffer);
            wrapper.ready = std::move(allocation.ready);
            auto * storage = wrapper.buffer.get();
            auto [it, inserted] = acquired.try_emplace(storage);
            GGML_ASSERT(inserted);
            it->second.ready = std::move(wrapper.ready);
            return { storage, offset, it->second.ready.get() };
        }
        auto * storage = wrapper.buffer.get();
        return { storage, offset, acquired.at(storage).ready.get() };
    }

    auto * storage = static_cast<ggml_icl_buffer *>(buffer->context);
    auto [it, first_use] = acquired.try_emplace(storage);
    auto & usage = it->second;
    if (first_use) {
        usage.icl_allocated = true;
        usage.ready = storage->acquire_from_cpu(ctx.queue.get());
    }
    return { storage, offset, usage.ready.get() };
}

static const char * ggml_backend_icl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<ggml_icl_device_instance *>(buft->context)->name.c_str();
}

static void * ggml_backend_icl_buffer_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<ggml_icl_buffer *>(buffer->context)->host_ptr;
}

static void ggml_backend_icl_buffer_free(ggml_backend_buffer_t buffer) {
    delete static_cast<ggml_icl_buffer *>(buffer->context);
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
    std::memset(ggml_backend_icl_buffer_get_base(buffer), value, buffer->size);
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
    auto * device = static_cast<ggml_icl_device_instance *>(buft->context);
    const auto queue = device->buffer_queue.get();
    try {
        auto allocation = device->platform->make_buffer_without_host(queue, device->svm_alloc_flags,
            std::max<size_t>(size, 1), device->host_ptr_alignment);
        allocation.buffer->pass_to_cpu(queue, 0, 0);
        return ggml_backend_buffer_init(buft, ggml_backend_icl_buffer_i, allocation.buffer.release(), size);
    } catch (const std::exception & error) {
        GGML_LOG_ERROR("ICL: failed to allocate %zu bytes of host-visible memory: %s\n", size, error.what());
        return nullptr;
    }
}

static size_t ggml_backend_icl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const auto * device = static_cast<const ggml_icl_device_instance *>(buft->context);
    return device->host_ptr_alignment;
}

static size_t ggml_backend_icl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const auto * device = static_cast<const ggml_icl_device_instance *>(buft->context);
    return device->max_alloc_size & ~size_t(4095);
}

static bool ggml_backend_icl_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_icl_buffer_type_i = {
    /* .get_name         = */ ggml_backend_icl_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_icl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_icl_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_icl_buffer_type_get_max_size,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_icl_buffer_type_is_host,
};

static ggml_guid_t ggml_backend_icl_guid() {
    static ggml_guid guid = { 'G', 'G', 'M', 'L', '-', 'I', 'C', 'L' };
    return &guid;
}

static const char * ggml_backend_icl_device_name(ggml_backend_dev_t dev) {
    return static_cast<ggml_icl_device_instance *>(dev->context)->name.c_str();
}

static const char * ggml_backend_icl_device_description(ggml_backend_dev_t dev) {
    return static_cast<ggml_icl_device_instance *>(dev->context)->description.c_str();
}

static void ggml_backend_icl_device_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    constexpr size_t opencl_memory_margin = 1024ull*1024ull*1024ull;
    *total = static_cast<ggml_icl_device_instance *>(dev->context)->memory;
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
    props->caps.buffer_from_host_ptr = static_cast<ggml_icl_device_instance *>(dev->context)->enable_zerocopy_host_buffer;
    props->caps.mmap_support = true;
}

static const char * ggml_backend_icl_name(ggml_backend_t backend) {
    return ggml_backend_icl_device_name(backend->device);
}

static void ggml_backend_icl_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_icl_device_context *>(backend->context);
    ctx->instance.profile_dispatches();
    delete ctx;
    delete backend;
}

static void ggml_backend_icl_synchronize(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_icl_device_context *>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->ownership_mutex);
    ggml_icl_check(clFinish(ctx->queue.get()), "clFinish");
}

static ggml_backend_event_t ggml_backend_icl_device_event_new(ggml_backend_dev_t dev) {
    auto * device = static_cast<ggml_icl_device_instance *>(dev->context);
    auto state = std::make_unique<ggml_icl_event>();
    state->context = device->context();
    auto event = std::make_unique<ggml_backend_event>();
    event->device = dev;
    event->context = state.release();
    return event.release();
}

static void ggml_backend_icl_device_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete static_cast<ggml_icl_event *>(event->context);
    delete event;
}

static void ggml_backend_icl_device_event_synchronize(ggml_backend_dev_t, ggml_backend_event_t event) {
    auto * state = static_cast<ggml_icl_event *>(event->context);
    GGML_ASSERT(state && state->event);
    const cl_event event_handle = state->event.get();
    ggml_icl_check(clWaitForEvents(1, &event_handle), "clWaitForEvents(event)");
}

static void ggml_backend_icl_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<ggml_icl_device_context *>(backend->context);
    auto * state = static_cast<ggml_icl_event *>(event->context);
    std::lock_guard<std::mutex> lock(ctx->ownership_mutex);
    cl_event output = nullptr;
    const cl_int status = clEnqueueMarkerWithWaitList(ctx->queue.get(), 0, nullptr, &output);
    auto recorded = ggml_icl_check_event(status, output, "clEnqueueMarkerWithWaitList");
    GGML_ASSERT(recorded);
    state->event = std::move(recorded);
    state->context = ctx->device->context();
}

static void ggml_backend_icl_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * ctx = static_cast<ggml_icl_device_context *>(backend->context);
    auto * state = static_cast<ggml_icl_event *>(event->context);
    GGML_ASSERT(state && state->event);
    const cl_event event_handle = state->event.get();
    std::lock_guard<std::mutex> lock(ctx->ownership_mutex);
    if (state->context == ctx->device->context()) {
        ggml_icl_check(clEnqueueBarrierWithWaitList(ctx->queue.get(), 1, &event_handle, nullptr),
                "clEnqueueBarrierWithWaitList");
    } else {
        ggml_icl_check(clWaitForEvents(1, &event_handle), "clWaitForEvents(event wait)");
    }
}

static cl_command_queue ggml_icl_create_queue(const ggml_icl_device_instance & device, bool ooo, bool profile, cl_int * status) {
#ifndef CL_QUEUE_THROTTLE_KHR
    constexpr cl_queue_properties CL_QUEUE_THROTTLE_KHR = 0x1097;
    constexpr cl_queue_properties CL_QUEUE_THROTTLE_HIGH_KHR = 1 << 0;
#endif
#ifndef CL_QUEUE_PRIORITY_KHR
    constexpr cl_queue_properties CL_QUEUE_PRIORITY_KHR = 0x1096;
    constexpr cl_queue_properties CL_QUEUE_PRIORITY_HIGH_KHR = 1 << 0;
#endif
    std::vector<cl_queue_properties> properties;
    cl_queue_properties queue_prop = 0;
    if (device.out_of_order && ooo) queue_prop |= CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
    if (profile) queue_prop |= CL_QUEUE_PROFILING_ENABLE;
    if (queue_prop != 0) {
        properties.push_back(CL_QUEUE_PROPERTIES);
        properties.push_back(queue_prop);
    }
    if (device.throttle_hints) {
        properties.push_back(CL_QUEUE_THROTTLE_KHR);
        properties.push_back(CL_QUEUE_THROTTLE_HIGH_KHR);
    }
    if (device.platform->priority_hints) {
        properties.push_back(CL_QUEUE_PRIORITY_KHR);
        properties.push_back(CL_QUEUE_PRIORITY_HIGH_KHR);
    }
    properties.push_back(cl_queue_properties(0));
    return clCreateCommandQueueWithProperties(device.context(), device.id, properties.data(), status);
}

static ggml_backend_t ggml_backend_icl_device_init(ggml_backend_dev_t dev, const char *) {
    auto * device = static_cast<ggml_icl_device_instance *>(dev->context);
    auto & instance = *static_cast<ggml_icl_instance *>(dev->reg->context);
    cl_int status = CL_SUCCESS;
    ocl_queue queue { ggml_icl_create_queue(*device, (instance.profile & 4) == 0, (instance.profile & 3) != 0, &status), clReleaseCommandQueue };
    if (status != CL_SUCCESS || !queue) {
        GGML_LOG_ERROR("ICL: failed to create OpenCL command queue for %s (%d)\n", device->name.c_str(), status);
        return nullptr;
    }
    auto backend = std::make_unique<ggml_backend>();
    auto ctx = std::make_unique<ggml_icl_device_context>(instance, *device, std::move(queue));

    static const ggml_backend_i iface = [] {
        ggml_backend_i result = {};
        result.get_name = ggml_backend_icl_name;
        result.free = ggml_backend_icl_free;
        result.synchronize = ggml_backend_icl_synchronize;
        result.graph_compute = ggml_icl_graph_compute;
        result.event_record = ggml_backend_icl_event_record;
        result.event_wait = ggml_backend_icl_event_wait;
        result.graph_optimize = ggml_icl_graph_optimize;
        return result;
    }();
    *backend = { ggml_backend_icl_guid(), iface, dev, ctx.release() };
    return backend.release();
}

static ggml_backend_buffer_type_t ggml_backend_icl_device_buffer_type(ggml_backend_dev_t dev) {
    auto * device = static_cast<ggml_icl_device_instance *>(dev->context);
    return &device->buffer_type;
}

static ggml_backend_buffer_t ggml_backend_icl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t) {
    auto * device = static_cast<ggml_icl_device_instance *>(dev->context);
    if (!device->enable_zerocopy_host_buffer || !ptr) {
        return nullptr;
    }
    try {
        auto buffer = device->platform->make_zerocopy_buffer(device->buffer_queue.get(), size, ptr,
            device->svm_fine_grain_system, true);
        return ggml_backend_buffer_init(&device->buffer_type, ggml_backend_icl_buffer_i, buffer.release(), size);
    } catch (const std::exception & error) {
        GGML_LOG_ERROR("ICL: failed to wrap %zu bytes of host pointer memory: %s\n", size, error.what());
        return nullptr;
    }
}

static bool ggml_backend_icl_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return ggml_icl_matmul_supported(op);
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_MUL:
            return ggml_icl_binary_supported(op);
        case GGML_OP_GLU:
            return ggml_icl_glu_supported(op);
        case GGML_OP_CLAMP:
            return ggml_icl_clamp_supported(op);
        default:
            return ggml_icl_is_metadata_op(op->op);
    }
}

static bool ggml_backend_icl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name == ggml_backend_icl_buffer_type_get_name) {
        return buft == &static_cast<ggml_icl_device_instance *>(dev->context)->buffer_type;
    }
    return ggml_backend_buft_is_host(buft);
}

static std::string ggml_icl_device_string(cl_device_id id, cl_device_info property) {
    size_t size = 0;
    if (clGetDeviceInfo(id, property, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return {};
    }
    std::string result(size, '\0');
    if (clGetDeviceInfo(id, property, size, result.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    result.pop_back();
    return result;
}

static const char * ggml_icl_opencl_c_std(cl_device_id id, std::string_view device_version) {
    const bool opencl3 = device_version.rfind("OpenCL 3.", 0) == 0;
    if (!opencl3 && device_version.rfind("OpenCL 2.", 0) != 0) {
        return nullptr;
    }

    if (opencl3) {
#ifndef CL_DEVICE_OPENCL_C_ALL_VERSIONS
        constexpr cl_device_info CL_DEVICE_OPENCL_C_ALL_VERSIONS = 0x1066;
#endif
        struct name_version {
            cl_uint version;
            char name[64];
        };
        size_t size = 0;
        if (clGetDeviceInfo(id, CL_DEVICE_OPENCL_C_ALL_VERSIONS, 0, nullptr, &size) == CL_SUCCESS &&
                size && size % sizeof(name_version) == 0) {
            std::vector<name_version> versions(size / sizeof(name_version));
            if (clGetDeviceInfo(id, CL_DEVICE_OPENCL_C_ALL_VERSIONS, size, versions.data(), nullptr) == CL_SUCCESS) {
                cl_uint major = 0;
                for (const auto & version : versions) {
                    major = std::max(major, version.version >> 22);
                }
                if (major == 3) {
                    return "CL3.0";
                }
                if (major == 2) {
                    return "CL2.0";
                }
                return nullptr;
            }
        }
    }

    const auto version = ggml_icl_device_string(id, CL_DEVICE_OPENCL_C_VERSION);
    if (opencl3 && version.rfind("OpenCL C 3.", 0) == 0) {
        return "CL3.0";
    }
    return version.rfind("OpenCL C 2.", 0) == 0 ? "CL2.0" : nullptr;
}

static void CL_CALLBACK ggml_icl_context_notify(const char * errinfo, const void *, size_t, void *) {
    if (!errinfo) {
        return;
    }
    if (std::string_view(errinfo).find("consider using following local workgroup size:") != std::string_view::npos) {
        return;
    }
    static std::mutex log_mutex;
    std::lock_guard<std::mutex> lock(log_mutex);
    GGML_LOG_WARN("ICL: OpenCL: %s\n", errinfo);
}

static std::string ggml_icl_platform_string(cl_platform_id id, cl_platform_info property) {
    size_t size = 0;
    if (clGetPlatformInfo(id, property, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return {};
    }
    std::string result(size, '\0');
    if (clGetPlatformInfo(id, property, size, result.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    result.pop_back();
    return result;
}

static ocl_context ggml_icl_create_context(cl_platform_id platform, const std::string & platform_extensions,
        const std::vector<cl_device_id> & ids, cl_int * status) {
#ifndef CL_CONTEXT_SHOW_DIAGNOSTICS_INTEL
    constexpr cl_context_properties CL_CONTEXT_SHOW_DIAGNOSTICS_INTEL = 0x4106;
#endif
#ifndef CL_CONTEXT_DIAGNOSTICS_LEVEL_BAD_INTEL
    constexpr cl_bitfield CL_CONTEXT_DIAGNOSTICS_LEVEL_BAD_INTEL = 0x2;
#endif
    std::vector<cl_context_properties> properties = {
        CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform),
    };
    if (platform_extensions.find(" cl_intel_driver_diagnostics ") != std::string::npos) {
        properties.push_back(CL_CONTEXT_SHOW_DIAGNOSTICS_INTEL);
        properties.push_back(CL_CONTEXT_DIAGNOSTICS_LEVEL_BAD_INTEL);
    }
    properties.push_back(0);
    cl_context context = clCreateContext(properties.data(), static_cast<cl_uint>(ids.size()), ids.data(), ggml_icl_context_notify, nullptr, status);
    if (!context) {
        return {};
    }
    return ocl_context(context, clReleaseContext);
}

ggml_icl_device_instance::ggml_icl_device_instance(cl_device_id device_id) : id(device_id) {
    const auto query_bool = [device_id](cl_device_info property) {
        cl_bool value = CL_FALSE;
        return clGetDeviceInfo(device_id, property, sizeof(value), &value, nullptr) == CL_SUCCESS && value == CL_TRUE;
    };
    host_unified_memory = query_bool(CL_DEVICE_HOST_UNIFIED_MEMORY);
    device_available = query_bool(CL_DEVICE_AVAILABLE);
    compiler_available = query_bool(CL_DEVICE_COMPILER_AVAILABLE);
    linker_available = query_bool(CL_DEVICE_LINKER_AVAILABLE);
    endian_little = query_bool(CL_DEVICE_ENDIAN_LITTLE);

    extensions = " " + ggml_icl_device_string(id, CL_DEVICE_EXTENSIONS) + " ";
    intel_split_work_group_barrier = extensions.find(" cl_intel_split_work_group_barrier ") != std::string::npos;
    opencl_version = ggml_icl_device_string(id, CL_DEVICE_VERSION);
    opencl_c_std = ggml_icl_opencl_c_std(id, opencl_version);

    cl_uint vendor_id = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_VENDOR_ID, sizeof(vendor_id), &vendor_id, nullptr) == CL_SUCCESS && vendor_id == 0x8086) {
#ifndef CL_DEVICE_IP_VERSION_INTEL
        constexpr cl_device_info CL_DEVICE_IP_VERSION_INTEL = 0x4250;
#endif
        cl_uint value = 0;
        ip_version = clGetDeviceInfo(id, CL_DEVICE_IP_VERSION_INTEL, sizeof(value), &value, nullptr) == CL_SUCCESS ? value : 0;
    }
    if (extensions.find(" cl_intel_device_attribute_query ") != std::string::npos) {
#ifndef CL_DEVICE_IP_VERSION_INTEL
        constexpr cl_device_info CL_DEVICE_NUM_SLICES_INTEL = 0x4252;
        constexpr cl_device_info CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL = 0x4253;
        constexpr cl_device_info CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL = 0x4254;
        constexpr cl_device_info CL_DEVICE_NUM_THREADS_PER_EU_INTEL = 0x4255;
#endif
        intel_hw_configs hw_config;
        const bool got_slices = clGetDeviceInfo(id, CL_DEVICE_NUM_SLICES_INTEL, sizeof(hw_config.slices), &hw_config.slices, nullptr) == CL_SUCCESS;
        const bool got_subslices = clGetDeviceInfo(id, CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL, sizeof(hw_config.subslices_per_slice), &hw_config.subslices_per_slice, nullptr) == CL_SUCCESS;
        const bool got_eus = clGetDeviceInfo(id, CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL, sizeof(hw_config.eus_per_subslice), &hw_config.eus_per_subslice, nullptr) == CL_SUCCESS;
        const bool got_threads = clGetDeviceInfo(id, CL_DEVICE_NUM_THREADS_PER_EU_INTEL, sizeof(hw_config.threads_per_eu), &hw_config.threads_per_eu, nullptr) == CL_SUCCESS;
        if (got_slices && got_subslices && got_eus && got_threads) {
            intel_hw_config = hw_config;
        }
    }
    throttle_hints = extensions.find(" cl_khr_throttle_hints ") != std::string::npos;
    cl_command_queue_properties queue_properties = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_QUEUE_ON_HOST_PROPERTIES, sizeof(queue_properties), &queue_properties, nullptr) == CL_SUCCESS) {
        out_of_order = (queue_properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) != 0;
    }

#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR
    constexpr cl_device_info CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR = 0x1073;
    constexpr cl_bitfield CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR = 1 << 0;
#endif
    cl_bitfield dot_capabilities = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR, sizeof(dot_capabilities), &dot_capabilities, nullptr) == CL_SUCCESS) {
        integer_dot_product_4x8 = (dot_capabilities & CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR) != 0;
    }

#ifndef CL_DEVICE_SUB_GROUP_SIZES_INTEL
    constexpr cl_device_info CL_DEVICE_SUB_GROUP_SIZES_INTEL = 0x4108;
#endif
    size_t sub_group_bytes = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_SUB_GROUP_SIZES_INTEL, 0, nullptr, &sub_group_bytes) == CL_SUCCESS &&
            sub_group_bytes != 0 && sub_group_bytes % sizeof(size_t) == 0) {
        std::vector<size_t> subgroup_sizes(sub_group_bytes / sizeof(size_t));
        if (clGetDeviceInfo(id, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sub_group_bytes, subgroup_sizes.data(), nullptr) == CL_SUCCESS) {
            subgroup_size_16 = std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 16) != subgroup_sizes.end();
        }
    }

#ifndef CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS
    constexpr cl_device_info CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS = 0x105D;
#endif
    subgroup_independent_forward_progress = query_bool(CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS);

    cl_device_svm_capabilities svm_caps = 0;
    const cl_int svm_status = clGetDeviceInfo(id, CL_DEVICE_SVM_CAPABILITIES, sizeof(svm_caps), &svm_caps, nullptr);
    if (svm_status == CL_SUCCESS) {
        svm_capabilities = svm_caps;
        if (svm_caps & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) {
            svm_alloc_flags = CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER;
        } else if (svm_caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) {
            svm_alloc_flags = CL_MEM_READ_WRITE;
        }
    }
    svm_fine_grain_system = svm_status == CL_SUCCESS && (svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) != 0;
    enable_zerocopy_host_buffer = svm_fine_grain_system;
    if (const char * value = std::getenv("GGML_ICL_ZEROCOPY_HOST")) {
        if (std::string_view(value) == "0") {
            enable_zerocopy_host_buffer = false;
        } else if (std::string_view(value) == "1") {
            enable_zerocopy_host_buffer = true;
        }
    }

    description = ggml_icl_device_string(id, CL_DEVICE_NAME);
    if (description.empty()) {
        description = "OpenCL integrated GPU";
    }
    cl_ulong global_memory = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_memory), &global_memory, nullptr) == CL_SUCCESS) {
        memory = (size_t) std::min<cl_ulong>(global_memory, std::numeric_limits<size_t>::max());
    }
    cl_ulong max_mem_alloc = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_mem_alloc), &max_mem_alloc, nullptr) == CL_SUCCESS && max_mem_alloc) {
        max_alloc_size = (size_t) std::min<cl_ulong>(max_mem_alloc, std::numeric_limits<size_t>::max());
    }
    cl_uint mem_base_addr_align_bits = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(mem_base_addr_align_bits),
                        &mem_base_addr_align_bits, nullptr) == CL_SUCCESS) {
        host_ptr_alignment = std::max<size_t>(1, (static_cast<size_t>(mem_base_addr_align_bits) + 7) / 8);
    }
    cl_ulong local_mem = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem), &local_mem, nullptr) == CL_SUCCESS) {
        local_mem_size = (size_t) local_mem;
    }
    if (clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_work_group_size), &max_work_group_size, nullptr) != CL_SUCCESS) {
        max_work_group_size = 0;
    }
    cl_uint max_work_item_dimensions = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(max_work_item_dimensions), &max_work_item_dimensions, nullptr) == CL_SUCCESS &&
            max_work_item_dimensions > 0) {
        max_work_item_sizes.resize(max_work_item_dimensions);
        if (clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_ITEM_SIZES, max_work_item_sizes.size() * sizeof(size_t), max_work_item_sizes.data(), nullptr) != CL_SUCCESS) {
            max_work_item_sizes.clear();
        }
    }
}

ggml_icl_instance::ggml_icl_instance() {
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
        result.event_new = ggml_backend_icl_device_event_new;
        result.event_free = ggml_backend_icl_device_event_free;
        result.event_synchronize = ggml_backend_icl_device_event_synchronize;
        return result;
    }();

    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) {
        return;
    }

    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), &platform_count) != CL_SUCCESS) {
        return;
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

        std::vector<std::unique_ptr<ggml_icl_device_instance>> candidates;
        for (cl_device_id id : ids) {
            auto device = std::make_unique<ggml_icl_device_instance>(id);
            const auto skip = [&device](const char * reason) {
                GGML_LOG_INFO("ICL: skipping %s (%s): %s\n", device->description.c_str(), device->opencl_version.c_str(), reason);
            };
            if (!device->host_unified_memory) {
                skip("CL_DEVICE_HOST_UNIFIED_MEMORY is false");
                continue;
            }
            if (!device->device_available) {
                skip("CL_DEVICE_AVAILABLE is false");
                continue;
            }
            if (!device->compiler_available) {
                skip("CL_DEVICE_COMPILER_AVAILABLE is false");
                continue;
            }
            if (!device->linker_available) {
                skip("CL_DEVICE_LINKER_AVAILABLE is false");
                continue;
            }
            if (!device->endian_little) {
                skip("CL_DEVICE_ENDIAN_LITTLE is false");
                continue;
            }
            if (!device->opencl_c_std) {
                skip("OpenCL C 2.0 or 3.0 is not supported");
                continue;
            }
            if (device->extensions.find(" cl_khr_subgroup_shuffle ") == std::string::npos &&
                    device->extensions.find(" cl_intel_subgroups ") == std::string::npos) {
                skip("neither cl_khr_subgroup_shuffle nor cl_intel_subgroups is supported");
                continue;
            }
            if (device->extensions.find(" cl_intel_required_subgroup_size ") == std::string::npos) {
                skip("cl_intel_required_subgroup_size is not supported");
                continue;
            }
            if (device->extensions.find(" cl_khr_fp16 ") == std::string::npos) {
                skip("cl_khr_fp16 is not supported");
                continue;
            }
            if (device->extensions.find(" cl_khr_integer_dot_product ") == std::string::npos) {
                skip("cl_khr_integer_dot_product is not supported");
                continue;
            }
            if (!device->integer_dot_product_4x8) {
                skip("4x8-bit packed integer dot product is not supported");
                continue;
            }
            if (!device->subgroup_size_16) {
                skip("subgroup size 16 is not supported");
                continue;
            }
            candidates.push_back(std::move(device));
        }
        if (candidates.empty()) {
            continue;
        }

        const auto platform_extensions = " " + ggml_icl_platform_string(platform, CL_PLATFORM_EXTENSIONS) + " ";
        const bool has_priority_hints = platform_extensions.find(" cl_khr_priority_hints ") != std::string::npos;
        std::vector<cl_device_id> candidate_ids;
        for (const auto & device : candidates) {
            candidate_ids.push_back(device->id);
        }
        cl_int status = CL_SUCCESS;
        if (candidates.size() > 1) {
            if (auto context = ggml_icl_create_context(platform, platform_extensions, candidate_ids, &status)) {
                auto platform_context = std::make_shared<ggml_icl_platform_context>(
                    platform, std::move(context), has_priority_hints, *this);
                for (auto & device : candidates) {
                    device->platform = platform_context;
                }
            } else {
                GGML_LOG_WARN("ICL: shared OpenCL context failed (%d), creating one context per device\n", status);
            }
        }
        for (auto & device : candidates) {
            if (device->platform) {
                continue;
            }
            auto context = ggml_icl_create_context(platform, platform_extensions, { device->id }, &status);
            if (!context) {
                GGML_LOG_WARN("ICL: failed to create OpenCL context for %s (%d)\n", device->description.c_str(), status);
                continue;
            }
                    device->platform = std::make_shared<ggml_icl_platform_context>(
                        platform, std::move(context), has_priority_hints, *this);
        }
        for (auto & device : candidates) {
            if (!device->platform) {
                continue;
            }
            device->buffer_queue.reset(ggml_icl_create_queue(*device, false, false, &status));
            if (status != CL_SUCCESS || !device->buffer_queue) {
                GGML_LOG_WARN("ICL: failed to create buffer queue for %s (%d)\n", device->description.c_str(), status);
                continue;
            }
            devices.push_back(std::move(device));
        }
    }

    for (size_t i = 0; i < devices.size(); ++i) {
        auto & device = *devices[i];
        auto & info = device;
        info.name = "ICL" + std::to_string(i);
        std::string features;
        const auto add_feature = [&features](const char * feature) {
            if (!features.empty()) features += " | ";
            features += feature;
        };
        if (info.out_of_order) add_feature("OoO");
        if (info.throttle_hints) add_feature("throttle");
        if (info.subgroup_independent_forward_progress) add_feature("sgIFP");
        GGML_LOG_INFO("ICL: %s (%s): %s(%s); %s\n",
            info.name.c_str(), info.description.c_str(), info.opencl_version.c_str(), info.opencl_c_std, features.c_str());
        if (info.extensions.find(" cl_intel_device_attribute_query ") != std::string::npos) {
#ifndef CL_DEVICE_IP_VERSION_INTEL
            constexpr cl_device_info CL_DEVICE_ID_INTEL = 0x4251;
            constexpr cl_device_info CL_DEVICE_FEATURE_CAPABILITIES_INTEL = 0x4256;
            constexpr cl_bitfield CL_DEVICE_FEATURE_FLAG_DP4A_INTEL = 1 << 0;
            constexpr cl_bitfield CL_DEVICE_FEATURE_FLAG_DPAS_INTEL = 1 << 1;
#endif
            const cl_device_id id = info.id;
            std::string failed_queries;
            const auto record_failure = [&failed_queries](const char * label) {
                if (!failed_queries.empty()) {
                    failed_queries += ", ";
                }
                failed_queries += label;
            };
            const auto query_uint = [id, &record_failure](cl_device_info property, const char * label) {
                cl_uint value = 0;
                if (clGetDeviceInfo(id, property, sizeof(value), &value, nullptr) != CL_SUCCESS) {
                    record_failure(label);
                }
                return value;
            };
            const cl_uint device_id = query_uint(CL_DEVICE_ID_INTEL, "device ID");
            cl_bitfield capabilities = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_FEATURE_CAPABILITIES_INTEL, sizeof(capabilities), &capabilities, nullptr) != CL_SUCCESS) {
                record_failure("feature capabilities");
            }
            std::string ip_version_string;
            if (info.ip_version > 0u) {
                const cl_uint ip_version = *info.ip_version;
                ip_version_string = " (" + std::to_string((ip_version >> 22u) & 0x3ffu) + "." +
                                    std::to_string((ip_version >> 14u) & 0xffu) + "." +
                                    std::to_string((ip_version >> 6u) & 0xffu) + "." +
                                    std::to_string(ip_version & 0x3fu) + ")";
            }
            std::string intel_hw_config_string;
            if (info.intel_hw_config) {
                const auto & hw_config = *info.intel_hw_config;
                intel_hw_config_string = std::to_string(hw_config.slices) + " x " +
                                         std::to_string(hw_config.subslices_per_slice) + " x " +
                                         std::to_string(hw_config.eus_per_subslice) + " x " +
                                         std::to_string(hw_config.threads_per_eu);
            }
            GGML_LOG_INFO("ICL: %s Intel DID=0x%04x ver=0x%08x%s %s dp4a=%s dpas=%s\n",
                    info.name.c_str(), device_id, info.ip_version.value_or(0), ip_version_string.c_str(), intel_hw_config_string.c_str(),
                    capabilities & CL_DEVICE_FEATURE_FLAG_DP4A_INTEL ? "yes" : "no",
                    capabilities & CL_DEVICE_FEATURE_FLAG_DPAS_INTEL ? "yes" : "no");
            if (!failed_queries.empty()) {
                GGML_LOG_INFO("ICL: %s Intel attribute query failed for %s; using 0\n", info.name.c_str(), failed_queries.c_str());
            }
        }
        GGML_LOG_DEBUG("ICL: %s (%s) OpenCL extensions: %s\n", info.name.c_str(), info.description.c_str(), info.extensions.c_str());
        const auto svm_support = [&info](cl_device_svm_capabilities capability) -> const char * {
            if (!info.svm_capabilities) {
                return "n/a";
            }
            return (*info.svm_capabilities & capability) != 0 ? "yes" : "no";
        };
        GGML_LOG_INFO("ICL: %s OpenCL 2.0 SVM: coarse-grain buffer=%s, fine-grain buffer=%s, fine-grain system=%s, atomics=%s\n",
                info.name.c_str(),
                svm_support(CL_DEVICE_SVM_COARSE_GRAIN_BUFFER),
                svm_support(CL_DEVICE_SVM_FINE_GRAIN_BUFFER),
                svm_support(CL_DEVICE_SVM_FINE_GRAIN_SYSTEM),
                svm_support(CL_DEVICE_SVM_ATOMICS));
        GGML_LOG_INFO("ICL: %s memory: global=%.2f GB, max alloc=%zu MB, local=%zu KB\n", info.name.c_str(),
                info.memory / 1024.0 / 1024.0 / 1024.0, info.max_alloc_size / (1024 * 1024), info.local_mem_size / 1024);
        device.device = { iface, &reg, &device };
        device.buffer_type = { ggml_backend_icl_buffer_type_i, &device.device, &device };
    }
}

static size_t ggml_backend_icl_reg_device_count(ggml_backend_reg_t reg) {
    return static_cast<ggml_icl_instance *>(reg->context)->devices.size();
}

static ggml_backend_dev_t ggml_backend_icl_reg_device(ggml_backend_reg_t reg, size_t index) {
    const auto & devices = static_cast<ggml_icl_instance *>(reg->context)->devices;
    return index < devices.size() ? &devices[index]->device : nullptr;
}

ggml_backend_reg_t ggml_backend_icl_reg(void) {
    static ggml_icl_instance instance;
    return &instance.reg;
}

ggml_backend_t ggml_backend_icl_init(size_t device) {
    ggml_backend_dev_t dev = ggml_backend_icl_reg_device(ggml_backend_icl_reg(), device);
    return dev ? ggml_backend_icl_device_init(dev, nullptr) : nullptr;
}

bool ggml_backend_is_icl(ggml_backend_t backend) {
    return backend && ggml_guid_matches(backend->guid, ggml_backend_icl_guid());
}

GGML_BACKEND_DL_IMPL(ggml_backend_icl_reg)
