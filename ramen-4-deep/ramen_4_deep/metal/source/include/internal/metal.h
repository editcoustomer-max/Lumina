#pragma once

#include <stddef.h>

#include <ramen-4-deep/types.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ramen_4_deep_metal_device {
    void* object; // id<MTLDevice>
    size_t num_cores;
    size_t max_buffer_size;
    size_t max_threadgroup_memory;
    size_t max_threadgroup_threads_x;
    size_t max_threadgroup_threads_y;
    size_t max_threadgroup_threads_z;
};

enum ramen_4_deep_status ramen_4_deep_metal_device_create_system_default(
    struct ramen_4_deep_metal_device* device_out);

enum ramen_4_deep_status ramen_4_deep_metal_device_release(
    struct ramen_4_deep_metal_device* device);


struct ramen_4_deep_metal_library {
    void* object; // id<MTLLibrary>
};

enum ramen_4_deep_status ramen_4_deep_metal_library_create_default(
    const struct ramen_4_deep_metal_device* device,
    struct ramen_4_deep_metal_library* library_out);

enum ramen_4_deep_status ramen_4_deep_metal_library_release(
    struct ramen_4_deep_metal_library* library);

struct ramen_4_deep_metal_function {
    void* function_object; // id<MTLFunction>
    void* pipeline_state_object; // id<MTLComputePipelineState>
    size_t max_threadgroup_threads;
    size_t simdgroup_threads;
    size_t static_threadgroup_memory;
};

enum ramen_4_deep_status ramen_4_deep_metal_function_create(
    const struct ramen_4_deep_metal_library* library,
    const char* name,
    struct ramen_4_deep_metal_function* function_out);

enum ramen_4_deep_status ramen_4_deep_metal_function_release(
    struct ramen_4_deep_metal_function* function);

struct ramen_4_deep_metal_buffer {
    void* object; // id<MTLBuffer>
    size_t size;
    void* ptr;
};

enum ramen_4_deep_status ramen_4_deep_metal_buffer_create(
    const struct ramen_4_deep_metal_device* device,
    size_t size,
    const void* data,
    struct ramen_4_deep_metal_buffer* buffer_out);

enum ramen_4_deep_status ramen_4_deep_metal_buffer_wrap(
    const struct ramen_4_deep_metal_device* device,
    size_t size,
    const void* data,
    struct ramen_4_deep_metal_buffer* buffer_out);

enum ramen_4_deep_status ramen_4_deep_metal_buffer_release(
    struct ramen_4_deep_metal_buffer* buffer);

struct ramen_4_deep_metal_command_queue {
    void* object; // id<MTLCommandQueue>
};

enum ramen_4_deep_status ramen_4_deep_metal_command_queue_create(
    const struct ramen_4_deep_metal_device* device,
    struct ramen_4_deep_metal_command_queue* command_queue_out);

enum ramen_4_deep_status ramen_4_deep_metal_command_queue_release(
    struct ramen_4_deep_metal_command_queue* command_queue);

struct ramen_4_deep_metal_command_buffer {
    void* object; // id<MTLCommandBuffer>
};

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_create(
    const struct ramen_4_deep_metal_command_queue* command_queue,
    struct ramen_4_deep_metal_command_buffer* command_buffer_out);

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_encode_fill_buffer(
    const struct ramen_4_deep_metal_command_buffer* command_buffer,
    const struct ramen_4_deep_metal_buffer* buffer,
    size_t offset,
    size_t size,
    uint8_t fill_value);

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_encode_copy_buffer(
    const struct ramen_4_deep_metal_command_buffer* command_buffer,
    const struct ramen_4_deep_metal_buffer* input_buffer,
    size_t input_offset,
    const struct ramen_4_deep_metal_buffer* output_buffer,
    size_t output_offset,
    size_t size);

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_encode_launch_kernel(
    const struct ramen_4_deep_metal_command_buffer* command_buffer,
    const struct ramen_4_deep_metal_function* function,
    size_t threadgroup_size_x,
    size_t threadgroup_size_y,
    size_t threadgroup_size_z,
    size_t num_threadgroups_x,
    size_t num_threadgroups_y,
    size_t num_threadgroups_z,
    size_t params_size,
    const void* params,
    size_t num_device_buffers,
    const struct ramen_4_deep_metal_buffer** device_buffers,
    const size_t* device_buffer_offsets,
    size_t threadgroup_buffer_size);

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_commit(
    const struct ramen_4_deep_metal_command_buffer* command_buffer);

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_wait_completion(
    const struct ramen_4_deep_metal_command_buffer* command_buffer,
    double* elapsed_seconds);

enum ramen_4_deep_status ramen_4_deep_metal_command_buffer_release(
    struct ramen_4_deep_metal_command_buffer* command_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif
