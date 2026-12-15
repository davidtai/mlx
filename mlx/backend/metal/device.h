// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <Metal/Metal.hpp>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "mlx/array.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/device.h"
#include "mlx/small_unordered_set.h"

namespace mlx::core::metal {

using MTLFCList =
    std::vector<std::tuple<const void*, MTL::DataType, NS::UInteger>>;

class Device;
class CompiledPlan;

namespace detail {
class GraphRecorder;
} // namespace detail

class MLX_API CommandEncoder {
 public:
  CommandEncoder(Device& d, int index, ResidencySets& residency_sets);
  ~CommandEncoder();

  CommandEncoder(const CommandEncoder&) = delete;
  CommandEncoder& operator=(const CommandEncoder&) = delete;

  struct ConcurrentContext {
    ConcurrentContext(CommandEncoder& enc) : enc(enc) {
      enc.concurrent_ = true;
      if (enc.recorder_) [[unlikely]] {
        enc.record_concurrent_begin_();
      }
    }
    ~ConcurrentContext() {
      enc.concurrent_ = false;
      if (enc.recorder_) [[unlikely]] {
        enc.record_concurrent_end_();
      }
      enc.prev_outputs_.insert(
          enc.concurrent_outputs_.begin(), enc.concurrent_outputs_.end());
      enc.concurrent_outputs_.clear();
    }

   private:
    CommandEncoder& enc;
  };

  void set_buffer(const MTL::Buffer* buf, int idx, int64_t offset = 0);
  void set_input_array(const array& a, int idx, int64_t offset = 0);
  void set_output_array(array& a, int idx, int64_t offset = 0);
  void register_output_array(const array& a);

  void add_temporary(array arr);
  void add_temporaries(std::vector<array> arrays);

  void dispatch_threadgroups(MTL::Size grid_dims, MTL::Size group_dims);
  void dispatch_threads(MTL::Size grid_dims, MTL::Size group_dims);
  void maybeInsertBarrier();

  void set_compute_pipeline_state(MTL::ComputePipelineState* kernel) {
    if (recorder_) [[unlikely]] {
      record_pipeline_(kernel);
    }
    get_command_encoder()->setComputePipelineState(kernel);
  }

  template <typename Vec, typename = std::enable_if_t<is_vector_v<Vec>>>
  void set_vector_bytes(const Vec& vec, size_t nelems, int idx) {
    using T = typename Vec::value_type;
    if (nelems > 0) {
      set_bytes_impl(vec.data(), nelems * sizeof(T), idx);
    } else {
      T val{};
      set_bytes_impl(&val, sizeof(T), idx);
    }
  }
  template <typename Vec, typename = std::enable_if_t<is_vector_v<Vec>>>
  void set_vector_bytes(const Vec& vec, int idx) {
    return set_vector_bytes(vec, vec.size(), idx);
  }

  template <typename T>
  void set_bytes(const T* v, int n, int idx) {
    set_bytes_impl(v, static_cast<size_t>(n) * sizeof(T), idx);
  }

  template <typename T>
  void set_bytes(const T& v, int idx) {
    set_bytes_impl(&v, sizeof(T), idx);
  }

  void set_threadgroup_memory_length(size_t length, int idx) {
    if (recorder_) [[unlikely]] {
      record_threadgroup_memory_length_(length, idx);
    }
    get_command_encoder()->setThreadgroupMemoryLength(length, idx);
  }

  ConcurrentContext start_concurrent() {
    return ConcurrentContext(*this);
  }

  void barrier();
  void end_encoding(bool wait_in_flight = false);
  void wait_event(Event event, uint64_t value);
  void signal_event(Event event, uint64_t value);
  bool needs_commit() const;
  void commit(std::function<void()> completion = nullptr);
  void synchronize();
#ifndef NDEBUG
  void verify_graph(
      const char* primitive_name,
      const std::vector<array>& inputs,
      const std::vector<array>& outputs);
#endif

  MTL::CommandBuffer* get_command_buffer() const {
    return buffer_.get();
  }

  void set_recorder(detail::GraphRecorder* recorder) {
    recorder_ = recorder;
  }
  void set_suppress_auto_commit(bool suppress) {
    suppress_auto_commit_ = suppress;
  }

 private:
  friend class CompiledPlan;

  MTL::ComputeCommandEncoder* get_command_encoder();
  void
  set_input_array_impl(const array& a, int idx, int64_t offset, bool is_output);
  void register_output_array_impl(const array& a, bool from_set_output);
  void set_bytes_impl(const void* data, size_t nbytes, int idx) {
    if (recorder_) [[unlikely]] {
      record_bytes_(data, nbytes, idx);
    }
    get_command_encoder()->setBytes(data, nbytes, idx);
  }
  void record_pipeline_(MTL::ComputePipelineState* kernel);
  void record_bytes_(const void* data, size_t nbytes, int idx);
  void record_threadgroup_memory_length_(size_t length, int idx);
  void record_concurrent_begin_();
  void record_concurrent_end_();

  Device& device_;
  bool exiting_{false};
  detail::GraphRecorder* recorder_{nullptr};
  bool suppress_auto_commit_{false};

  // Buffer that stores encoded commands.
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::CommandBuffer> buffer_;
  int buffer_ops_{0};
  size_t buffer_sizes_{0};

  // The residency set and how many of its sets this queue has attached.
  ResidencySets& residency_sets_;
  uint64_t sets_attached_{0};

  // The events hooked to current command buffer.
  std::vector<Event> wait_events_;
  std::vector<std::tuple<Event, uint64_t>> signal_events_;

  // Error from previous commited command buffer.
  Error error_;

  // Encoder for issuing GPU commands.
  // The members are used within a single ComputeCommandEncoder and will be
  // reset after calling end_encoding().
  NS::SharedPtr<MTL::ComputeCommandEncoder> encoder_;
  NS::SharedPtr<MTL::Fence> fence_;
  bool needs_barrier_{false};
  bool concurrent_{false};
  std::vector<array> temporaries_;
  SmallUnorderedSet<MTL::Resource*> prev_inputs_;
  SmallUnorderedSet<MTL::Resource*> prev_outputs_;
  SmallUnorderedSet<MTL::Resource*> next_inputs_;
  SmallUnorderedSet<MTL::Resource*> next_outputs_;
  SmallUnorderedSet<MTL::Resource*> concurrent_outputs_;
  SmallUnorderedSet<const void*> all_inputs_;
  SmallUnorderedSet<const void*> all_outputs_;
#ifndef NDEBUG
  std::vector<void*> registered_data_ptrs_;
#endif

  // A map of prior command encoder outputs to their corresponding fence.
  std::unordered_map<const void*, NS::SharedPtr<MTL::Fence>> prev_ce_outputs_;
  std::mutex outputs_mtx_;
};

class MLX_API Device {
 public:
  Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device();

  MTL::Device* mtl_device() {
    return device_.get();
  };

  const std::string& get_architecture() const {
    return arch_;
  }
  int get_architecture_gen() const {
    return arch_gen_;
  }
  std::tuple<int, int> get_default_max_ops_mb_per_buffer() const {
    return std::make_tuple(max_ops_per_buffer_, max_mb_per_buffer_);
  }

  MTL::Library* get_library(
      const std::string& name,
      const std::string& path = "");

  MTL::Library* get_library(
      const std::string& name,
      const fast::CompileOptions& compile_options,
      const std::function<std::string(void)>& builder);

  MTL::Library* get_library(
      const std::string& name,
      const std::function<std::string(void)>& builder) {
    return get_library(name, {}, builder);
  }

  void clear_library(const std::string& name);

  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  ResidencySets& residency_sets() {
    return residency_sets_;
  }

 private:
  NS::SharedPtr<MTL::Library> build_library_(
      const std::string& source_string,
      const fast::CompileOptions& compile_options = {});

  NS::SharedPtr<MTL::Function> get_function_(
      const std::string& name,
      MTL::Library* mtl_lib);
  NS::SharedPtr<MTL::Function> get_function_(
      const std::string& name,
      const std::string& specialized_name,
      const MTLFCList& func_consts,
      MTL::Library* mtl_lib);

  NS::SharedPtr<MTL::LinkedFunctions> get_linked_functions_(
      const std::vector<MTL::Function*>& funcs);

  NS::SharedPtr<MTL::ComputePipelineState> get_kernel_(
      const std::string& name,
      const MTL::Function* mtl_function);
  NS::SharedPtr<MTL::ComputePipelineState> get_kernel_(
      const std::string& name,
      const MTL::Function* mtl_function,
      const MTL::LinkedFunctions* linked_functions);

  MTL::ComputePipelineState* get_kernel_(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name,
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  NS::SharedPtr<MTL::Device> device_;
  ResidencySets residency_sets_;

  std::shared_mutex kernel_mtx_;
  std::shared_mutex library_mtx_;
  std::unordered_map<std::string, NS::SharedPtr<MTL::Library>> library_map_;
  NS::SharedPtr<MTL::Library> default_library_;
  std::unordered_map<
      MTL::Library*,
      std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>>>
      library_kernels_;
  std::string arch_;
  int arch_gen_;
  int max_ops_per_buffer_;
  int max_mb_per_buffer_;
};

MLX_API Device& device(mlx::core::Device);
MLX_API CommandEncoder& get_command_encoder(Stream s);

std::unordered_map<int, CommandEncoder>& get_command_encoders();
std::unordered_map<int, CommandEncoder>& get_global_command_encoders();
NS::SharedPtr<NS::AutoreleasePool> new_scoped_memory_pool();

// Number of GPU cores, or 0 when it is not known.
int gpu_core_count();

} // namespace mlx::core::metal
