// Copyright © 2026 Apple Inc.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Metal/Metal.hpp>

#include "mlx/array.h"
#include "mlx/precompiled_graph_impl.h"

namespace mlx::core::metal {

namespace detail {

class GraphRecorder {
 public:
  static constexpr int kMaxBufferSlots = 31;
  static constexpr int kMaxTgMemSlots = 31;
  static constexpr size_t kMaxInlineBytes = 4096;

  enum class SlotKind : uint8_t { Empty = 0, Buffer = 1, Bytes = 2 };

  struct RecordedSlot {
    SlotKind kind{SlotKind::Empty};
    const void* buffer{nullptr};
    int64_t offset{0};
    bool is_read{false};
    bool is_write{false};
    uint64_t gen{0};
    std::vector<uint8_t> bytes;
  };

  struct RecordedTgMem {
    bool active{false};
    size_t length{0};
    uint64_t gen{0};
  };

  struct BufferSpanInfo {
    size_t required_bytes{0};
    bool requires_full_buf{false};
  };

  struct RecordedBufferArg {
    uint8_t slot;
    const void* buffer;
    int64_t offset;
    bool is_read;
    bool is_write;
  };

  struct RecordedBytesArg {
    uint8_t slot;
    std::vector<uint8_t> data;
  };

  struct RecordedTgMemArg {
    uint8_t slot;
    size_t length;
  };

  struct RecordedOp {
    MTL::ComputePipelineState* pipeline{nullptr};
    MTL::Size grid_dims{0, 0, 0};
    MTL::Size group_dims{0, 0, 0};
    bool use_threadgroups{false};
    bool barrier_before{false};
    bool explicit_barrier_before{false};
    uint32_t concurrent_group{0};
    uint32_t epoch{0};
    std::vector<RecordedBufferArg> buffers;
    std::vector<const void*> extra_writes;
    std::vector<RecordedBytesArg> bytes;
    std::vector<RecordedTgMemArg> tgmem;
  };

  void on_primitive_begin();
  void record_pipeline(MTL::ComputePipelineState* pso);
  void
  record_array(const array& a, int idx, int64_t byte_offset, bool is_output);
  void record_register_output(const array& a);
  void record_bytes(const void* data, size_t nbytes, int idx);
  void record_threadgroup_memory_length(size_t length, int idx);
  void record_barrier(bool is_explicit = false);
  void record_concurrent_begin();
  void record_concurrent_end();
  void record_dispatch(
      bool use_threadgroups,
      MTL::Size grid_dims,
      MTL::Size group_dims);
  void mark_unsupported(std::string reason);

  bool has_error() const {
    return !error_msg_.empty();
  }
  const std::string& error_message() const {
    return error_msg_;
  }

  std::vector<RecordedOp>& ops() {
    return ops_;
  }
  const std::unordered_map<const void*, std::shared_ptr<array::Data>>&
  retained_data() const {
    return retained_data_;
  }
  const std::unordered_map<const void*, BufferSpanInfo>& buffer_spans() const {
    return buffer_spans_;
  }

 private:
  void clear_active_slots();
  void clear_slots_older_than(uint64_t min_gen);
  void
  track_array_span(const array& a, int64_t total_offset, bool has_bound_offset);

  MTL::ComputePipelineState* cur_pso_{nullptr};
  bool dispatched_since_pso_{false};
  bool pending_barrier_{false};
  bool pending_explicit_barrier_{false};
  uint32_t next_concurrent_group_{0};
  uint32_t cur_concurrent_group_{0};
  uint32_t concurrent_depth_{0};
  uint64_t dispatch_gen_{0};
  std::array<RecordedSlot, kMaxBufferSlots> cur_slots_;
  std::array<RecordedTgMem, kMaxTgMemSlots> cur_tgmem_;
  std::unordered_set<const void*> cur_registered_outputs_;
  std::vector<RecordedOp> ops_;
  std::unordered_map<const void*, std::shared_ptr<array::Data>> retained_data_;
  std::unordered_map<const void*, BufferSpanInfo> buffer_spans_;
  std::string error_msg_;
};

} // namespace detail

class CompiledPlan final : public PrecompiledGraph::Impl,
                           public std::enable_shared_from_this<CompiledPlan> {
 public:
  enum class BufferSource : uint8_t {
    Input = 0,
    Output = 1,
    Arena = 2,
    Constant = 3,
    Null = 4,
  };

  struct BufferBinding {
    uint8_t slot;
    BufferSource source;
    uint32_t index;
    int64_t offset;
  };

  struct BytesBinding {
    uint8_t slot;
    uint32_t data_offset;
    uint32_t size;
  };

  struct TgMemBinding {
    uint8_t slot;
    size_t length;
  };

  struct CompiledOp {
    MTL::ComputePipelineState* pipeline{nullptr};
    MTL::Size grid_dims{0, 0, 0};
    MTL::Size group_dims{0, 0, 0};
    uint32_t buf_begin{0};
    uint16_t buf_count{0};
    uint32_t bytes_begin{0};
    uint16_t bytes_count{0};
    uint32_t tgmem_begin{0};
    uint16_t tgmem_count{0};
    bool use_threadgroups{false};
    bool barrier_before{false};
  };

  struct InputSpec {
    Shape shape;
    Dtype dtype{float32};
    Strides strides;
    array::Flags flags{true, true, true};
    size_t data_size{0};
    bool is_empty{false};
    int64_t min_rel_offset{0};
    int64_t max_rel_offset{0};
    size_t min_tail_bytes{0};
  };

  enum class OutputKind : uint8_t {
    Allocated = 0,
    PassthroughInput = 1,
    AliasOutput = 2,
    Constant = 3,
    Empty = 4,
  };

  struct OutputSpec {
    OutputKind kind{OutputKind::Allocated};
    Shape shape;
    Dtype dtype{float32};
    Strides strides;
    array::Flags flags{true, true, true};
    size_t data_size{0};
    int64_t offset{0};
    size_t backing_bytes{0};
    int64_t min_rel_offset{0};
    uint32_t source_index{0}; // input idx, primary output idx, or constant idx
    int64_t rel_offset{0}; // byte delta relative to source
  };

  explicit CompiledPlan(Stream stream, bool reuse_outputs = true);
  ~CompiledPlan() override;

  std::vector<array> run(const std::vector<array>& inputs, bool async)
      const override;

  std::vector<array> run_lazy(const std::vector<array>& inputs) const override;

  void eval_into_encoder(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) const;

  std::vector<Shape> output_shapes() const;

  size_t num_ops() const override {
    return ops_.size();
  }
  size_t num_barriers() const override {
    return num_barriers_;
  }
  size_t arena_bytes() const override {
    return arena_bytes_;
  }
  size_t num_inputs() const override {
    return input_specs_.size();
  }
  size_t num_outputs() const override {
    return output_specs_.size();
  }

 private:
  friend std::shared_ptr<PrecompiledGraph::Impl> precompile_graph_metal(
      const std::function<std::vector<array>(const std::vector<array>&)>& fun,
      const std::vector<array>& sample_inputs,
      Stream s,
      PrecompiledGraphOptions opts);

  void validate_inputs(const std::vector<array>& inputs) const;
  std::shared_ptr<array::Data> acquire_output_data(
      size_t out_idx,
      const OutputSpec& spec) const;

  Stream stream_;
  bool reuse_outputs_{true};

  std::vector<InputSpec> input_specs_;
  std::vector<OutputSpec> output_specs_;

  std::vector<NS::SharedPtr<MTL::ComputePipelineState>> pipelines_;
  std::vector<std::shared_ptr<array::Data>> constants_;
  std::vector<const MTL::Buffer*> const_bufs_;

  std::shared_ptr<allocator::Data> arena_;
  const MTL::Buffer* arena_buf_{nullptr};
  size_t arena_bytes_{0};

  std::vector<CompiledOp> ops_;
  size_t num_barriers_{0};
  std::vector<BufferBinding> buf_bindings_;
  std::vector<BytesBinding> bytes_bindings_;
  std::vector<uint8_t> bytes_blob_;
  std::vector<TgMemBinding> tgmem_bindings_;

  mutable std::mutex out_pool_mtx_;
  mutable std::vector<std::vector<std::shared_ptr<array::Data>>> out_pool_;
  static constexpr size_t kMaxOutputPoolSlots = 4;
};

} // namespace mlx::core::metal
