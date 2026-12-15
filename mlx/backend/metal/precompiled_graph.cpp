// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/precompiled_graph.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "mlx/allocator.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/event.h"
#include "mlx/compile.h"
#include "mlx/event.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/transforms_impl.h"
#include "mlx/utils.h"

namespace mlx::core::metal {

namespace {

constexpr size_t kArenaAlign = 256;

size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

void attach_shared_view(
    array& out,
    Dtype dtype,
    const Strides& strides,
    array::Flags flags,
    size_t data_size,
    int64_t byte_offset,
    const std::shared_ptr<array::Data>& data_ptr,
    allocator::Buffer buf,
    const array* other_array = nullptr) {
  if (other_array != nullptr) {
    int64_t delta = byte_offset - other_array->offset();
    size_t isize = size_of(dtype);
    if (isize > 0 && (delta % static_cast<int64_t>(isize) == 0)) {
      out.copy_shared_buffer(
          *other_array,
          strides,
          flags,
          data_size,
          delta / static_cast<int64_t>(isize));
      return;
    }
  }
  allocator::Data alias_data(buf, [keep = data_ptr](allocator::Buffer) {});
  out.set_data(std::move(alias_data), data_size, strides, flags, byte_offset);
}

array make_probe_input(const array& src, CompiledPlan::InputSpec& spec) {
  spec.shape = src.shape();
  spec.dtype = src.dtype();
  spec.strides = src.strides();
  spec.flags = src.flags();
  spec.data_size = src.data_size();
  spec.is_empty = (src.buffer().ptr() == nullptr) ||
      (src.size() == 0 && src.data_size() == 0);
  spec.min_rel_offset = 0;
  spec.max_rel_offset = 0;

  if (spec.is_empty) {
    spec.min_tail_bytes = 0;
    array probe(src.shape(), src.dtype(), nullptr, {});
    probe.set_data(
        allocator::malloc(0), src.data_size(), src.strides(), src.flags(), 0);
    probe.set_status(array::Status::available);
    return probe;
  }

  bool has_negative_stride = false;
  for (auto st : src.strides()) {
    if (st < 0) {
      has_negative_stride = true;
      break;
    }
  }

  array probe(src.shape(), src.dtype(), nullptr, {});
  if (!has_negative_stride) {
    size_t buf_size = src.buffer_size();
    size_t src_off = static_cast<size_t>(std::max<int64_t>(0, src.offset()));
    size_t avail = (buf_size > src_off) ? (buf_size - src_off) : 0;
    size_t wanted = src.data_size() * src.itemsize();
    if (wanted == 0 && src.size() > 0) {
      wanted = src.itemsize();
    }
    size_t copy_bytes = std::min(wanted, avail);
    if (copy_bytes == 0 && avail > 0 && src.size() > 0) {
      copy_bytes = std::min(src.itemsize(), avail);
    }
    auto data = allocator::malloc(copy_bytes);
    if (copy_bytes > 0) {
      std::memcpy(
          data.buffer().raw_ptr(),
          static_cast<const char*>(src.buffer().raw_ptr()) + src.offset(),
          copy_bytes);
    }
    probe.set_data(
        std::move(data), src.data_size(), src.strides(), src.flags(), 0);
    spec.min_tail_bytes = copy_bytes;
  } else {
    size_t buf_bytes = src.buffer_size();
    auto data = allocator::malloc(buf_bytes);
    if (buf_bytes > 0) {
      std::memcpy(data.buffer().raw_ptr(), src.buffer().raw_ptr(), buf_bytes);
    }
    probe.set_data(
        std::move(data),
        src.data_size(),
        src.strides(),
        src.flags(),
        src.offset());
    spec.min_tail_bytes = 0;
  }
  probe.set_status(array::Status::available);
  return probe;
}

bool flags_compatible(
    const array::Flags& actual,
    const array::Flags& expected) {
  if (actual.row_contiguous != expected.row_contiguous) {
    return false;
  }
  if (!expected.row_contiguous) {
    if (actual.col_contiguous != expected.col_contiguous ||
        actual.contiguous != expected.contiguous) {
      return false;
    }
  }
  return true;
}

bool strides_compatible(
    const Shape& shape,
    const Strides& actual,
    const Strides& expected) {
  if (actual.size() != expected.size()) {
    return false;
  }
  for (size_t d = 0; d < shape.size(); ++d) {
    // Dimensions with extent <= 1 only ever index coordinate 0 (0 * stride ==
    // 0), so a sliced size-1 view (e.g. [1, 3, 8192] sliced from [1, 7, 8192])
    // has identical physical element layout to a freshly allocated [1, 3,
    // 8192].
    if (shape[d] > 1 && actual[d] != expected[d]) {
      return false;
    }
  }
  return true;
}

class PrecompiledGraphPrimitive final : public Primitive {
 public:
  PrecompiledGraphPrimitive(
      Stream stream,
      std::shared_ptr<const CompiledPlan> plan)
      : Primitive(stream), plan_(std::move(plan)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "[PrecompiledGraph] Cannot evaluate Metal PrecompiledGraphPrimitive "
        "on CPU.");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    plan_->eval_into_encoder(inputs, outputs);
  }

  const char* name() const override {
    return "PrecompiledGraph";
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PrecompiledGraphPrimitive*>(&other);
    return rhs != nullptr && rhs->plan_.get() == plan_.get();
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return plan_->output_shapes();
  }

 private:
  std::shared_ptr<const CompiledPlan> plan_;
};

} // namespace

namespace detail {

void GraphRecorder::clear_active_slots() {
  for (auto& s : cur_slots_) {
    s.kind = SlotKind::Empty;
    s.buffer = nullptr;
    s.offset = 0;
    s.is_read = false;
    s.is_write = false;
    s.gen = 0;
    s.bytes.clear();
  }
  for (auto& t : cur_tgmem_) {
    t.active = false;
    t.length = 0;
    t.gen = 0;
  }
  cur_registered_outputs_.clear();
}

void GraphRecorder::clear_slots_older_than(uint64_t min_gen) {
  for (auto& s : cur_slots_) {
    if (s.kind != SlotKind::Empty && s.gen < min_gen) {
      s.kind = SlotKind::Empty;
      s.buffer = nullptr;
      s.offset = 0;
      s.is_read = false;
      s.is_write = false;
      s.gen = 0;
      s.bytes.clear();
    }
  }
  for (auto& t : cur_tgmem_) {
    if (t.active && t.gen < min_gen) {
      t.active = false;
      t.length = 0;
      t.gen = 0;
    }
  }
}

void GraphRecorder::track_array_span(
    const array& a,
    int64_t total_offset,
    bool has_bound_offset) {
  const void* ptr = a.buffer().ptr();
  if (ptr == nullptr) {
    return;
  }
  const size_t buf_len = static_cast<const MTL::Buffer*>(ptr)->length();
  auto& span = buffer_spans_[ptr];
  if (span.requires_full_buf) {
    span.required_bytes = buf_len;
    return;
  }
  for (auto st : a.strides()) {
    if (st < 0) {
      span.requires_full_buf = true;
      span.required_bytes = buf_len;
      return;
    }
  }
  const size_t elem_count =
      std::max<size_t>(a.data_size(), a.size() > 0 ? 1 : 0);
  const size_t span_bytes = elem_count * a.itemsize();
  const size_t end_a =
      static_cast<size_t>(std::max<int64_t>(0, a.offset())) + span_bytes;
  size_t end_total = end_a;
  if (has_bound_offset) {
    const size_t end_bind =
        static_cast<size_t>(std::max<int64_t>(0, total_offset)) + span_bytes;
    end_total = std::max(end_total, end_bind);
  }
  span.required_bytes =
      std::max(span.required_bytes, std::min(end_total, buf_len));
}

void GraphRecorder::on_primitive_begin() {
  clear_active_slots();
  cur_pso_ = nullptr;
  dispatched_since_pso_ = false;
}

void GraphRecorder::record_pipeline(MTL::ComputePipelineState* pso) {
  if (dispatched_since_pso_) {
    clear_slots_older_than(dispatch_gen_);
    dispatched_since_pso_ = false;
  }
  cur_pso_ = pso;
}

void GraphRecorder::record_array(
    const array& a,
    int idx,
    int64_t byte_offset,
    bool is_output) {
  if (idx < 0 || idx >= kMaxBufferSlots) {
    mark_unsupported(
        "[precompile_graph] Buffer slot index out of range (" +
        std::to_string(idx) + ").");
    return;
  }
  const void* ptr = a.buffer().ptr();
  if (ptr != nullptr) {
    if (auto it = retained_data_.find(ptr); it == retained_data_.end()) {
      retained_data_.emplace(ptr, a.data_shared_ptr());
    }
    track_array_span(a, byte_offset, /*has_bound_offset=*/true);
  }
  auto& slot = cur_slots_[idx];
  slot.kind = SlotKind::Buffer;
  slot.buffer = ptr;
  slot.offset = byte_offset;
  slot.is_read = !is_output;
  slot.is_write =
      is_output || (ptr != nullptr && cur_registered_outputs_.count(ptr) != 0);
  slot.gen = dispatch_gen_;
  slot.bytes.clear();
}

void GraphRecorder::record_register_output(const array& a) {
  const void* ptr = a.buffer().ptr();
  if (ptr == nullptr) {
    return;
  }
  if (auto it = retained_data_.find(ptr); it == retained_data_.end()) {
    retained_data_.emplace(ptr, a.data_shared_ptr());
  }
  track_array_span(a, a.offset(), /*has_bound_offset=*/false);
  cur_registered_outputs_.insert(ptr);
  for (auto& slot : cur_slots_) {
    if (slot.kind == SlotKind::Buffer && slot.buffer == ptr) {
      slot.is_write = true;
    }
  }
}

void GraphRecorder::record_bytes(const void* data, size_t nbytes, int idx) {
  if (idx < 0 || idx >= kMaxBufferSlots) {
    mark_unsupported(
        "[precompile_graph] Bytes slot index out of range (" +
        std::to_string(idx) + ").");
    return;
  }
  if (nbytes > kMaxInlineBytes) {
    mark_unsupported(
        "[precompile_graph] setBytes payload exceeds Metal 4096-byte limit.");
    return;
  }
  auto& slot = cur_slots_[idx];
  slot.kind = SlotKind::Bytes;
  slot.buffer = nullptr;
  slot.offset = 0;
  slot.is_read = false;
  slot.is_write = false;
  slot.gen = dispatch_gen_;
  slot.bytes.resize(nbytes);
  if (nbytes > 0 && data != nullptr) {
    std::memcpy(slot.bytes.data(), data, nbytes);
  }
}

void GraphRecorder::record_threadgroup_memory_length(size_t length, int idx) {
  if (idx < 0 || idx >= kMaxTgMemSlots) {
    mark_unsupported(
        "[precompile_graph] Threadgroup memory slot index out of range (" +
        std::to_string(idx) + ").");
    return;
  }
  cur_tgmem_[idx].active = true;
  cur_tgmem_[idx].length = length;
  cur_tgmem_[idx].gen = dispatch_gen_;
}

void GraphRecorder::record_barrier(bool is_explicit) {
  pending_barrier_ = true;
  if (is_explicit) {
    pending_explicit_barrier_ = true;
  }
}

void GraphRecorder::record_concurrent_begin() {
  if (concurrent_depth_++ == 0) {
    cur_concurrent_group_ = ++next_concurrent_group_;
  }
}

void GraphRecorder::record_concurrent_end() {
  if (concurrent_depth_ > 0 && --concurrent_depth_ == 0) {
    cur_concurrent_group_ = 0;
  }
}

void GraphRecorder::record_dispatch(
    bool use_threadgroups,
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  if (cur_pso_ == nullptr) {
    mark_unsupported(
        "[precompile_graph] Dispatch recorded without an active compute "
        "pipeline state.");
    return;
  }

  RecordedOp op;
  op.pipeline = cur_pso_;
  op.grid_dims = grid_dims;
  op.group_dims = group_dims;
  op.use_threadgroups = use_threadgroups;
  op.barrier_before = pending_barrier_;
  op.explicit_barrier_before = pending_explicit_barrier_;
  op.concurrent_group = cur_concurrent_group_;
  pending_barrier_ = false;
  pending_explicit_barrier_ = false;

  for (int i = 0; i < kMaxBufferSlots; ++i) {
    const auto& s = cur_slots_[i];
    if (s.kind == SlotKind::Buffer) {
      op.buffers.push_back(
          RecordedBufferArg{
              static_cast<uint8_t>(i),
              s.buffer,
              s.offset,
              s.is_read,
              s.is_write});
    } else if (s.kind == SlotKind::Bytes) {
      op.bytes.push_back(RecordedBytesArg{static_cast<uint8_t>(i), s.bytes});
    }
  }
  if (!cur_registered_outputs_.empty()) {
    for (const void* ptr : cur_registered_outputs_) {
      bool found_as_write = false;
      for (const auto& b : op.buffers) {
        if (b.buffer == ptr && b.is_write) {
          found_as_write = true;
          break;
        }
      }
      if (!found_as_write) {
        op.extra_writes.push_back(ptr);
      }
    }
    cur_registered_outputs_.clear();
  }
  for (int i = 0; i < kMaxTgMemSlots; ++i) {
    const auto& t = cur_tgmem_[i];
    if (t.active) {
      op.tgmem.push_back(RecordedTgMemArg{static_cast<uint8_t>(i), t.length});
    }
  }

  ops_.push_back(std::move(op));
  ++dispatch_gen_;
  dispatched_since_pso_ = true;
}

void GraphRecorder::mark_unsupported(std::string reason) {
  if (error_msg_.empty()) {
    error_msg_ = std::move(reason);
  }
}

} // namespace detail

CompiledPlan::CompiledPlan(Stream stream, bool reuse_outputs)
    : stream_(stream), reuse_outputs_(reuse_outputs) {}

CompiledPlan::~CompiledPlan() {
  auto pool = new_scoped_memory_pool();
  pipelines_.clear();
  out_pool_.clear();
  arena_.reset();
  constants_.clear();
}

std::vector<Shape> CompiledPlan::output_shapes() const {
  std::vector<Shape> shapes;
  shapes.reserve(output_specs_.size());
  for (const auto& spec : output_specs_) {
    shapes.push_back(spec.shape);
  }
  return shapes;
}

std::shared_ptr<array::Data> CompiledPlan::acquire_output_data(
    size_t out_idx,
    const OutputSpec& spec) const {
  if (!reuse_outputs_ || spec.backing_bytes == 0) {
    return std::make_shared<array::Data>(allocator::malloc(spec.backing_bytes));
  }
  {
    std::lock_guard lk(out_pool_mtx_);
    const auto& slots = out_pool_[out_idx];
    for (const auto& slot : slots) {
      if (slot.use_count() == 1) {
        // Establish acquire ordering with the releasing decrement on the Metal
        // completion handler / prior array destructor thread before reusing.
        std::atomic_thread_fence(std::memory_order_acquire);
        return slot;
      }
    }
  }
  auto fresh =
      std::make_shared<array::Data>(allocator::malloc(spec.backing_bytes));
  {
    std::lock_guard lk(out_pool_mtx_);
    auto& slots = out_pool_[out_idx];
    if (slots.size() < kMaxOutputPoolSlots) {
      slots.push_back(fresh);
    }
  }
  return fresh;
}

void CompiledPlan::validate_inputs(const std::vector<array>& inputs) const {
  if (inputs.size() != input_specs_.size()) {
    std::ostringstream msg;
    msg << "[PrecompiledGraph] Expected " << input_specs_.size()
        << " inputs but got " << inputs.size() << ".";
    throw std::invalid_argument(msg.str());
  }

  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& in = inputs[i];
    const auto& spec = input_specs_[i];
    if (in.shape() != spec.shape) {
      std::ostringstream msg;
      msg << "[PrecompiledGraph] Input " << i << " shape mismatch: expected "
          << spec.shape << ", got " << in.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    if (in.dtype() != spec.dtype) {
      std::ostringstream msg;
      msg << "[PrecompiledGraph] Input " << i << " dtype mismatch: expected "
          << spec.dtype << ", got " << in.dtype() << ".";
      throw std::invalid_argument(msg.str());
    }
    if (!strides_compatible(spec.shape, in.strides(), spec.strides)) {
      std::ostringstream msg;
      msg << "[PrecompiledGraph] Input " << i << " strides mismatch.";
      throw std::invalid_argument(msg.str());
    }
    if (!flags_compatible(in.flags(), spec.flags)) {
      std::ostringstream msg;
      msg << "[PrecompiledGraph] Input " << i << " contiguity flags mismatch.";
      throw std::invalid_argument(msg.str());
    }
    if (!spec.is_empty) {
      if (in.buffer().ptr() == nullptr) {
        std::ostringstream msg;
        msg << "[PrecompiledGraph] Input " << i
            << " has a null backing buffer.";
        throw std::invalid_argument(msg.str());
      }
      if (in.offset() + spec.min_rel_offset < 0) {
        std::ostringstream msg;
        msg << "[PrecompiledGraph] Input " << i
            << " offset is smaller than required by compiled bindings.";
        throw std::invalid_argument(msg.str());
      }
      if (in.offset() + spec.max_rel_offset >
          static_cast<int64_t>(in.buffer_size())) {
        std::ostringstream msg;
        msg << "[PrecompiledGraph] Input " << i
            << " offset plus binding exceeds backing buffer size.";
        throw std::invalid_argument(msg.str());
      }
      if (spec.min_tail_bytes > 0) {
        if (in.offset() < 0 ||
            static_cast<size_t>(in.offset()) + spec.min_tail_bytes >
                in.buffer_size()) {
          std::ostringstream msg;
          msg << "[PrecompiledGraph] Input " << i
              << " backing buffer is smaller than captured span.";
          throw std::invalid_argument(msg.str());
        }
      }
    }
  }
}

std::vector<array> CompiledPlan::run(
    const std::vector<array>& inputs,
    bool async) const {
  auto outputs = run_lazy(inputs);
  if (!outputs.empty()) {
    if (async) {
      async_eval(outputs);
    } else {
      eval(outputs);
    }
  }
  return outputs;
}

std::vector<array> CompiledPlan::run_lazy(
    const std::vector<array>& inputs) const {
  if (inputs.size() != input_specs_.size()) {
    std::ostringstream msg;
    msg << "[PrecompiledGraph] Expected " << input_specs_.size()
        << " inputs but got " << inputs.size() << ".";
    throw std::invalid_argument(msg.str());
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& in = inputs[i];
    const auto& spec = input_specs_[i];
    if (in.shape() != spec.shape) {
      std::ostringstream msg;
      msg << "[PrecompiledGraph] Input " << i << " shape mismatch: expected "
          << spec.shape << ", got " << in.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    if (in.dtype() != spec.dtype) {
      std::ostringstream msg;
      msg << "[PrecompiledGraph] Input " << i << " dtype mismatch: expected "
          << spec.dtype << ", got " << in.dtype() << ".";
      throw std::invalid_argument(msg.str());
    }
  }
  if (output_specs_.empty()) {
    return {};
  }
  std::vector<Shape> out_shapes;
  out_shapes.reserve(output_specs_.size());
  std::vector<Dtype> out_dtypes;
  out_dtypes.reserve(output_specs_.size());
  for (const auto& spec : output_specs_) {
    out_shapes.push_back(spec.shape);
    out_dtypes.push_back(spec.dtype);
  }
  return array::make_arrays(
      std::move(out_shapes),
      out_dtypes,
      std::make_shared<PrecompiledGraphPrimitive>(stream_, shared_from_this()),
      inputs);
}

void CompiledPlan::eval_into_encoder(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) const {
  auto& ce = metal::get_command_encoder(stream_);
  ce.error_.check();
  if (ce.recorder_) {
    ce.recorder_->mark_unsupported(
        "[PrecompiledGraph] Nested PrecompiledGraph capture is not supported.");
    throw std::runtime_error(
        "[PrecompiledGraph] Nested PrecompiledGraph capture is not supported.");
  }

  // 1. Validate inputs (all inputs are now scheduled/evaluated by eval_impl).
  validate_inputs(inputs);

  if (outputs.size() != output_specs_.size()) {
    std::ostringstream msg;
    msg << "[PrecompiledGraph] Expected " << output_specs_.size()
        << " outputs but got " << outputs.size() << ".";
    throw std::runtime_error(msg.str());
  }

  // 2. Populate all outputs in place (gpu::eval / eval_impl own array statuses
  //    and events). Keep shared_ptr<array::Data> for every Allocated output so
  //    out_pool_ use_count() stays >= 2 until the GPU CB actually completes
  //    (including output 0, which gpu::eval removes from its buffers set).
  std::vector<std::shared_ptr<array::Data>> out_keep;
  out_keep.reserve(output_specs_.size());

  for (size_t j = 0; j < output_specs_.size(); ++j) {
    const auto& spec = output_specs_[j];
    switch (spec.kind) {
      case OutputKind::Allocated: {
        auto data_ptr = acquire_output_data(j, spec);
        out_keep.push_back(data_ptr);
        attach_shared_view(
            outputs[j],
            spec.dtype,
            spec.strides,
            spec.flags,
            spec.data_size,
            spec.offset,
            data_ptr,
            data_ptr->buffer(),
            nullptr);
        break;
      }
      case OutputKind::PassthroughInput: {
        const auto& src = inputs[spec.source_index];
        int64_t byte_off = src.offset() + spec.rel_offset;
        if (byte_off < 0) {
          throw std::invalid_argument(
              "[PrecompiledGraph] Passthrough output offset underflow.");
        }
        attach_shared_view(
            outputs[j],
            spec.dtype,
            spec.strides,
            spec.flags,
            spec.data_size,
            byte_off,
            src.data_shared_ptr(),
            src.buffer(),
            &src);
        break;
      }
      case OutputKind::AliasOutput: {
        const auto& primary = outputs[spec.source_index];
        int64_t byte_off = primary.offset() + spec.rel_offset;
        attach_shared_view(
            outputs[j],
            spec.dtype,
            spec.strides,
            spec.flags,
            spec.data_size,
            byte_off,
            primary.data_shared_ptr(),
            primary.buffer(),
            &primary);
        break;
      }
      case OutputKind::Constant: {
        const auto& cdata = constants_[spec.source_index];
        attach_shared_view(
            outputs[j],
            spec.dtype,
            spec.strides,
            spec.flags,
            spec.data_size,
            spec.rel_offset,
            cdata,
            cdata->buffer(),
            nullptr);
        break;
      }
      case OutputKind::Empty: {
        outputs[j].set_data(
            allocator::malloc(0), spec.data_size, spec.strides, spec.flags, 0);
        break;
      }
    }
  }

  // 3. Fast path for zero-op graphs (pure passthrough / constant / empty).
  if (ops_.empty()) {
    return;
  }

  // 4. Gather raw MTL::Buffer* and base offsets for hot loop + input keepalive.
  std::vector<const MTL::Buffer*> in_bufs(inputs.size(), nullptr);
  std::vector<int64_t> in_offsets(inputs.size(), 0);
  std::vector<std::shared_ptr<array::Data>> in_keep;
  in_keep.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    in_bufs[i] = static_cast<const MTL::Buffer*>(inputs[i].buffer().ptr());
    in_offsets[i] = inputs[i].offset();
    if (inputs[i].data_shared_ptr()) {
      in_keep.push_back(inputs[i].data_shared_ptr());
    }
  }

  std::vector<const MTL::Buffer*> out_bufs(outputs.size(), nullptr);
  std::vector<int64_t> out_offsets(outputs.size(), 0);
  for (size_t j = 0; j < outputs.size(); ++j) {
    out_bufs[j] = static_cast<const MTL::Buffer*>(outputs[j].buffer().ptr());
    out_offsets[j] = outputs[j].offset();
  }

  // 5. Open or reuse MLX's active MTL::ComputeCommandEncoder on this stream.
  const bool need_entry_barrier = (ce.encoder_.get() != nullptr) &&
      (ce.buffer_ops_ > 0 || ce.needs_barrier_ || !ce.prev_outputs_.empty() ||
       !ce.next_outputs_.empty() || !ce.prev_inputs_.empty() ||
       !ce.next_inputs_.empty());

  auto* enc = ce.get_command_encoder();
  if (need_entry_barrier) {
    enc->memoryBarrier(MTL::BarrierScopeBuffers);
  }

  auto register_encoder_buffers = [&]() {
    for (const auto* b : in_bufs) {
      if (b != nullptr) {
        ce.all_inputs_.insert(b);
      }
    }
    for (size_t j = 0; j < outputs.size(); ++j) {
      if (output_specs_[j].kind == OutputKind::Allocated &&
          out_bufs[j] != nullptr) {
        ce.all_inputs_.insert(out_bufs[j]);
        ce.all_outputs_.insert(out_bufs[j]);
      }
    }
    if (arena_buf_ != nullptr) {
      ce.all_inputs_.insert(arena_buf_);
      ce.all_outputs_.insert(arena_buf_);
    }
  };

  register_encoder_buffers();

  // 6. Tight dispatch replay loop directly onto enc.
  const MTL::Buffer* arena_buf = arena_buf_;
  const auto* const_bufs = const_bufs_.data();
  const auto* buf_bindings = buf_bindings_.data();
  const auto* bytes_bindings = bytes_bindings_.data();
  const auto* bytes_blob = bytes_blob_.data();
  const auto* tgmem_bindings = tgmem_bindings_.data();
  MTL::ComputePipelineState* cur_pso = nullptr;

  for (size_t op_idx = 0; op_idx < ops_.size(); ++op_idx) {
    const auto& op = ops_[op_idx];
    if (op.barrier_before && !(op_idx == 0 && need_entry_barrier)) {
      enc->memoryBarrier(MTL::BarrierScopeBuffers);
    }
    if (op.pipeline != cur_pso) {
      enc->setComputePipelineState(op.pipeline);
      cur_pso = op.pipeline;
    }

    const auto* b_ptr = buf_bindings + op.buf_begin;
    for (uint16_t k = 0; k < op.buf_count; ++k) {
      const auto& b = b_ptr[k];
      switch (b.source) {
        case BufferSource::Input:
          enc->setBuffer(
              in_bufs[b.index],
              static_cast<NS::UInteger>(in_offsets[b.index] + b.offset),
              b.slot);
          break;
        case BufferSource::Output:
          enc->setBuffer(
              out_bufs[b.index],
              static_cast<NS::UInteger>(out_offsets[b.index] + b.offset),
              b.slot);
          break;
        case BufferSource::Arena:
          enc->setBuffer(
              arena_buf, static_cast<NS::UInteger>(b.offset), b.slot);
          break;
        case BufferSource::Constant:
          enc->setBuffer(
              const_bufs[b.index], static_cast<NS::UInteger>(b.offset), b.slot);
          break;
        case BufferSource::Null:
          enc->setBuffer(nullptr, 0, b.slot);
          break;
      }
    }

    const auto* by_ptr = bytes_bindings + op.bytes_begin;
    for (uint16_t k = 0; k < op.bytes_count; ++k) {
      const auto& by = by_ptr[k];
      if (by.size > 0) {
        enc->setBytes(bytes_blob + by.data_offset, by.size, by.slot);
      }
    }

    const auto* tg_ptr = tgmem_bindings + op.tgmem_begin;
    for (uint16_t k = 0; k < op.tgmem_count; ++k) {
      const auto& tg = tg_ptr[k];
      enc->setThreadgroupMemoryLength(tg.length, tg.slot);
    }

    if (op.use_threadgroups) {
      enc->dispatchThreadgroups(op.grid_dims, op.group_dims);
    } else {
      enc->dispatchThreads(op.grid_dims, op.group_dims);
    }
  }

  // 7. Update CommandEncoder barrier/op-count state for subsequent eager ops
  //    or chained PrecompiledGraph segments in the same encoder/CB.
  const int64_t next_ops =
      static_cast<int64_t>(ce.buffer_ops_) + static_cast<int64_t>(ops_.size());
  ce.buffer_ops_ = static_cast<int>(std::min<int64_t>(
      next_ops, static_cast<int64_t>(std::numeric_limits<int>::max())));

  ce.prev_inputs_.clear();
  ce.prev_outputs_.clear();
  ce.next_inputs_.clear();
  ce.next_outputs_.clear();
  for (const auto* b : in_bufs) {
    if (b != nullptr) {
      ce.prev_inputs_.insert(
          static_cast<MTL::Resource*>(const_cast<MTL::Buffer*>(b)));
    }
  }
  for (size_t j = 0; j < outputs.size(); ++j) {
    if (output_specs_[j].kind == OutputKind::Allocated &&
        out_bufs[j] != nullptr) {
      ce.prev_outputs_.insert(
          static_cast<MTL::Resource*>(const_cast<MTL::Buffer*>(out_bufs[j])));
    }
  }
  if (arena_buf_ != nullptr) {
    ce.prev_outputs_.insert(
        static_cast<MTL::Resource*>(const_cast<MTL::Buffer*>(arena_buf_)));
  }
  ce.needs_barrier_ = true;

  // 8. Retain plan (arena, constants, pipelines), inputs, and ALL Allocated
  //    output buffers until this command buffer finishes on GPU.
  ce.get_command_buffer()->addCompletedHandler(
      [plan = shared_from_this(),
       in_keep = std::move(in_keep),
       out_keep = std::move(out_keep)](MTL::CommandBuffer*) {});
}

std::shared_ptr<PrecompiledGraph::Impl> precompile_graph_metal(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& sample_inputs,
    Stream s,
    PrecompiledGraphOptions opts) {
  // 1. Evaluate sample inputs so all shapes, strides, and backing buffers
  // exist.
  std::vector<array> evaled_samples = sample_inputs;
  if (!evaled_samples.empty()) {
    eval(evaled_samples);
    for (auto& a : evaled_samples) {
      a.wait();
    }
  }

  // 2. Construct unique probe inputs with use_count >= 2 so none are donatable.
  auto plan = std::make_shared<CompiledPlan>(s, opts.reuse_outputs);
  plan->input_specs_.resize(evaled_samples.size());

  std::vector<array> probe_inputs;
  probe_inputs.reserve(evaled_samples.size());
  for (size_t i = 0; i < evaled_samples.size(); ++i) {
    probe_inputs.push_back(
        make_probe_input(evaled_samples[i], plan->input_specs_[i]));
  }
  // Extra copy guarantees probe_inputs[i].array_desc_.use_count() >= 2 and
  // data.use_count() >= 2 throughout tracing and capture (is_donatable ==
  // false).
  std::vector<array> probe_keepalive = probe_inputs;

  // 3. Trace the graph on target GPU stream s.
  std::vector<array> trace_outputs;
  {
    StreamContext sc(s);
    if (opts.allow_fusion) {
      // Wrap in a capturing (non-addressable) lambda so compile() attaches a
      // cleanup deleter and never leaks entries into the global CompileCache.
      auto compiled_fun = mlx::core::compile(
          [&fun](const std::vector<array>& xs) { return fun(xs); },
          /*shapeless=*/false);
      trace_outputs = compiled_fun(probe_inputs);
    } else {
      trace_outputs = fun(probe_inputs);
    }
  }

  // 4. Synchronize target stream so CommandEncoder starts completely spotless.
  synchronize(s);
  auto& ce = metal::get_command_encoder(s);

  detail::GraphRecorder recorder;
  std::vector<array> capture_keepalive;
  capture_keepalive.reserve(probe_inputs.size() + trace_outputs.size() + 64);
  for (const auto& p : probe_keepalive) {
    capture_keepalive.push_back(p);
  }
  for (const auto& o : trace_outputs) {
    capture_keepalive.push_back(o);
  }

  // RAII guard ensures recorder is detached and stream flushed even on
  // exception.
  struct RecorderGuard {
    CommandEncoder& ce;
    Stream s;
    bool active{true};
    ~RecorderGuard() {
      if (active) {
        ce.set_recorder(nullptr);
        ce.set_suppress_auto_commit(false);
        try {
          gpu::finalize(s);
          synchronize(s);
        } catch (...) {
        }
      }
    }
  } guard{ce, s, true};

  ce.set_suppress_auto_commit(true);
  ce.set_recorder(&recorder);

  mlx::core::detail::eval_for_capture(
      trace_outputs, s, capture_keepalive, [&recorder]() {
        recorder.on_primitive_begin();
      });

  ce.set_recorder(nullptr);
  ce.set_suppress_auto_commit(false);
  guard.active = false;

  gpu::finalize(s);
  synchronize(s);

  if (recorder.has_error()) {
    throw std::invalid_argument(recorder.error_message());
  }

  auto& rec_ops = recorder.ops();

  // 5. Assign barrier epochs and gather per-buffer access statistics.
  struct BufferStats {
    bool seen{false};
    bool first_was_read{false};
    bool ever_read{false};
    bool ever_written{false};
    uint32_t first_epoch{std::numeric_limits<uint32_t>::max()};
    uint32_t last_epoch{0};
    size_t length{0};
    size_t required_bytes{0};
    size_t max_bound_offset{0};
  };
  std::unordered_map<const void*, BufferStats> buf_stats;

  uint32_t cur_epoch = 0;
  for (size_t k = 0; k < rec_ops.size(); ++k) {
    auto& op = rec_ops[k];
    if (op.barrier_before) {
      ++cur_epoch;
    }
    op.epoch = cur_epoch;

    // Aggregate per-buffer reads & writes within this single dispatch first.
    std::unordered_map<const void*, std::pair<bool, bool>> op_access;
    for (const auto& arg : op.buffers) {
      if (arg.buffer == nullptr) {
        continue;
      }
      auto& rw = op_access[arg.buffer];
      rw.first |= arg.is_read;
      rw.second |= arg.is_write;
      if (arg.offset > 0) {
        auto& st = buf_stats[arg.buffer];
        st.max_bound_offset =
            std::max(st.max_bound_offset, static_cast<size_t>(arg.offset));
      }
    }
    for (const void* ptr : op.extra_writes) {
      if (ptr != nullptr) {
        op_access[ptr].second = true;
      }
    }
    for (const auto& [ptr, rw] : op_access) {
      auto& st = buf_stats[ptr];
      if (!st.seen) {
        st.seen = true;
        st.first_was_read = rw.first;
        st.first_epoch = op.epoch;
        st.length = static_cast<const MTL::Buffer*>(ptr)->length();
      }
      st.ever_read |= rw.first;
      st.ever_written |= rw.second;
      st.last_epoch = std::max(st.last_epoch, op.epoch);
    }
  }

  // Populate logical byte spans from GraphRecorder (avoids MetalAllocator
  // cache / wide_reserve over-allocation inflation).
  const auto& spans = recorder.buffer_spans();
  for (auto& [ptr, st] : buf_stats) {
    if (auto sit = spans.find(ptr); sit != spans.end()) {
      st.required_bytes = sit->second.requires_full_buf
          ? st.length
          : sit->second.required_bytes;
    } else {
      st.required_bytes = st.length;
    }
    st.required_bytes =
        std::min(std::max(st.required_bytes, st.max_bound_offset), st.length);
  }

  // Fold every trace_output's logical byte span into buf_stats before
  // determining primary output backing_bytes.
  for (const auto& out : trace_outputs) {
    const void* ptr = out.buffer().ptr();
    if (ptr == nullptr) {
      continue;
    }
    auto st_it = buf_stats.find(ptr);
    if (st_it == buf_stats.end()) {
      continue;
    }
    auto& st = st_it->second;
    bool neg_stride = false;
    for (auto stride_v : out.strides()) {
      if (stride_v < 0) {
        neg_stride = true;
        break;
      }
    }
    if (neg_stride) {
      st.required_bytes = st.length;
    } else {
      size_t elem_count =
          std::max<size_t>(out.data_size(), out.size() > 0 ? 1 : 0);
      size_t end_out = static_cast<size_t>(std::max<int64_t>(0, out.offset())) +
          elem_count * out.itemsize();
      st.required_bytes =
          std::max(st.required_bytes, std::min(end_out, st.length));
    }
    st.required_bytes =
        std::min(std::max(st.required_bytes, st.max_bound_offset), st.length);
  }

  // 6. Map external inputs and verify immutability.
  std::unordered_map<const void*, uint32_t> input_buf_to_idx;
  input_buf_to_idx.reserve(probe_inputs.size());
  for (size_t i = 0; i < probe_inputs.size(); ++i) {
    const void* ptr = probe_inputs[i].buffer().ptr();
    if (ptr != nullptr) {
      input_buf_to_idx.emplace(ptr, static_cast<uint32_t>(i));
      if (auto it = buf_stats.find(ptr);
          it != buf_stats.end() && it->second.ever_written) {
        throw std::invalid_argument(
            "[precompile_graph] External input " + std::to_string(i) +
            " is written by a GPU kernel; external inputs must be immutable.");
      }
    }
  }

  // Helper to deduplicate retained constant buffers.
  std::unordered_map<const void*, uint32_t> const_buf_to_idx;
  auto get_or_add_constant =
      [&](const void* ptr,
          const std::shared_ptr<array::Data>& data) -> uint32_t {
    if (auto it = const_buf_to_idx.find(ptr); it != const_buf_to_idx.end()) {
      return it->second;
    }
    uint32_t idx = static_cast<uint32_t>(plan->constants_.size());
    plan->constants_.push_back(data);
    plan->const_bufs_.push_back(static_cast<const MTL::Buffer*>(ptr));
    const_buf_to_idx.emplace(ptr, idx);
    return idx;
  };

  // 7. Classify external outputs (Empty, PassthroughInput, Constant,
  // AliasOutput, Allocated).
  std::unordered_map<const void*, uint32_t> output_buf_to_primary_idx;
  plan->output_specs_.resize(trace_outputs.size());
  plan->out_pool_.resize(trace_outputs.size());
  for (size_t j = 0; j < trace_outputs.size(); ++j) {
    const array& out = trace_outputs[j];
    auto& ospec = plan->output_specs_[j];
    ospec.shape = out.shape();
    ospec.dtype = out.dtype();
    ospec.strides = out.strides();
    ospec.flags = out.flags();
    ospec.data_size = out.data_size();
    ospec.offset = out.offset();

    const void* ptr = out.buffer().ptr();
    if (ptr == nullptr) {
      ospec.kind = CompiledPlan::OutputKind::Empty;
      continue;
    }

    if (auto in_it = input_buf_to_idx.find(ptr);
        in_it != input_buf_to_idx.end()) {
      ospec.kind = CompiledPlan::OutputKind::PassthroughInput;
      ospec.source_index = in_it->second;
      ospec.rel_offset = out.offset() - probe_inputs[in_it->second].offset();
      continue;
    }

    auto st_it = buf_stats.find(ptr);
    if (st_it == buf_stats.end() || !st_it->second.ever_written) {
      ospec.kind = CompiledPlan::OutputKind::Constant;
      ospec.source_index = get_or_add_constant(ptr, out.data_shared_ptr());
      ospec.rel_offset = out.offset();
      continue;
    }

    if (st_it->second.first_was_read) {
      throw std::invalid_argument(
          "[precompile_graph] Output " + std::to_string(j) +
          " buffer is read before its first GPU write; capture rejected.");
    }

    if (auto prev_it = output_buf_to_primary_idx.find(ptr);
        prev_it != output_buf_to_primary_idx.end()) {
      uint32_t primary = prev_it->second;
      ospec.kind = CompiledPlan::OutputKind::AliasOutput;
      ospec.source_index = primary;
      ospec.rel_offset = out.offset() - trace_outputs[primary].offset();
    } else {
      ospec.kind = CompiledPlan::OutputKind::Allocated;
      ospec.backing_bytes = st_it->second.required_bytes;
      ospec.min_rel_offset = 0;
      output_buf_to_primary_idx.emplace(ptr, static_cast<uint32_t>(j));
    }
  }

  // 8. Classify remaining non-IO buffers into Constant vs Scratch.
  struct ScratchInfo {
    const void* ptr;
    uint32_t first_epoch;
    uint32_t last_epoch;
    size_t raw_bytes;
    size_t aligned_bytes;
    size_t arena_offset{0};
  };
  std::vector<ScratchInfo> scratch_list;

  const auto& retained = recorder.retained_data();
  for (const auto& [ptr, st] : buf_stats) {
    if (input_buf_to_idx.count(ptr) || output_buf_to_primary_idx.count(ptr)) {
      continue;
    }
    if (!st.ever_written) {
      auto rit = retained.find(ptr);
      if (rit == retained.end() || !rit->second) {
        throw std::invalid_argument(
            "[precompile_graph] Constant buffer missing retained backing data.");
      }
      get_or_add_constant(ptr, rit->second);
    } else if (!st.first_was_read) {
      size_t aligned =
          align_up(std::max<size_t>(st.required_bytes, 1), kArenaAlign);
      scratch_list.push_back(
          ScratchInfo{
              ptr,
              st.first_epoch,
              st.last_epoch,
              st.required_bytes,
              aligned,
              0});
    } else {
      throw std::invalid_argument(
          "[precompile_graph] Non-IO buffer is read before its first GPU write "
          "and later mutated; capture rejected.");
    }
  }

  // 9. Barrier-Epoch Liveness Arena Coloring (first-fit interval coloring).
  // Two scratch buffers may share arena bytes ONLY when strictly separated by
  // >= 1 MTL::BarrierScopeBuffers (last_epoch[A] < first_epoch[B]).
  std::sort(
      scratch_list.begin(),
      scratch_list.end(),
      [](const ScratchInfo& a, const ScratchInfo& b) {
        if (a.first_epoch != b.first_epoch) {
          return a.first_epoch < b.first_epoch;
        }
        if (a.last_epoch != b.last_epoch) {
          return a.last_epoch < b.last_epoch;
        }
        if (a.aligned_bytes != b.aligned_bytes) {
          return a.aligned_bytes > b.aligned_bytes;
        }
        return a.ptr < b.ptr;
      });

  struct PlacedInterval {
    size_t start;
    size_t end;
    uint32_t last_epoch;
  };
  std::vector<PlacedInterval> placed;
  placed.reserve(scratch_list.size());
  std::vector<std::pair<size_t, size_t>> conflicts;
  size_t total_arena_bytes = 0;

  for (auto& sc : scratch_list) {
    conflicts.clear();
    for (const auto& p : placed) {
      // Because scratch_list is sorted by first_epoch, p.first_epoch <=
      // sc.first_epoch. Intervals conflict iff p.last_epoch >= sc.first_epoch.
      if (p.last_epoch >= sc.first_epoch) {
        conflicts.emplace_back(p.start, p.end);
      }
    }
    std::sort(conflicts.begin(), conflicts.end());

    size_t candidate = 0;
    for (const auto& [c_start, c_end] : conflicts) {
      if (candidate + sc.aligned_bytes <= c_start) {
        break;
      }
      if (c_end > candidate) {
        candidate = c_end;
      }
    }
    sc.arena_offset = candidate;
    placed.push_back(
        PlacedInterval{candidate, candidate + sc.aligned_bytes, sc.last_epoch});
    total_arena_bytes =
        std::max(total_arena_bytes, candidate + sc.aligned_bytes);
  }

  std::unordered_map<const void*, const ScratchInfo*> scratch_map;
  scratch_map.reserve(scratch_list.size());
  for (const auto& sc : scratch_list) {
    scratch_map.emplace(sc.ptr, &sc);
  }

  if (total_arena_bytes > 0) {
    plan->arena_ =
        std::make_shared<allocator::Data>(allocator::malloc(total_arena_bytes));
    plan->arena_buf_ =
        static_cast<const MTL::Buffer*>(plan->arena_->buffer().ptr());
    plan->arena_bytes_ = total_arena_bytes;
  }

  // 10. Lower recorded ops into flat cache-friendly CompiledPlan tables.
  std::unordered_set<MTL::ComputePipelineState*> retained_psos;
  plan->ops_.reserve(rec_ops.size());

  for (const auto& rop : rec_ops) {
    if (retained_psos.insert(rop.pipeline).second) {
      plan->pipelines_.push_back(NS::RetainPtr(rop.pipeline));
    }

    CompiledPlan::CompiledOp cop;
    cop.pipeline = rop.pipeline;
    cop.grid_dims = rop.grid_dims;
    cop.group_dims = rop.group_dims;
    cop.use_threadgroups = rop.use_threadgroups;
    cop.barrier_before = rop.barrier_before;
    if (cop.barrier_before) {
      ++plan->num_barriers_;
    }

    cop.buf_begin = static_cast<uint32_t>(plan->buf_bindings_.size());
    for (const auto& arg : rop.buffers) {
      if (arg.buffer == nullptr) {
        plan->buf_bindings_.push_back(
            CompiledPlan::BufferBinding{
                arg.slot, CompiledPlan::BufferSource::Null, 0, 0});
      } else if (auto it = input_buf_to_idx.find(arg.buffer);
                 it != input_buf_to_idx.end()) {
        uint32_t in_idx = it->second;
        int64_t rel = arg.offset - probe_inputs[in_idx].offset();
        plan->input_specs_[in_idx].min_rel_offset =
            std::min(plan->input_specs_[in_idx].min_rel_offset, rel);
        plan->input_specs_[in_idx].max_rel_offset =
            std::max(plan->input_specs_[in_idx].max_rel_offset, rel);
        plan->buf_bindings_.push_back(
            CompiledPlan::BufferBinding{
                arg.slot, CompiledPlan::BufferSource::Input, in_idx, rel});
      } else if (auto it = output_buf_to_primary_idx.find(arg.buffer);
                 it != output_buf_to_primary_idx.end()) {
        uint32_t out_idx = it->second;
        int64_t rel = arg.offset - trace_outputs[out_idx].offset();
        plan->output_specs_[out_idx].min_rel_offset =
            std::min(plan->output_specs_[out_idx].min_rel_offset, rel);
        plan->buf_bindings_.push_back(
            CompiledPlan::BufferBinding{
                arg.slot, CompiledPlan::BufferSource::Output, out_idx, rel});
      } else if (auto it = scratch_map.find(arg.buffer);
                 it != scratch_map.end()) {
        if (arg.offset < 0 ||
            static_cast<size_t>(arg.offset) > it->second->raw_bytes) {
          throw std::invalid_argument(
              "[precompile_graph] Scratch buffer binding offset out of bounds.");
        }
        int64_t abs_off =
            static_cast<int64_t>(it->second->arena_offset) + arg.offset;
        plan->buf_bindings_.push_back(
            CompiledPlan::BufferBinding{
                arg.slot, CompiledPlan::BufferSource::Arena, 0, abs_off});
      } else if (auto it = const_buf_to_idx.find(arg.buffer);
                 it != const_buf_to_idx.end()) {
        if (arg.offset < 0) {
          throw std::invalid_argument(
              "[precompile_graph] Constant buffer binding offset is negative.");
        }
        plan->buf_bindings_.push_back(
            CompiledPlan::BufferBinding{
                arg.slot,
                CompiledPlan::BufferSource::Constant,
                it->second,
                arg.offset});
      } else {
        throw std::runtime_error(
            "[precompile_graph] Unclassified buffer encountered during "
            "lowering.");
      }
    }
    cop.buf_count =
        static_cast<uint16_t>(plan->buf_bindings_.size() - cop.buf_begin);

    cop.bytes_begin = static_cast<uint32_t>(plan->bytes_bindings_.size());
    for (const auto& by : rop.bytes) {
      if (by.data.empty()) {
        continue;
      }
      size_t aligned_off = align_up(plan->bytes_blob_.size(), 8);
      if (aligned_off > plan->bytes_blob_.size()) {
        plan->bytes_blob_.resize(aligned_off, 0);
      }
      uint32_t data_off = static_cast<uint32_t>(plan->bytes_blob_.size());
      plan->bytes_blob_.insert(
          plan->bytes_blob_.end(), by.data.begin(), by.data.end());
      plan->bytes_bindings_.push_back(
          CompiledPlan::BytesBinding{
              by.slot, data_off, static_cast<uint32_t>(by.data.size())});
    }
    cop.bytes_count =
        static_cast<uint16_t>(plan->bytes_bindings_.size() - cop.bytes_begin);

    cop.tgmem_begin = static_cast<uint32_t>(plan->tgmem_bindings_.size());
    for (const auto& tg : rop.tgmem) {
      plan->tgmem_bindings_.push_back(
          CompiledPlan::TgMemBinding{tg.slot, tg.length});
    }
    cop.tgmem_count =
        static_cast<uint16_t>(plan->tgmem_bindings_.size() - cop.tgmem_begin);

    plan->ops_.push_back(cop);
  }

  return plan;
}

} // namespace mlx::core::metal
