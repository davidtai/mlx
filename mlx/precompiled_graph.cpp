// Copyright © 2026 Apple Inc.

#include "mlx/precompiled_graph.h"
#include "mlx/precompiled_graph_impl.h"

#include <stdexcept>
#include <utility>

namespace mlx::core {

PrecompiledGraph::PrecompiledGraph(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {
  if (!impl_) {
    throw std::invalid_argument(
        "[PrecompiledGraph] Implementation cannot be null.");
  }
}

PrecompiledGraph::~PrecompiledGraph() = default;

std::vector<array> PrecompiledGraph::run(
    const std::vector<array>& inputs,
    bool async) const {
  return impl_->run(inputs, async);
}

std::vector<array> PrecompiledGraph::run_lazy(
    const std::vector<array>& inputs) const {
  return impl_->run_lazy(inputs);
}

size_t PrecompiledGraph::num_ops() const {
  return impl_->num_ops();
}

size_t PrecompiledGraph::num_barriers() const {
  return impl_->num_barriers();
}

size_t PrecompiledGraph::arena_bytes() const {
  return impl_->arena_bytes();
}

size_t PrecompiledGraph::num_inputs() const {
  return impl_->num_inputs();
}

size_t PrecompiledGraph::num_outputs() const {
  return impl_->num_outputs();
}

std::shared_ptr<PrecompiledGraph> precompile_graph(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& sample_inputs,
    StreamOrDevice s_or_d,
    PrecompiledGraphOptions opts) {
  if (!fun) {
    throw std::invalid_argument("[precompile_graph] Function cannot be null.");
  }
  Stream s = to_stream(s_or_d, Device::gpu);
  if (s.device != Device::gpu) {
    throw std::invalid_argument(
        "[precompile_graph] PrecompiledGraph requires a GPU stream.");
  }
  auto impl = metal::precompile_graph_metal(fun, sample_inputs, s, opts);
  return std::make_shared<PrecompiledGraph>(std::move(impl));
}

} // namespace mlx::core
