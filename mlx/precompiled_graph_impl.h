// Copyright © 2026 Apple Inc.

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "mlx/precompiled_graph.h"

namespace mlx::core {

struct PrecompiledGraph::Impl {
  virtual ~Impl() = default;

  virtual std::vector<array> run(const std::vector<array>& inputs, bool async)
      const = 0;

  virtual std::vector<array> run_lazy(
      const std::vector<array>& inputs) const = 0;

  virtual size_t num_ops() const = 0;
  virtual size_t num_barriers() const = 0;
  virtual size_t arena_bytes() const = 0;
  virtual size_t num_inputs() const = 0;
  virtual size_t num_outputs() const = 0;
};

namespace metal {

std::shared_ptr<PrecompiledGraph::Impl> precompile_graph_metal(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& sample_inputs,
    Stream s,
    PrecompiledGraphOptions opts);

} // namespace metal

} // namespace mlx::core
