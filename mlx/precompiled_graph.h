// Copyright © 2026 Apple Inc.

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "mlx/api.h"
#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mlx::core {

struct MLX_API PrecompiledGraphOptions {
  bool allow_fusion =
      false; // default false -> 100% 0-ULP bit-identical to eager
  bool reuse_outputs =
      true; // reuse Allocated output buffers when use_count() == 1
};

class MLX_API PrecompiledGraph {
 public:
  struct Impl;
  explicit PrecompiledGraph(std::shared_ptr<Impl> impl);
  ~PrecompiledGraph();

  std::vector<array> run(const std::vector<array>& inputs, bool async = true)
      const;

  std::vector<array> run_lazy(const std::vector<array>& inputs) const;

  size_t num_ops() const;
  size_t num_barriers() const;
  size_t arena_bytes() const;
  size_t num_inputs() const;
  size_t num_outputs() const;

 private:
  std::shared_ptr<Impl> impl_;
};

MLX_API std::shared_ptr<PrecompiledGraph> precompile_graph(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& sample_inputs,
    StreamOrDevice s = {},
    PrecompiledGraphOptions opts = {});

} // namespace mlx::core
