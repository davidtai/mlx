// Copyright © 2025 Apple Inc.

#include <stdexcept>

#include "mlx/backend/metal/metal.h"
#include "mlx/precompiled_graph_impl.h"

namespace mlx::core {

namespace metal {

// Stub for non-Metal builds (e.g. CPU / future CUDA Graph backend).
std::shared_ptr<PrecompiledGraph::Impl> precompile_graph_metal(
    const std::function<std::vector<array>(const std::vector<array>&)>&,
    const std::vector<array>&,
    Stream,
    PrecompiledGraphOptions) {
  throw std::runtime_error(
      "[precompile_graph] PrecompiledGraph requires the Metal backend.");
}

bool is_available() {
  return false;
}

bool is_nax_available() {
  return false;
}

void start_capture(std::string) {}
void stop_capture() {}

const std::unordered_map<std::string, std::variant<std::string, size_t>>&
device_info() {
  throw std::runtime_error(
      "[metal::device_info] Cannot get device info without metal backend");
};

void set_metallib_path(const std::string& path) {}

const std::string& get_metallib_path() {
  throw std::runtime_error(
      "[metal::get_metallib_path] Cannot get metallib path without metal backend");
}

} // namespace metal

} // namespace mlx::core
