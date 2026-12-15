// Copyright © 2026 Apple Inc.

#include "doctest/doctest.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "mlx/mlx.h"

using namespace mlx::core;

namespace {

bool bitwise_equal(array a, array b) {
  eval(a, b);
  a.wait();
  b.wait();
  if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
    return false;
  }
  if (!a.flags().row_contiguous) {
    a = contiguous(a);
    eval(a);
    a.wait();
  }
  if (!b.flags().row_contiguous) {
    b = contiguous(b);
    eval(b);
    b.wait();
  }
  if (a.nbytes() == 0) {
    return true;
  }
  return std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
}

} // namespace

TEST_CASE("test precompiled graph basic multi-op 0-ULP parity") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto w1 = random::normal({64, 128}, float32, 0.0f, 0.25f, random::key(11));
  auto w2 = random::normal({128, 64}, float32, 0.0f, 0.25f, random::key(12));
  auto b1 = random::normal({128}, float32, 0.0f, 0.1f, random::key(13));
  auto norm_w = ones({64}, float32);
  eval(w1, w2, b1, norm_w);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto x = ins[0];
    auto scale = ins[1];
    auto h = add(matmul(x, w1, s), b1, s);
    auto act = multiply(h, sigmoid(h, s), s);
    auto y = add(matmul(act, w2, s), x, s);
    auto normed = fast::rms_norm(y, norm_w, 1e-5f, s);
    auto out = multiply(normed, scale, s);
    return {out};
  };

  auto x0 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(21));
  auto sc0 = random::uniform(0.5f, 1.5f, {4, 1}, float32, random::key(22));
  eval(x0, sc0);

  auto graph = precompile_graph(fn, {x0, sc0}, s);
  CHECK_GT(graph->num_ops(), 0);
  CHECK_GT(graph->arena_bytes(), 0);
  CHECK_EQ(graph->num_inputs(), 2);
  CHECK_EQ(graph->num_outputs(), 1);

  // Verify exact 0-ULP bit-for-bit equality across multiple fresh input sets.
  for (int trial = 0; trial < 4; ++trial) {
    auto xt = random::normal(
        {4, 64}, float32, 0.0f, 1.0f, random::key(100 + trial * 2));
    auto sct = random::uniform(
        0.5f, 1.5f, {4, 1}, float32, random::key(101 + trial * 2));
    eval(xt, sct);

    auto expected = fn({xt, sct})[0];
    eval(expected);

    auto actual = graph->run({xt, sct}, /*async=*/false)[0];
    CHECK(bitwise_equal(actual, expected));
  }

  // Verify non-zero offset sliced view input also matches 0-ULP.
  auto big_x = random::normal({8, 64}, float32, 0.0f, 1.0f, random::key(201));
  auto big_sc = random::uniform(0.5f, 1.5f, {8, 1}, float32, random::key(202));
  eval(big_x, big_sc);
  auto x_slice = slice(big_x, {3, 0}, {7, 64}, s);
  auto sc_slice = slice(big_sc, {2, 0}, {6, 1}, s);
  eval(x_slice, sc_slice);
  CHECK_GT(x_slice.offset(), 0);
  CHECK_GT(sc_slice.offset(), 0);
  {
    auto expected = fn({x_slice, sc_slice})[0];
    eval(expected);
    auto actual = graph->run({x_slice, sc_slice}, /*async=*/false)[0];
    CHECK(bitwise_equal(actual, expected));
  }

  // Verify allow_fusion = true works cleanly.
  PrecompiledGraphOptions fused_opts;
  fused_opts.allow_fusion = true;
  auto fused_graph = precompile_graph(fn, {x0, sc0}, s, fused_opts);
  {
    auto expected = fn({xk, sck})[0];
    eval(expected);
    auto actual = fused_graph->run({xk, sck}, /*async=*/false)[0];
    CHECK(allclose(actual, expected, 1e-5, 1e-5).item<bool>());
  }
}

TEST_CASE("test precompiled graph custom metal_kernel and concatenate") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto custom_k = fast::metal_kernel(
      "pg_custom_affine_init",
      {"inp"},
      {"out"},
      R"(
        uint elem = thread_position_in_grid.x;
        uint n = inp_shape[0];
        if (elem < n) {
          out[elem] = out[elem] + inp[elem * inp_strides[0]] * 2.5f + float(inp_ndim);
        }
      )");

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto x = ins[0];
    auto y = ins[1];
    auto k_out = custom_k(
        {x},
        {x.shape()},
        {float32},
        {static_cast<int>(x.size()), 1, 1},
        {64, 1, 1},
        {},
        3.5f, // exercises fill_gpu + retained constant scalar buffer
        false,
        s)[0];
    // Exercise ConcurrentContext multi-dispatch concatenate as well.
    auto cat = concatenate({k_out, y}, 0, s);
    return {add(cat, array(1.0f, float32), s)};
  };

  auto x0 = random::normal({64}, float32, 0.0f, 1.0f, random::key(41));
  auto y0 = random::normal({64}, float32, 0.0f, 1.0f, random::key(42));
  eval(x0, y0);

  auto graph = precompile_graph(fn, {x0, y0}, s);
  CHECK_GE(graph->num_ops(), 4);

  for (int trial = 0; trial < 3; ++trial) {
    auto xt =
        random::normal({64}, float32, 0.0f, 1.0f, random::key(50 + trial));
    auto yt =
        random::normal({64}, float32, 0.0f, 1.0f, random::key(60 + trial));
    eval(xt, yt);

    auto expected = fn({xt, yt})[0];
    eval(expected);

    auto actual = graph->run({xt, yt}, /*async=*/false)[0];
    CHECK(bitwise_equal(actual, expected));
  }
}

TEST_CASE("test precompiled graph passthrough aliased and constant outputs") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto const_tensor = array({10.0f, 20.0f, 30.0f, 40.0f}, float32);
  eval(const_tensor);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto x = ins[0];
    auto y = add(multiply(x, array(3.0f, float32), s), array(1.0f, float32), s);
    auto y_lo = slice(y, {0}, {4}, s);
    auto y_hi = slice(y, {4}, {8}, s);
    auto x_slice = slice(x, {2}, {6}, s);
    return {x, x_slice, y_lo, y_hi, const_tensor};
  };

  auto x0 = array({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, float32);
  eval(x0);

  auto graph = precompile_graph(fn, {x0}, s);
  CHECK_EQ(graph->num_inputs(), 1);
  CHECK_EQ(graph->num_outputs(), 5);

  auto x1 =
      array({-1.5f, 0.25f, 4.0f, 9.5f, -3.0f, 2.0f, 6.25f, 11.0f}, float32);
  eval(x1);

  auto expected = fn({x1});
  eval(expected);

  auto actual = graph->run({x1}, /*async=*/false);
  REQUIRE_EQ(actual.size(), 5);
  for (size_t i = 0; i < 5; ++i) {
    CHECK(bitwise_equal(actual[i], expected[i]));
  }
  // Passthrough outputs alias input buffer; aliased slices share one output
  // buffer.
  CHECK_EQ(actual[0].buffer().ptr(), x1.buffer().ptr());
  CHECK_EQ(actual[1].buffer().ptr(), x1.buffer().ptr());
  CHECK_EQ(actual[2].buffer().ptr(), actual[3].buffer().ptr());
  CHECK_NE(actual[2].offset(), actual[3].offset());
}

TEST_CASE("test precompiled graph back-to-back async replay without sync") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto w = random::normal({64, 64}, float32, 0.0f, 0.2f, random::key(71));
  eval(w);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto x = ins[0];
    auto h1 = matmul(x, w, s);
    auto h2 = add(multiply(h1, h1, s), x, s);
    auto h3 = matmul(h2, w, s);
    return {add(h3, h1, s)};
  };

  auto x0 = random::normal({8, 64}, float32, 0.0f, 1.0f, random::key(72));
  eval(x0);

  auto graph = precompile_graph(fn, {x0}, s);
  CHECK_GT(graph->arena_bytes(), 0);

  // Fire 16 back-to-back async replays without any intermediate synchronize().
  constexpr int kSteps = 16;
  std::vector<array> inputs_list;
  std::vector<array> async_outs;
  inputs_list.reserve(kSteps);
  async_outs.reserve(kSteps);
  for (int i = 0; i < kSteps; ++i) {
    auto xi =
        random::normal({8, 64}, float32, 0.0f, 1.0f, random::key(800 + i));
    eval(xi);
    inputs_list.push_back(xi);
  }

  for (int i = 0; i < kSteps; ++i) {
    async_outs.push_back(graph->run({inputs_list[i]}, /*async=*/true)[0]);
  }

  // Also test chained async decode-style execution (output[i] -> input[i+1]).
  array chained = inputs_list[0];
  for (int i = 0; i < 6; ++i) {
    chained = graph->run({chained}, /*async=*/true)[0];
  }

  // Now verify every single async result is 0-ULP identical to eager.
  for (int i = 0; i < kSteps; ++i) {
    auto expected = fn({inputs_list[i]})[0];
    eval(expected);
    CHECK(bitwise_equal(async_outs[i], expected));
  }

  array expected_chained = inputs_list[0];
  for (int i = 0; i < 6; ++i) {
    expected_chained = fn({expected_chained})[0];
    eval(expected_chained);
  }
  CHECK(bitwise_equal(chained, expected_chained));

  // Verify destroying PrecompiledGraph while async replay is in flight is safe.
  auto ephemeral = precompile_graph(fn, {x0}, s);
  auto in_flight = ephemeral->run({inputs_list[0]}, /*async=*/true)[0];
  ephemeral.reset();
  auto expected0 = fn({inputs_list[0]})[0];
  eval(expected0);
  CHECK(bitwise_equal(in_flight, expected0));
}

TEST_CASE(
    "test precompiled graph fail-closed validation and cpu op rejection") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    return {add(ins[0], array(1.0f, float32), s)};
  };

  auto x0 = zeros({4, 8}, float32, s);
  eval(x0);
  auto graph = precompile_graph(fn, {x0}, s);

  // Shape mismatch throws.
  auto bad_shape = zeros({4, 9}, float32, s);
  eval(bad_shape);
  CHECK_THROWS_AS(graph->run({bad_shape}, false), std::invalid_argument);

  // Dtype mismatch throws.
  auto bad_dtype = zeros({4, 8}, float16, s);
  eval(bad_dtype);
  CHECK_THROWS_AS(graph->run({bad_dtype}, false), std::invalid_argument);

  // Input count mismatch throws.
  CHECK_THROWS_AS(graph->run({x0, x0}, false), std::invalid_argument);

  // Strides mismatch (non-contiguous transpose with same shape) throws.
  auto sq0 = zeros({4, 4}, float32, s);
  eval(sq0);
  auto sq_graph = precompile_graph(fn, {sq0}, s);
  auto sq_t = transpose(zeros({4, 4}, float32, s), s);
  eval(sq_t);
  CHECK_THROWS_AS(sq_graph->run({sq_t}, false), std::invalid_argument);

  // CPU op inside captured graph throws during capture.
  auto cpu_fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto g = add(ins[0], array(1.0f, float32), s);
    auto c = add(g, array(2.0f, float32), Device::cpu);
    return {add(c, array(3.0f, float32), s)};
  };
  CHECK_THROWS_AS(precompile_graph(cpu_fn, {x0}, s), std::invalid_argument);

  // GPU stream remains completely healthy after a rejected capture.
  auto health = add(x0, array(7.0f, float32), s);
  eval(health);
  CHECK_EQ(health.data<float>()[0], 7.0f);

  // Precompiling on a CPU stream throws.
  CHECK_THROWS_AS(
      precompile_graph(fn, {x0}, default_stream(Device::cpu)),
      std::invalid_argument);
}

TEST_CASE(
    "test precompiled graph quantize and dequantize on transposed input") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    // Non-contiguous transpose forces copy_gpu inside quantize_impl before
    // binding quantize arguments and setting the quantize PSO (P0-1
    // regression).
    auto xt = transpose(ins[0], s);
    auto q =
        quantize(xt, /*group_size=*/64, /*bits=*/4, "affine", std::nullopt, s);
    auto dq = dequantize(
        q[0],
        q[1],
        q[2],
        /*group_size=*/64,
        /*bits=*/4,
        "affine",
        std::nullopt,
        float32,
        s);
    return {q[0], q[1], q[2], dq};
  };

  auto x0 = random::normal({64, 64}, float32, 0.0f, 1.0f, random::key(1101));
  eval(x0);

  auto graph = precompile_graph(fn, {x0}, s);
  CHECK_GE(graph->num_ops(), 3);

  for (int trial = 0; trial < 3; ++trial) {
    auto xt = random::normal(
        {64, 64}, float32, 0.0f, 1.0f, random::key(1110 + trial));
    eval(xt);

    auto expected = fn({xt});
    eval(expected);

    auto actual = graph->run({xt}, /*async=*/false);
    REQUIRE_EQ(actual.size(), 4);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(bitwise_equal(actual[i], expected[i]));
    }
  }
}

TEST_CASE("test precompiled graph sliced size-1 dim stride compatibility") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto w = random::normal({16, 16}, float32, 0.0f, 1.0f, random::key(1201));
  eval(w);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    // Concatenate along dim=1 like rolling conv state [1, 3, 16] + [1, 4, 16]
    // then matmul and slice out next state [1, 3, 16].
    auto cat = concatenate({ins[0], ins[1]}, /*axis=*/1, s);
    auto y = matmul(cat, w, s);
    auto next_state = slice(cat, {0, 4, 0}, {1, 7, 16}, s);
    return {y, next_state};
  };

  auto state0 =
      random::normal({1, 3, 16}, float32, 0.0f, 1.0f, random::key(1202));
  auto step0 =
      random::normal({1, 4, 16}, float32, 0.0f, 1.0f, random::key(1203));
  eval({state0, step0});

  auto graph = precompile_graph(fn, {state0, step0}, s);

  // Round 1: feed freshly allocated state0; produces sliced next_state whose
  // dim-0 stride is 7*16 (112) instead of 3*16 (48), even though shape[0] == 1.
  auto cur_state = state0;
  for (int r = 0; r < 4; ++r) {
    auto step =
        random::normal({1, 4, 16}, float32, 0.0f, 1.0f, random::key(1210 + r));
    eval(step);

    auto expected = fn({cur_state, step});
    eval(expected);

    auto actual = graph->run({cur_state, step}, /*async=*/false);
    REQUIRE_EQ(actual.size(), 2);
    CHECK(bitwise_equal(actual[0], expected[0]));
    CHECK(bitwise_equal(actual[1], expected[1]));

    // Verify next_state really has a different dim-0 stride (112 vs 48) on r>=0
    CHECK_EQ(actual[1].shape(), Shape{1, 3, 16});
    CHECK_NE(actual[1].strides()[0], state0.strides()[0]);
    cur_state = actual[1];
  }
}

TEST_CASE("test precompiled graph run_lazy chained with eager ops") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto w1 = random::normal({64, 96}, float32, 0.0f, 0.25f, random::key(1301));
  auto b1 = random::normal({96}, float32, 0.0f, 0.1f, random::key(1302));
  auto w_mid =
      random::normal({96, 64}, float32, 0.0f, 0.25f, random::key(1303));
  auto w2 = random::normal({64, 64}, float32, 0.0f, 0.25f, random::key(1304));
  auto norm_w = ones({64}, float32);
  eval(w1, b1, w_mid, w2, norm_w);

  auto fn1 = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto h = add(matmul(ins[0], w1, s), b1, s);
    auto act = multiply(h, sigmoid(h, s), s);
    return {act};
  };

  auto fn2 = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto h = matmul(ins[0], w2, s);
    auto y = add(h, ins[1], s);
    return {fast::rms_norm(y, norm_w, 1e-5f, s)};
  };

  auto x0 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1310));
  auto m0 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1311));
  eval(x0, m0);

  auto g1 = precompile_graph(fn1, {x0}, s);
  auto g2 = precompile_graph(fn2, {m0, x0}, s);
  CHECK_GT(g1->num_ops(), 0);
  CHECK_GT(g2->num_ops(), 0);

  for (int r = 0; r < 5; ++r) {
    auto xr =
        random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1320 + r * 2));
    auto bias =
        random::normal({4, 64}, float32, 0.0f, 0.2f, random::key(1321 + r * 2));
    eval(xr, bias);

    // Build full eager reference.
    auto ref_h1 = fn1({xr})[0];
    auto ref_mid = add(matmul(ref_h1, w_mid, s), bias, s);
    auto ref_out = fn2({ref_mid, xr})[0];
    eval(ref_out);

    // Chain g1 -> eager matmul/add -> g2 -> eager add in a single lazy eval().
    auto h1 = g1->run_lazy({xr})[0];
    CHECK_EQ(h1.status(), array::Status::unscheduled);
    auto mid = add(matmul(h1, w_mid, s), bias, s);
    auto out = g2->run_lazy({mid, xr})[0];
    CHECK_EQ(out.status(), array::Status::unscheduled);
    eval(out);

    CHECK(bitwise_equal(out, ref_out));
  }

  // Verify nested PrecompiledGraph capture fails cleanly and leaves stream
  // healthy.
  auto nested_fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    return g1->run_lazy(ins);
  };
  CHECK_THROWS_AS(precompile_graph(nested_fn, {x0}, s), std::runtime_error);
  auto post_health = add(x0, array(3.0f, float32), s);
  eval(post_health);
  CHECK_EQ(post_health.shape(), Shape{4, 64});
}

TEST_CASE(
    "test precompiled graph output buffer pool reuse and live-handle safety") {
  if (!metal::is_available()) {
    return;
  }
  auto s = default_stream(Device::gpu);

  auto w1 = random::normal({64, 64}, float32, 0.0f, 0.25f, random::key(1401));
  auto w2 = random::normal({64, 64}, float32, 0.0f, 0.25f, random::key(1402));
  eval(w1, w2);

  auto fn = [&](const std::vector<array>& ins) -> std::vector<array> {
    auto h = matmul(ins[0], w1, s);
    auto act = multiply(h, sigmoid(h, s), s);
    return {add(matmul(act, w2, s), ins[0], s)};
  };

  auto x0 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1410));
  auto x1 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1411));
  auto x2 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1412));
  auto x3 = random::normal({4, 64}, float32, 0.0f, 1.0f, random::key(1413));
  eval(x0, x1, x2, x3);

  auto g = precompile_graph(fn, {x0}, s);

  auto expected1 = fn({x1})[0];
  auto expected2 = fn({x2})[0];
  auto expected3 = fn({x3})[0];
  eval(expected1, expected2, expected3);

  // Round 1: produce out1, capture its MTL::Buffer*, then release out1 and
  // drain Metal's command buffer completion handler so pool slot
  // use_count()==1.
  const void* out1_buf_ptr = nullptr;
  {
    auto out1 = g->run_lazy({x1})[0];
    eval(out1);
    CHECK(bitwise_equal(out1, expected1));
    out1_buf_ptr = out1.buffer().ptr();
    REQUIRE_NE(out1_buf_ptr, nullptr);
  }
  synchronize(s);

  // Round 2: poll with bounded retries until Metal's completion handler
  // releases Round 1's keepalive (use_count() == 1) and the pool returns
  // the exact same MTL::Buffer*.
  array out_held = array(0.0f);
  bool reused = false;
  for (int attempt = 0; attempt < 40; ++attempt) {
    if (attempt > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto probe = g->run_lazy({x2})[0];
    eval(probe);
    if (probe.buffer().ptr() == out1_buf_ptr || attempt == 39) {
      out_held = std::move(probe);
      reused = (out_held.buffer().ptr() == out1_buf_ptr);
      break;
    }
  }
  CHECK(reused);
  CHECK(bitwise_equal(out_held, expected2));

  // Round 3: while out_held is STILL alive, out_pool_ slot use_count() >= 2,
  // so Round 3 must allocate a distinct buffer and never corrupt out_held.
  auto out3 = g->run_lazy({x3})[0];
  eval(out3);
  CHECK_NE(out3.buffer().ptr(), out_held.buffer().ptr());
  CHECK(bitwise_equal(out_held, expected2));
  CHECK(bitwise_equal(out3, expected3));
}
