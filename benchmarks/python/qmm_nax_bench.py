# Copyright © 2026 Apple Inc.

import argparse
import resource

import mlx.core as mx
from time_utils import measure_runtime

# (K, N) of a transposed quantized matmul: an up and a down projection.
SHAPES = [(4096, 12288), (12288, 4096)]
TOKENS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
GB = 1 << 30


def benchmark(M, K, N, dtype, group_size, bits):
    mx.random.seed(0)
    x = mx.random.normal((M, K), dtype=dtype)
    w = mx.random.normal((N, K), scale=K**-0.5, dtype=dtype)
    w_q, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    del w
    mx.eval(x, w_q, scales, biases)

    def qmm():
        mx.eval(mx.quantized_matmul(x, w_q, scales, biases, True, group_size, bits))

    return measure_runtime(qmm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args()
    dtype = getattr(mx, args.dtype)
    mx.set_cache_limit(1 * GB)

    print("M,K,N,msec,TFLOPS,peak_gb,maxrss_gb")
    for K, N in SHAPES:
        for M in TOKENS:
            mx.reset_peak_memory()
            msec = benchmark(M, K, N, dtype, args.group_size, args.bits)
            mx.clear_cache()
            tflops = 2 * M * K * N / (msec * 1e-3) / 1e12
            peak = mx.get_peak_memory() / GB
            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB
            print(f"{M},{K},{N},{msec:.4f},{tflops:.2f},{peak:.3f},{maxrss:.3f}")
