#include "arena.hpp"
#include "tensor.hpp"
#include "ops.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string_view>
#include <vector>
#include <random>
#include <concepts>
#include <cstdio>


template <typename T>
void do_not_optimize(const T& x) {
  asm volatile("" : : "r,m"(x) : "memory");
}


template <std::floating_point T>
Tensor<T> random_tensor(Arena& arena, std::initializer_list<std::size_t> dims, std::mt19937& rng) {
  std::uniform_real_distribution<T> dist(-1.0, 1.0);
  Tensor<T> out = make_tensor<T>(arena, dims);
  for (std::size_t i = 0; i < out.numel(); ++i) {
    out.data_[i] = dist(rng);
  }
  return out;
}


template <typename Fn>
void bench(std::string_view name, Fn&& fn, std::size_t warmup, std::size_t iters, double flops = 0.0) {
  for (std::size_t i = 0; i < warmup; ++i) {
    fn();
  }
  std::vector<double> times(iters);
  for (std::size_t i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    times[i] = std::chrono::duration<double, std::nano>(t1 - t0).count();
  }
  std::sort(times.begin(), times.end());
  double min = times[0];
  double median = times[iters / 2];
  std::cout << "name: " << name << "\n";
  std::cout << "min: " << min << "\n";
  std::cout << "median: " << median << "\n";
  if (flops > 0) {
    std::cout << "GFLOPS: " << flops / median << "\n";
  }
}


void bench_matmul(std::size_t M, std::size_t K, std::size_t N, std::mt19937& rng) {
  Arena arena((M*K + K*N + M*N) * sizeof(float) + 256);
  Tensor<float> a = random_tensor<float>(arena, {M, K}, rng);
  Tensor<float> b = random_tensor<float>(arena, {K, N}, rng);
  Tensor<float> out = make_tensor<float>(arena, {M, N});
  double flops = 2.0 * M * K * N;
  char buffer[100];
  snprintf(buffer, sizeof(buffer), "matmul (%zu,%zu) x (%zu,%zu)", M, K, K, N);
  bench(buffer, [&a, &b, &out] { matmul(a, b, out); do_not_optimize(out); }, 10, 100, flops);
}


int main() {
  std::mt19937 rng(42);
  bench_matmul(1, 64, 64, rng);
  bench_matmul(64, 64, 64, rng);
  bench_matmul(32, 32, 32, rng);
  bench_matmul(256, 256, 256, rng);
  return 0;
}
