#include "matrix.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string_view>
#include <vector>
#include <random>


template <typename T>
void do_not_optimize(const T& x) {
  asm volatile("" : : "r,m"(x) : "memory");
}


Matrix<float> random_matrix(std::size_t rows, std::size_t cols, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Matrix<float> m(rows, cols);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      m(r, c) = dist(rng);
    }
  }
  return m;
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


int main() {
  std::mt19937 rng(42);
  {
    Matrix<float> A = random_matrix(1, 64, rng);
    Matrix<float> B = random_matrix(64, 64, rng);
    double flops = 2 * 1.0 * 64.0 * 64.0;
    bench("matmul (1,64) x (64,64)", [&A, &B] { auto C = A * B; do_not_optimize(C); }, 10, 100, flops);
  }
  {
    Matrix<float> A = random_matrix(64, 64, rng);
    Matrix<float> B = random_matrix(64, 64, rng);
    double flops = 2.0 * 64.0 * 64.0 * 64.0;
    bench("matmul (64,64) x (64,64)", [&A, &B] { auto C = A * B; do_not_optimize(C); }, 10, 100, flops);
  }
  {
    Matrix<float> A = random_matrix(32, 32, rng);
    Matrix<float> B = random_matrix(32, 32, rng);
    double flops = 2.0 * 32.0 * 32.0 * 32.0;
    bench("matmul (32,32) x (32,32)", [&A, &B] { auto C = A * B; do_not_optimize(C); }, 10, 100, flops);
  }
  {
    Matrix<float> A = random_matrix(256, 256, rng);
    Matrix<float> B = random_matrix(256, 256, rng);
    double flops = 2.0 * 256.0 * 256.0 * 256.0;
    bench("matmul (256,256) x (256,256)", [&A, &B] { auto C = A * B; do_not_optimize(C); }, 10, 100, flops);
  }

  return 0;
}
