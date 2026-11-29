#include "value.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <algorithm>
#include <random>
#include <concepts>
#include <stdexcept>
#include <vector>


std::mt19937& engine() {
  static std::mt19937 rng(42);
  return rng;
}


template <std::floating_point T>
T rand(T min, T max) {
  std::uniform_real_distribution<T> dist(min, max);
  return dist(engine());
}


template <std::integral T>
T rand(T min, T max) {
  std::uniform_int_distribution<T> dist(min, max);
  return dist(engine());
}


template <std::floating_point T>
T rand_nonzero(T min, T max, T tol = 0.1) {
  T result;
  bool zero;
  std::size_t iter = 0;
  do {
    ++iter;
    result = rand<T>(min, max);
    zero = std::abs(result) < tol;
  } while (iter < 10 && zero);
  if (zero) {
    throw std::runtime_error("Failed to produce nonzero random input");
  }
  return result;
}


template <typename F>
void check_grad(F f, std::vector<double> xs, double dx = 1e-6, double rel_tol = 1e-6, double abs_tol = 1e-8) {
  // Compute the gradients using backward
  std::vector<Value> nodes;
  nodes.reserve(xs.size());
  for (double x : xs) {
    nodes.emplace_back(x);
  }
  f(nodes).backward();

  // Check the gradients against a numerical approximation
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    double h = dx * std::max(1.0, std::abs(nodes[i].data()));
    auto hi = nodes;
    hi[i] = Value(nodes[i].data() + h);
    auto lo = nodes;
    lo[i] = Value(nodes[i].data() - h);
    double approximate_grad = (f(hi).data() - f(lo).data()) / (2 * h);
    double tol = std::max(abs_tol, rel_tol * std::max(std::abs(nodes[i].grad()), std::abs(approximate_grad)));
    EXPECT_NEAR(nodes[i].grad(), approximate_grad, tol);
  }
}


TEST(ValueTest, Construct) {
  Value value(2.0);
  EXPECT_EQ(value.data(), 2.0);
  EXPECT_EQ(value.grad(), 0.0);
}


TEST(ValueTest, SumOfProduct) {
  Value a(2.0);
  Value b(4.0);
  Value c(6.0);
  Value L = a*b + c;
  EXPECT_EQ(L.data(), 14.0);
  L.backward();
  EXPECT_EQ(L.grad(), 1.0);
  EXPECT_EQ(a.grad(), 4.0);
  EXPECT_EQ(b.grad(), 2.0);
  EXPECT_EQ(c.grad(), 1.0);
}


TEST(ValueTest, Square) {
  Value a(2.0);
  Value L = a * a;
  EXPECT_EQ(L.data(), 4.0);
  L.backward();
  EXPECT_EQ(L.grad(), 1.0);
  EXPECT_EQ(a.grad(), 4.0);
}


TEST(ValueTest, SumOfProductReuseNode) {
  Value a(2.0);
  Value b(4.0);
  Value L = a*b + a;
  EXPECT_EQ(L.data(), 10.0);
  L.backward();
  EXPECT_EQ(L.grad(), 1.0);
  EXPECT_EQ(a.grad(), 5.0);
  EXPECT_EQ(b.grad(), 2.0);
}


TEST(ValueTest, ScalarRight) {
  Value a(2.0);
  Value L = a * 3.0;
  EXPECT_EQ(L.data(), 6.0);
  L.backward();
  EXPECT_EQ(L.grad(), 1.0);
  EXPECT_EQ(a.grad(), 3.0);
}


TEST(ValueTest, ScalarLeft) {
  Value a(2.0);
  Value L = 3.0 * a;
  EXPECT_EQ(L.data(), 6.0);
  L.backward();
  EXPECT_EQ(L.grad(), 1.0);
  EXPECT_EQ(a.grad(), 3.0);
}


TEST(ValueTest, ReluZero) {
  Value a(0.0);
  relu(a).backward();
  EXPECT_EQ(a.data(), 0.0);
  EXPECT_EQ(a.grad(), 0.0);
}


TEST(ValueTest, LinearRegression) {
  Value w(0.5);
  Value bias(1.0);
  Value diff = 3.0*w + bias + -4.0;
  Value L = diff * diff;
  EXPECT_EQ(L.data(), 2.25);
  L.backward();
  EXPECT_EQ(L.grad(), 1.0);
  EXPECT_EQ(w.grad(), -9.0);
  EXPECT_EQ(bias.grad(), -3.0);
}


TEST(ValueTest, AdditionGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return v[0] + v[1]; }, {rand<double>(-3.0, 3.0), rand<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, SubtractionGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return v[0] - v[1]; }, {rand<double>(-3.0, 3.0), rand<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, MultiplicationGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return v[0] * v[1]; }, {rand<double>(-3.0, 3.0), rand<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, DivisionGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return v[0] / v[1]; }, {rand_nonzero<double>(-3.0, 3.0), rand_nonzero<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, NegationGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return -v[0]; }, {rand<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, PowerGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    int n = rand<int>(-5, 5);
    check_grad([n](const std::vector<Value>& v) { return pow(v[0], n); }, {rand_nonzero<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, ExponentialGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return exp(v[0]); }, {rand<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, LogGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return log(v[0]); }, {rand_nonzero<double>(0.0, 3.0)});
  }
}


TEST(ValueTest, TanhGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return tanh(v[0]); }, {rand<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, ReluGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return relu(v[0]); }, {rand_nonzero<double>(-3.0, 3.0)});
  }
}


TEST(ValueTest, CompoundGradients) {
  for (std::size_t i = 0; i < 50; ++i) {
    check_grad([](const std::vector<Value>& v) { return exp(tanh(v[0] + v[1] / -v[2])); }, {rand<double>(-3.0, 3.0), rand<double>(-3.0, 3.0), rand_nonzero<double>(-3.0, 3.0)});
    int n = rand<int>(-3, 3);
    check_grad([n](const std::vector<Value>& v) { return pow(log(v[0]*v[0] + 2), n) * v[1] - relu(v[2]); }, {rand<double>(-3.0, 3.0), rand<double>(-3.0, 3.0), rand_nonzero<double>(-3.0, 3.0)});
  }
}

