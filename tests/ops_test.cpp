#include "ops.hpp"
#include "test_util.hpp"
#include <gtest/gtest.h>
#include <limits>


TEST(OpsTest, Add) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 3});
  set_slice<float>(a(0, 0), {1, 2, 3, 4, 5, 6});
  Tensor<float> b = make_tensor<float>(arena, {2, 3});
  set_slice<float>(b(0, 0), {2, 4, 6, 8, 10, 12});
  Tensor<float> out = make_tensor<float>(arena, {2, 3});
  add(a, b, out);
  EXPECT_EQ(out(0, 0), 3);
  EXPECT_EQ(out(0, 1), 6);
  EXPECT_EQ(out(0, 2), 9);
  EXPECT_EQ(out(1, 0), 12);
  EXPECT_EQ(out(1, 1), 15);
  EXPECT_EQ(out(1, 2), 18);
}


TEST(OpsTest, Mul) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 3});
  set_slice<float>(a(0, 0), {1, 2, 3, 4, 5, 6});
  Tensor<float> b = make_tensor<float>(arena, {2, 3});
  set_slice<float>(b(0, 0), {2, 4, 6, 8, 10, 12});
  Tensor<float> out = make_tensor<float>(arena, {2, 3});
  mul(a, b, out);
  EXPECT_EQ(out(0, 0), 2);
  EXPECT_EQ(out(0, 1), 8);
  EXPECT_EQ(out(0, 2), 18);
  EXPECT_EQ(out(1, 0), 32);
  EXPECT_EQ(out(1, 1), 50);
  EXPECT_EQ(out(1, 2), 72);
}


TEST(OpsTest, AddBias) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {2, 3, 2});
  set_slice<float>(x(0, 0, 0), {1, 2, 3, 4, 5, 6});
  set_slice<float>(x(1, 0, 0), {7, 8, 9, 10, 11, 12});
  Tensor<float> bias = make_tensor<float>(arena, {2});
  set_slice<float>(bias(0), {10, 11});
  Tensor<float> out = make_tensor<float>(arena, {2, 3, 2});
  add_bias(x, bias, out);
  EXPECT_EQ(out(0, 0, 0), 11);
  EXPECT_EQ(out(0, 0, 1), 13);
  EXPECT_EQ(out(0, 1, 0), 13);
  EXPECT_EQ(out(0, 1, 1), 15);
  EXPECT_EQ(out(0, 2, 0), 15);
  EXPECT_EQ(out(0, 2, 1), 17);
  EXPECT_EQ(out(1, 0, 0), 17);
  EXPECT_EQ(out(1, 0, 1), 19);
  EXPECT_EQ(out(1, 1, 0), 19);
  EXPECT_EQ(out(1, 1, 1), 21);
  EXPECT_EQ(out(1, 2, 0), 21);
  EXPECT_EQ(out(1, 2, 1), 23);
}


TEST(OpsTest, Scale) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {2, 3});
  set_slice<float>(x(0, 0), {1, 2, 3, 4, 5, 6});
  Tensor<float> out = make_tensor<float>(arena, {2, 3});
  scale<float>(x, 3, out);
  EXPECT_EQ(out(0, 0), 3);
  EXPECT_EQ(out(0, 1), 6);
  EXPECT_EQ(out(0, 2), 9);
  EXPECT_EQ(out(1, 0), 12);
  EXPECT_EQ(out(1, 1), 15);
  EXPECT_EQ(out(1, 2), 18);
}


TEST(OpsTest, Relu) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {2, 3});
  set_slice<float>(x(0, 0), {1, -2, -3, 4, 5, -6});
  Tensor<float> out = make_tensor<float>(arena, {2, 3});
  relu(x, out);
  EXPECT_EQ(out(0, 0), 1);
  EXPECT_EQ(out(0, 1), 0);
  EXPECT_EQ(out(0, 2), 0);
  EXPECT_EQ(out(1, 0), 4);
  EXPECT_EQ(out(1, 1), 5);
  EXPECT_EQ(out(1, 2), 0);
}


TEST(OpsTest, MatMul) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 3});
  set_slice<float>(a(0, 0), {1, 2, 3, 4, 5, 6});
  Tensor<float> b = make_tensor<float>(arena, {3, 1});
  set_slice<float>(b(0, 0), {7, 8, 9});
  Tensor<float> out = make_tensor<float>(arena, {2, 1});
  matmul(a, b, out);
  EXPECT_EQ(out(0, 0), 50);
  EXPECT_EQ(out(1, 0), 122);
}


TEST(OpsTest, MatMulAdd) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 3});
  set_slice<float>(a(0, 0), {1, 2, 3, 4, 5, 6});
  Tensor<float> b = make_tensor<float>(arena, {3, 1});
  set_slice<float>(b(0, 0), {7, 8, 9});
  Tensor<float> out = make_tensor<float>(arena, {2, 1});
  set_slice<float>(out(0, 0), {10, 11});
  matmul_add(a, b, out);
  EXPECT_EQ(out(0, 0), 60);
  EXPECT_EQ(out(1, 0), 133);
}


TEST(OpsTest, BatchMatMul3D) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 3, 4});
  set_slice<float>(a(0, 0, 0), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  set_slice<float>(a(1, 0, 0), {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  Tensor<float> b = make_tensor<float>(arena, {2, 4, 1});
  set_slice<float>(b(0, 0, 0), {1, 2, 3, 4});
  set_slice<float>(b(1, 0, 0), {5, 6, 7, 8});
  Tensor<float> out = make_tensor<float>(arena, {2, 3, 1});
  bmm(a, b, out);
  EXPECT_EQ(out(0, 0, 0), 30);
  EXPECT_EQ(out(0, 1, 0), 70);
  EXPECT_EQ(out(0, 2, 0), 110);
  EXPECT_EQ(out(1, 0, 0), 382);
  EXPECT_EQ(out(1, 1, 0), 486);
  EXPECT_EQ(out(1, 2, 0), 590);
}


TEST(OpsTest, BatchMatMulAdd3D) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 3, 4});
  set_slice<float>(a(0, 0, 0), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  set_slice<float>(a(1, 0, 0), {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  Tensor<float> b = make_tensor<float>(arena, {2, 4, 1});
  set_slice<float>(b(0, 0, 0), {1, 2, 3, 4});
  set_slice<float>(b(1, 0, 0), {5, 6, 7, 8});
  Tensor<float> out = make_tensor<float>(arena, {2, 3, 1});
  set_slice<float>(out(0, 0, 0), {1, 2, 3});
  set_slice<float>(out(1, 0, 0), {4, 5, 6});
  bmm_add(a, b, out);
  EXPECT_EQ(out(0, 0, 0), 31);
  EXPECT_EQ(out(0, 1, 0), 72);
  EXPECT_EQ(out(0, 2, 0), 113);
  EXPECT_EQ(out(1, 0, 0), 386);
  EXPECT_EQ(out(1, 1, 0), 491);
  EXPECT_EQ(out(1, 2, 0), 596);
}


TEST(OpsTest, BatchMatMul4D) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 2, 3, 4});
  set_slice<float>(a(0, 0, 0, 0), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  set_slice<float>(a(0, 1, 0, 0), {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  set_slice<float>(a(1, 0, 0, 0), {25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36});
  set_slice<float>(a(1, 1, 0, 0), {37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48});
  Tensor<float> b = make_tensor<float>(arena, {2, 2, 4, 1});
  set_slice<float>(b(0, 0, 0, 0), {1, 2, 3, 4});
  set_slice<float>(b(0, 1, 0, 0), {5, 6, 7, 8});
  set_slice<float>(b(1, 0, 0, 0), {9, 10, 11, 12});
  set_slice<float>(b(1, 1, 0, 0), {13, 14, 15, 16});
  Tensor<float> out = make_tensor<float>(arena, {2, 2, 3, 1});
  bmm(a, b, out);
  EXPECT_EQ(out(0, 0, 0, 0), 30);
  EXPECT_EQ(out(0, 0, 1, 0), 70);
  EXPECT_EQ(out(0, 0, 2, 0), 110);
  EXPECT_EQ(out(0, 1, 0, 0), 382);
  EXPECT_EQ(out(0, 1, 1, 0), 486);
  EXPECT_EQ(out(0, 1, 2, 0), 590);
  EXPECT_EQ(out(1, 0, 0, 0), 1118);
  EXPECT_EQ(out(1, 0, 1, 0), 1286);
  EXPECT_EQ(out(1, 0, 2, 0), 1454);
  EXPECT_EQ(out(1, 1, 0, 0), 2238);
  EXPECT_EQ(out(1, 1, 1, 0), 2470);
  EXPECT_EQ(out(1, 1, 2, 0), 2702);
}


TEST(OpsTest, BatchMatMulAdd4D) {
  Arena arena(1024);
  Tensor<float> a = make_tensor<float>(arena, {2, 2, 3, 4});
  set_slice<float>(a(0, 0, 0, 0), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  set_slice<float>(a(0, 1, 0, 0), {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  set_slice<float>(a(1, 0, 0, 0), {25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36});
  set_slice<float>(a(1, 1, 0, 0), {37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48});
  Tensor<float> b = make_tensor<float>(arena, {2, 2, 4, 1});
  set_slice<float>(b(0, 0, 0, 0), {1, 2, 3, 4});
  set_slice<float>(b(0, 1, 0, 0), {5, 6, 7, 8});
  set_slice<float>(b(1, 0, 0, 0), {9, 10, 11, 12});
  set_slice<float>(b(1, 1, 0, 0), {13, 14, 15, 16});
  Tensor<float> out = make_tensor<float>(arena, {2, 2, 3, 1});
  set_slice<float>(out(0, 0, 0, 0), {1, 2, 3});
  set_slice<float>(out(0, 1, 0, 0), {4, 5, 6});
  set_slice<float>(out(1, 0, 0, 0), {7, 8, 9});
  set_slice<float>(out(1, 1, 0, 0), {10, 11, 12});
  bmm_add(a, b, out);
  EXPECT_EQ(out(0, 0, 0, 0), 31);
  EXPECT_EQ(out(0, 0, 1, 0), 72);
  EXPECT_EQ(out(0, 0, 2, 0), 113);
  EXPECT_EQ(out(0, 1, 0, 0), 386);
  EXPECT_EQ(out(0, 1, 1, 0), 491);
  EXPECT_EQ(out(0, 1, 2, 0), 596);
  EXPECT_EQ(out(1, 0, 0, 0), 1125);
  EXPECT_EQ(out(1, 0, 1, 0), 1294);
  EXPECT_EQ(out(1, 0, 2, 0), 1463);
  EXPECT_EQ(out(1, 1, 0, 0), 2248);
  EXPECT_EQ(out(1, 1, 1, 0), 2481);
  EXPECT_EQ(out(1, 1, 2, 0), 2714);
}


TEST(OpsTest, BatchMatMul4DTransposed) {
  Arena arena(1024);
  Tensor<float> q = make_tensor<float>(arena, {1, 2, 2, 3});
  set_slice<float>(q(0, 0, 0, 0), {1, 2, 3, 4, 5, 6});
  set_slice<float>(q(0, 1, 0, 0), {2, 0, 1, 0, 3, 2});
  Tensor<float> k = make_tensor<float>(arena, {1, 2, 3, 3});
  set_slice<float>(k(0, 0, 0, 0), {1, 0, 0, 0, 1, 0, 1, 1, 1});
  set_slice<float>(k(0, 1, 0, 0), {1, 1, 0, 0, 1, 1, 2, 0, 1});
  Tensor<float> out = make_tensor<float>(arena, {1, 2, 2, 3});
  bmm(q, k.transpose(2, 3), out);
  EXPECT_EQ(out(0, 0, 0, 0), 1);
  EXPECT_EQ(out(0, 0, 0, 1), 2);
  EXPECT_EQ(out(0, 0, 0, 2), 6);
  EXPECT_EQ(out(0, 0, 1, 0), 4);
  EXPECT_EQ(out(0, 0, 1, 1), 5);
  EXPECT_EQ(out(0, 0, 1, 2), 15);
  EXPECT_EQ(out(0, 1, 0, 0), 2);
  EXPECT_EQ(out(0, 1, 0, 1), 1);
  EXPECT_EQ(out(0, 1, 0, 2), 5);
  EXPECT_EQ(out(0, 1, 1, 0), 3);
  EXPECT_EQ(out(0, 1, 1, 1), 5);
  EXPECT_EQ(out(0, 1, 1, 2), 2);
}


TEST(OpsTest, Softmax) {
  Arena arena(1024);
  const float eps = 1e-5;
  const float inf = std::numeric_limits<float>::infinity();
  Tensor<float> x = make_tensor<float>(arena, {3, 3});
  set_slice<float>(x(0, 0), {1, 2, 3, 1000, 1001, 1002, 0, 0, -inf});
  Tensor<float> out = make_tensor<float>(arena, {3, 3});
  softmax<float>(x, out);
  EXPECT_NEAR(out(0, 0), 0.090030, eps);
  EXPECT_NEAR(out(0, 1), 0.244728, eps);
  EXPECT_NEAR(out(0, 2), 0.665240, eps);
  EXPECT_NEAR(out(1, 0), 0.090030, eps);
  EXPECT_NEAR(out(1, 1), 0.244728, eps);
  EXPECT_NEAR(out(1, 2), 0.665240, eps);
  EXPECT_NEAR(out(2, 0), 0.5, eps);
  EXPECT_NEAR(out(2, 1), 0.5, eps);
  EXPECT_EQ(out(2, 2), 0.0f);
}


TEST(OpsTest, Layernorm) {
  Arena arena(1024);
  const float eps = 1e-4;
  Tensor<float> x = make_tensor<float>(arena, {2, 2});
  set_slice<float>(x(0, 0), {1, 3, 5, 5});
  Tensor<float> gain = make_tensor<float>(arena, {2});
  set_slice<float>(gain(0), {1, 1});
  Tensor<float> bias = make_tensor<float>(arena, {2});
  set_slice<float>(bias(0), {0, 0});
  Tensor<float> out = make_tensor<float>(arena, {2, 2});
  layernorm<float>(x, gain, bias, 1e-5, out);
  EXPECT_NEAR(out(0, 0), -1, eps);
  EXPECT_NEAR(out(0, 1), 1, eps);
  EXPECT_NEAR(out(1, 0), 0, eps);
  EXPECT_NEAR(out(1, 1), 0, eps);
  set_slice<float>(gain(0), {2, 3});
  set_slice<float>(bias(0), {10, 20});
  layernorm<float>(x, gain, bias, 1e-5, out);
  EXPECT_NEAR(out(0, 0), 8, eps);
  EXPECT_NEAR(out(0, 1), 23, eps);
  EXPECT_NEAR(out(1, 0), 10, eps);
  EXPECT_NEAR(out(1, 1), 20, eps);
}


TEST(OpsTest, CrossEntropyAveragesRows) {
  Arena arena(1024);
  const float eps = 1e-4;
  float loss;
  Tensor<float> logits = make_tensor<float>(arena, {2, 3});
  set_slice<float>(logits(0, 0), {1, 2, 3, 0, 0, 0});
  Tensor<int32_t> targets = make_tensor<int32_t>(arena, {2});
  set_slice<int32_t>(targets(0), {2, 1});
  loss = cross_entropy<float>(logits, targets);
  EXPECT_NEAR(loss, 0.7531, eps);
}


TEST(OpsTest, CrossEntropyConfidentRight) {
  Arena arena(1024);
  const float eps = 1e-4;
  float loss;
  Tensor<float> logits = make_tensor<float>(arena, {1, 3});
  set_slice<float>(logits(0, 0), {1000, 0, 0});
  Tensor<int32_t> targets = make_tensor<int32_t>(arena, {1});
  set_slice<int32_t>(targets(0), {0});
  loss = cross_entropy<float>(logits, targets);
  EXPECT_NEAR(loss, 0.0, eps);
}


TEST(OpsTest, CrossEntropyConfidentWrong) {
  Arena arena(1024);
  const float eps = 1e-4;
  float loss;
  Tensor<float> logits = make_tensor<float>(arena, {1, 3});
  set_slice<float>(logits(0, 0), {1000, 0, 0});
  Tensor<int32_t> targets = make_tensor<int32_t>(arena, {1});
  set_slice<int32_t>(targets(0), {1});
  loss = cross_entropy<float>(logits, targets);
  EXPECT_NEAR(loss, 1000.0, eps);
}


TEST(OpsTest, Copy1D) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {3});
  set_slice<float>(x(0), {1, 2, 3});
  Tensor<float> y = make_tensor<float>(arena, {3});
  copy(x, y);
  EXPECT_EQ(y(0), 1);
  EXPECT_EQ(y(1), 2);
  EXPECT_EQ(y(2), 3);
}


TEST(OpsTest, Copy2D) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {2, 3});
  set_slice<float>(x(0, 0), {1, 2, 3, 4, 5, 6});
  Tensor<float> xt = x.transpose(0, 1);
  Tensor<float> y = make_tensor<float>(arena, {3, 2});
  copy(xt, y);
  EXPECT_EQ(y(0, 0), 1);
  EXPECT_EQ(y(0, 1), 4);
  EXPECT_EQ(y(1, 0), 2);
  EXPECT_EQ(y(1, 1), 5);
  EXPECT_EQ(y(2, 0), 3);
  EXPECT_EQ(y(2, 1), 6);
}


TEST(OpsTest, Copy3D) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {3, 2, 2});
  set_slice<float>(x(0, 0, 0), {1, 2, 3, 4});
  set_slice<float>(x(1, 0, 0), {5, 6, 7, 8});
  set_slice<float>(x(2, 0, 0), {9, 10, 11, 12});
  Tensor<float> xt = x.transpose(0, 1);
  Tensor<float> y = make_tensor<float>(arena, {2, 3, 2});
  copy(xt, y);
  EXPECT_EQ(y(0, 0, 0), 1);
  EXPECT_EQ(y(0, 0, 1), 2);
  EXPECT_EQ(y(0, 1, 0), 5);
  EXPECT_EQ(y(0, 1, 1), 6);
  EXPECT_EQ(y(0, 2, 0), 9);
  EXPECT_EQ(y(0, 2, 1), 10);
  EXPECT_EQ(y(1, 0, 0), 3);
  EXPECT_EQ(y(1, 0, 1), 4);
  EXPECT_EQ(y(1, 1, 0), 7);
  EXPECT_EQ(y(1, 1, 1), 8);
  EXPECT_EQ(y(1, 2, 0), 11);
  EXPECT_EQ(y(1, 2, 1), 12);
}


TEST(OpsTest, Copy4D) {
  Arena arena(1024);
  Tensor<float> x = make_tensor<float>(arena, {1, 2, 3, 2});
  set_slice<float>(x(0, 0, 0, 0), {1, 2, 3, 4, 5, 6});
  set_slice<float>(x(0, 1, 0, 0), {7, 8, 9, 10, 11, 12});
  Tensor<float> xt = x.transpose(1, 2);
  Tensor<float> y = make_tensor<float>(arena, {1, 3, 2, 2});
  copy(xt, y);
  Tensor<float> yr = y.reshape({1, 3, 4});
  EXPECT_EQ(yr(0, 0, 0), 1);
  EXPECT_EQ(yr(0, 0, 1), 2);
  EXPECT_EQ(yr(0, 0, 2), 7);
  EXPECT_EQ(yr(0, 0, 3), 8);
  EXPECT_EQ(yr(0, 1, 0), 3);
  EXPECT_EQ(yr(0, 1, 1), 4);
  EXPECT_EQ(yr(0, 1, 2), 9);
  EXPECT_EQ(yr(0, 1, 3), 10);
  EXPECT_EQ(yr(0, 2, 0), 5);
  EXPECT_EQ(yr(0, 2, 1), 6);
  EXPECT_EQ(yr(0, 2, 2), 11);
  EXPECT_EQ(yr(0, 2, 3), 12);
}

