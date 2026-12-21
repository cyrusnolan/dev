#include "ops.hpp"
#include "test_util.hpp"
#include <gtest/gtest.h>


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

