#include "value.hpp"
#include <gtest/gtest.h>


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

