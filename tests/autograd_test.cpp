#include "autograd.hpp"
#include "arena.hpp"
#include "test_util.hpp"
#include <gtest/gtest.h>
#include <limits>


template <typename F, typename T>
void check_grad(F f, Variable<T>* variable, double dx = 1e-6, double rel_tol = 1e-6, double abs_tol = 1e-6) {
  Arena scratch(1 << 16);
  Tape<T> tape(scratch, 16);
  for (std::size_t i = 0; i < variable->value.numel(); ++i) {
    variable->grad.data_[i] = 0;
  }
  Variable<T>* loss = f(tape);
  tape.backward(loss);
  for (std::size_t i = 0; i < variable->value.numel(); ++i) {
    double h = dx * std::max(1.0, std::abs(variable->value.data_[i]));
    T orig = variable->value.data_[i];
    variable->value.data_[i] = orig + h;
    tape.reset();
    T hi = f(tape)->value.data_[0];
    variable->value.data_[i] = orig - h;
    tape.reset();
    T lo = f(tape)->value.data_[0];
    variable->value.data_[i] = orig;
    T numerical = (hi - lo) / (2 * h);
    double tol = std::max(abs_tol, rel_tol * std::max(std::abs(variable->grad.data_[i]), std::abs(numerical)));
    EXPECT_NEAR(variable->grad.data_[i], numerical, tol);
  }  
}


TEST(AutogradTest, TapeFull) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 1);
  Variable<float>* a = make_variable<float>(arena, {1});
  Variable<float>* b = make_variable<float>(arena, {1});
  EXPECT_DEATH(tape.sum(tape.mul(a, b)), "Could not create entry");
}


TEST(AutogradTest, FPassAdd) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* b = make_variable<float>(arena, {2, 3});
  set_slice<float>(b->value(0, 0), {7, 8, 9, 10, 11, 12});
  Variable<float>* c = tape.add(a, b);
  EXPECT_EQ(c->value(0, 0), 8);
  EXPECT_EQ(c->value(0, 1), 10);
  EXPECT_EQ(c->value(0, 2), 12);
  EXPECT_EQ(c->value(1, 0), 14);
  EXPECT_EQ(c->value(1, 1), 16);
  EXPECT_EQ(c->value(1, 2), 18);
}


TEST(AutogradTest, FPassMul) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* b = make_variable<float>(arena, {2, 3});
  set_slice<float>(b->value(0, 0), {7, 8, 9, 10, 11, 12});
  Variable<float>* c = tape.mul(a, b);
  EXPECT_EQ(c->value(0, 0), 7);
  EXPECT_EQ(c->value(0, 1), 16);
  EXPECT_EQ(c->value(0, 2), 27);
  EXPECT_EQ(c->value(1, 0), 40);
  EXPECT_EQ(c->value(1, 1), 55);
  EXPECT_EQ(c->value(1, 2), 72);
}


TEST(AutogradTest, FPassSum) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* b = tape.sum(a);
  EXPECT_EQ(b->value.numel(), 1);
  EXPECT_EQ(b->value(0), 21);
}


TEST(AutogradTest, FPassMatMul) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* b = make_variable<float>(arena, {3, 2});
  set_slice<float>(b->value(0, 0), {7, 8, 9, 10, 11, 12});
  Variable<float>* c = tape.matmul(a, b);
  EXPECT_EQ(c->value(0, 0), 58);
  EXPECT_EQ(c->value(0, 1), 64);
  EXPECT_EQ(c->value(1, 0), 139);
  EXPECT_EQ(c->value(1, 1), 154);
}


TEST(AutogradTest, FPassRelu) {
  Arena arena(1 << 12);
  Tape<float> tape{arena, 2};
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {-1, -2, 3, 4, 5, -6});
  Variable<float>* out = tape.relu(a);
  EXPECT_EQ(out->value(0, 0), 0);
  EXPECT_EQ(out->value(0, 1), 0);
  EXPECT_EQ(out->value(0, 2), 3);
  EXPECT_EQ(out->value(1, 0), 4);
  EXPECT_EQ(out->value(1, 1), 5);
  EXPECT_EQ(out->value(1, 2), 0);
}


TEST(AutogradTest, FPassBias) {
  Arena arena(1 << 12);
  Tape<float> tape{arena, 2};
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* bias = make_variable<float>(arena, {3});
  set_slice<float>(bias->value(0), {7, 8, 9});
  Variable<float>* out = tape.add_bias(a, bias);
  EXPECT_EQ(out->value(0, 0), 8);
  EXPECT_EQ(out->value(0, 1), 10);
  EXPECT_EQ(out->value(0, 2), 12);
  EXPECT_EQ(out->value(1, 0), 11);
  EXPECT_EQ(out->value(1, 1), 13);
  EXPECT_EQ(out->value(1, 2), 15);
}


TEST(AutogradTest, FPassScale) {
  Arena arena{1 << 12};
  Tape<float> tape{arena, 2};
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* out = tape.scale(a, 2);
  EXPECT_EQ(out->value(0, 0), 2);
  EXPECT_EQ(out->value(0, 1), 4);
  EXPECT_EQ(out->value(0, 2), 6);
  EXPECT_EQ(out->value(1, 0), 8);
  EXPECT_EQ(out->value(1, 1), 10);
  EXPECT_EQ(out->value(1, 2), 12);
}


TEST(AutogradTest, FPassSoftmax) {
  const float eps = 1e-5;
  const float inf = std::numeric_limits<float>::infinity();
  Arena arena(1 << 12);
  Tape<float> tape{arena, 2};
  Variable<float>* a = make_variable<float>(arena, {3, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 1000, 1001, 1002, 0, 0, -inf});
  Variable<float>* out = tape.softmax(a);
  EXPECT_NEAR(out->value(0, 0), 0.090030, eps);
  EXPECT_NEAR(out->value(0, 1), 0.244728, eps);
  EXPECT_NEAR(out->value(0, 2), 0.665240, eps);
  EXPECT_NEAR(out->value(1, 0), 0.090030, eps);
  EXPECT_NEAR(out->value(1, 1), 0.244728, eps);
  EXPECT_NEAR(out->value(1, 2), 0.665240, eps);
  EXPECT_NEAR(out->value(2, 0), 0.5, eps);
  EXPECT_NEAR(out->value(2, 1), 0.5, eps);
  EXPECT_EQ(out->value(2, 2), 0.0f);
}


TEST(AutogradTest, FPassCrossEntropy) {
  Arena arena{1 << 12};
  Tape<float> tape{arena, 2};
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 4, -0.5, 0.2, 5});
  Tensor<int32_t> targets = make_tensor<int32_t>(arena, {2});
  set_slice<int32_t>(targets(0), {0, 1});
  Variable<float>* out = tape.cross_entropy(a, &targets);
  EXPECT_NEAR(out->value(0), 3.99104365, 1e-6);
}


TEST(AutogradTest, FPassLayernorm) {
  float eps = 1e-6;
  Arena arena{1 << 12};
  Tape<float> tape{arena, 2};
  Variable<float>* a = make_variable<float>(arena, {2, 4});
  set_slice<float>(a->value(0, 0), {1, 2, 4, 8, 3, -1, 0.5, 2});
  Variable<float>* gain = make_variable<float>(arena, {4});
  set_slice<float>(gain->value(0), {1, 0.5, 0.8, 0.9});
  Variable<float>* bias = make_variable<float>(arena, {4});
  set_slice<float>(bias->value(0), {2, 2.5, 3, -1});
  Variable<float>* out = tape.layernorm(a, gain, bias, eps);
  EXPECT_NEAR(out->value(0, 0), 0.97424471, eps);
  EXPECT_NEAR(out->value(0, 1), 2.17362332, eps);
  EXPECT_NEAR(out->value(0, 2), 3.07460038, eps);
  EXPECT_NEAR(out->value(0, 3), 0.42673236, eps);
  EXPECT_NEAR(out->value(1, 0), 3.23717915, eps);
  EXPECT_NEAR(out->value(1, 1), 1.79893182, eps);
  EXPECT_NEAR(out->value(1, 2), 2.67008556, eps);
  EXPECT_NEAR(out->value(1, 3), -0.48038476, eps);
}


TEST(AutogradTest, BPassReusedInput) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {1});
  a->value(0) = 2;
  Variable<float>* b = make_variable<float>(arena, {1});
  b->value(0) = 3;
  Variable<float>* c = tape.mul(a, b);
  Variable<float>* loss = tape.add(c, a);
  tape.backward(loss);
  EXPECT_EQ(loss->value(0), 8);
  EXPECT_EQ(loss->grad(0), 1);
  EXPECT_EQ(a->grad(0), 4);
  EXPECT_EQ(b->grad(0), 2);
  EXPECT_EQ(c->grad(0), 1);
}


TEST(AutogradTest, BPassSquare) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {1});
  a->value(0) = 3;
  Variable<float>* b = make_variable<float>(arena, {1});
  b->value(0) = 2;
  Variable<float>* c = tape.mul(a, a);
  Variable<float>* loss = tape.mul(c, b);
  tape.backward(loss);
  EXPECT_EQ(loss->value(0), 18);
  EXPECT_EQ(loss->grad(0), 1);
  EXPECT_EQ(a->grad(0), 12);
  EXPECT_EQ(b->grad(0), 9);
  EXPECT_EQ(c->grad(0), 2);
}


TEST(AutogradTest, BPassNumericalSumMul) {
  Arena arena(1 << 12);
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* b = make_variable<double>(arena, {2, 3});
  set_slice<double>(b->value(0, 0), {7, 8, 9, 10, 11, 12});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(a, b));
  };
  check_grad(f, a);
  check_grad(f, b);
}


TEST(AutogradTest, BPassMatMul) {
  Arena arena(1 << 12);
  Tape<float> tape(arena, 4);
  Variable<float>* a = make_variable<float>(arena, {1, 2});
  set_slice<float>(a->value(0, 0), {1, 2});
  Variable<float>* b = make_variable<float>(arena, {2, 2});
  set_slice<float>(b->value(0, 0), {3, 4, 5, 6});
  Variable<float>* w = make_variable<float>(arena, {1, 2});
  set_slice<float>(w->value(0, 0), {1, 10});
  Variable<float>* loss = tape.sum(tape.mul(tape.matmul(a, b), w));
  tape.backward(loss);
  EXPECT_EQ(loss->value(0), 173);
  EXPECT_EQ(loss->grad(0), 1);
  EXPECT_EQ(a->grad(0, 0), 43);
  EXPECT_EQ(a->grad(0, 1), 65);
  EXPECT_EQ(b->grad(0, 0), 1);
  EXPECT_EQ(b->grad(0, 1), 10);
  EXPECT_EQ(b->grad(1, 0), 2);
  EXPECT_EQ(b->grad(1, 1), 20);
}


TEST(AutogradTest, BPassNumericalMatMul) {
  Arena arena(1 << 12);
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* b = make_variable<double>(arena, {3, 4});
  set_slice<double>(b->value(0, 0), {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  Variable<double>* w = make_variable<double>(arena, {2, 4});
  set_slice<double>(w->value(0, 0), {19, 20, 21, 22, 23, 24, 25, 26});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.matmul(a, b), w));
  };
  check_grad(f, a);
  check_grad(f, b);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalRelu) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {-1, 2, -3, 4, 5, -6});
  Variable<double>* w = make_variable<double>(arena, {2, 3});
  set_slice<double>(w->value(0, 0), {7, 8, 9, 10, 11, 12});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.relu(a), w));
  };
  check_grad(f, a);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalBias) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* bias = make_variable<double>(arena, {3});
  set_slice<double>(bias->value(0), {7, 8, 9});
  Variable<double>* w = make_variable<double>(arena, {2, 3});
  set_slice<double>(w->value(0, 0), {10, 11, 12, 13, 14, 15});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.add_bias(a, bias), w));
  };
  check_grad(f, a);
  check_grad(f, bias);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalScale) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* w = make_variable<double>(arena, {2, 3});
  set_slice<double>(w->value(0, 0), {7, 8, 9, 10, 11, 12});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.scale(a, 2), w));
  };
  check_grad(f, a);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalReshape) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {3, 2});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* w = make_variable<double>(arena, {2, 3});
  set_slice<double>(w->value(0, 0), {7, 8, 9, 10, 11, 12});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.reshape(a, {2, 3}), w));
  };
  check_grad(f, a);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalTranspose) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* b = make_variable<double>(arena, {2, 4});
  set_slice<double>(b->value(0, 0), {7, 8, 9, 10, 11, 12, 13, 14});
  Variable<double>* w = make_variable<double>(arena, {3, 4});
  set_slice<double>(w->value(0, 0), {15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.matmul(tape.transpose(a, 0, 1), b), w));
  };
  check_grad(f, a);
  check_grad(f, b);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalBatchMatMul3D) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 2, 3});
  set_slice<double>(a->value(0, 0, 0), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  Variable<double>* b = make_variable<double>(arena, {2, 3, 1});
  set_slice<double>(b->value(0, 0, 0), {13, 14, 15, 16, 17, 18});
  Variable<double>* w = make_variable<double>(arena, {2, 2, 1});
  set_slice<double>(w->value(0, 0, 0), {19, 20, 21, 22});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.bmm(a, b), w));
  };
  check_grad(f, a);
  check_grad(f, b);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalBatchMatMul4D) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 2, 3, 4});
  Variable<double>* b = make_variable<double>(arena, {2, 2, 3, 4});
  for (std::size_t i = 0; i < a->value.numel(); ++i) {
    a->value.data_[i] = std::sin(i);
    b->value.data_[i] = std::cos(i);
  }
  Variable<double>* w = make_variable<double>(arena, {2, 2, 3, 3});
  for (std::size_t i = 0; i < w->value.numel(); ++i) {
    w->value.data_[i] = i + 1;
  }
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.bmm(a, tape.transpose(b, 2, 3)), w));
  };
  check_grad(f, a);
  check_grad(f, b);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalCopy2D) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {3, 2});
  set_slice<double>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<double>* w = make_variable<double>(arena, {2, 3});
  set_slice<double>(w->value(0, 0), {7, 8, 9, 10, 11, 12});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.copy(tape.transpose(a, 0, 1)), w));
  };
  check_grad(f, a);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalCopy4D) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 3, 4, 2});
  Variable<double>* w = make_variable<double>(arena, {2, 4, 6});
  for (std::size_t i = 0; i < a->value.numel(); ++i) {
    a->value.data_[i] = std::sin(i);
    w->value.data_[i] = i + 1;
  }
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.reshape(tape.copy(tape.transpose(a, 1, 2)), {2, 4, 6}), w));
  };
  check_grad(f, a);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalSoftmax) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 3});
  set_slice<double>(a->value(0, 0), {-0.5, 0.3, 1.0, -1.0, 1.1, 0.2});
  Variable<double>* w = make_variable<double>(arena, {2, 3});
  set_slice<double>(w->value(0, 0), {1, 2, 3, 4, 5, 6});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.softmax(a), w));
  };
  check_grad(f, a);
  check_grad(f, w);
}


TEST(AutogradTest, BPassNumericalCrossEntropy) {
  Arena arena{1 << 12};
  Variable<double>* logits = make_variable<double>(arena, {2, 3});
  set_slice<double>(logits->value(0, 0), {1, 2, 3, 0.5, -1.0, 0.2});
  Tensor<int32_t> targets = make_tensor<int32_t>(arena, {2});
  set_slice<int32_t>(targets(0), {2, 0});
  auto f = [&](Tape<double>& tape) {
    return tape.scale(tape.cross_entropy(logits, &targets), 3);
  };
  check_grad(f, logits);
}


TEST(AutogradTest, BPassNumericalLayernorm) {
  Arena arena{1 << 12};
  Variable<double>* a = make_variable<double>(arena, {2, 4});
  set_slice<double>(a->value(0, 0), {1, 2, 4, 8, 3, -1, 0.5, 2});
  Variable<double>* gain = make_variable<double>(arena, {4});
  set_slice<double>(gain->value(0), {0.3, 1, 1.1, 1.2});
  Variable<double>* bias = make_variable<double>(arena, {4});
  set_slice<double>(bias->value(0), {-0.2, 1, 2, 0.7});
  Variable<double>* w = make_variable<double>(arena, {2, 4});
  set_slice<double>(w->value(0, 0), {1, 2, 3, 4, 5, 6, 7, 8});
  auto f = [&](Tape<double>& tape) {
    return tape.sum(tape.mul(tape.layernorm(a, gain, bias, 1e-6), w));
  };
  check_grad(f, a);
  check_grad(f, gain);
  check_grad(f, bias);
  check_grad(f, w);
}

