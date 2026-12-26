#include "autograd.hpp"
#include "arena.hpp"
#include "test_util.hpp"
#include <gtest/gtest.h>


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


TEST(AutogradTest, FPassAdd) {
  Arena arena(1024);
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
  Arena arena(1024);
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
  Arena arena(1024);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* b = tape.sum(a);
  EXPECT_EQ(b->value.numel(), 1);
  EXPECT_EQ(b->value(0), 21);
}


TEST(AutogradTest, FPassMatMul) {
  Arena arena(1024);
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


TEST(AutogradTest, BPassReusedInput) {
  Arena arena(4096);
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
  Arena arena(4096);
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


TEST(AutogradTest, BPassSumMul) {
  Arena arena(4096);
  Tape<float> tape(arena, 2);
  Variable<float>* a = make_variable<float>(arena, {2, 3});
  set_slice<float>(a->value(0, 0), {1, 2, 3, 4, 5, 6});
  Variable<float>* b = make_variable<float>(arena, {2, 3});
  set_slice<float>(b->value(0, 0), {7, 8, 9, 10, 11, 12});
  Variable<float>* c = tape.mul(a, b);
  Variable<float>* loss = tape.sum(c);
  tape.backward(loss);
  EXPECT_EQ(loss->value(0), 217);
  EXPECT_EQ(loss->grad(0), 1);
  EXPECT_EQ(a->grad(0, 0), 7);
  EXPECT_EQ(a->grad(0, 1), 8);
  EXPECT_EQ(a->grad(0, 2), 9);
  EXPECT_EQ(a->grad(1, 0), 10);
  EXPECT_EQ(a->grad(1, 1), 11);
  EXPECT_EQ(a->grad(1, 2), 12);
  EXPECT_EQ(b->grad(0, 0), 1);
  EXPECT_EQ(b->grad(0, 1), 2);
  EXPECT_EQ(b->grad(0, 2), 3);
  EXPECT_EQ(b->grad(1, 0), 4);
  EXPECT_EQ(b->grad(1, 1), 5);
  EXPECT_EQ(b->grad(1, 2), 6);
  EXPECT_EQ(c->grad(0, 0), 1);
  EXPECT_EQ(c->grad(0, 1), 1);
  EXPECT_EQ(c->grad(0, 2), 1);
  EXPECT_EQ(c->grad(1, 0), 1);
  EXPECT_EQ(c->grad(1, 1), 1);
  EXPECT_EQ(c->grad(1, 2), 1);
}


TEST(AutogradTest, BPassNumericalSumMul) {
  Arena arena(4096);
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
  Arena arena(4096);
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
  Arena arena(1 << 16);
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

