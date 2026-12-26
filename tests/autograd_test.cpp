#include "autograd.hpp"
#include "arena.hpp"
#include "test_util.hpp"
#include <gtest/gtest.h>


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

