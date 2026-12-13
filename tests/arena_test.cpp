#include "arena.hpp"
#include <gtest/gtest.h>


TEST(ArenaTest, Alignment) {
  Arena arena(1024);
  uint8_t* a = arena.alloc<uint8_t>(1);
  ASSERT_NE(a, nullptr);
  float* b = arena.alloc<float>(16);
  ASSERT_NE(b, nullptr);
  float* c = arena.alloc<float>(4, 16);
  ASSERT_NE(c, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(b) % 64, 0);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(c) % 16, 0);
}


TEST(ArenaTest, NonOverlapping) {
  Arena arena(1024);
  float* a = arena.alloc<float>(4);
  a[0] = 1.0f;
  a[1] = 2.0f;
  a[2] = 3.0f;
  a[3] = 4.0f;
  float* b = arena.alloc<float>(4);
  b[0] = 5.0f;
  b[1] = 6.0f;
  b[2] = 7.0f;
  b[3] = 8.0f;
  EXPECT_EQ(a[0], 1.0f);
  EXPECT_EQ(a[1], 2.0f);
  EXPECT_EQ(a[2], 3.0f);
  EXPECT_EQ(a[3], 4.0f);
}


TEST(ArenaTest, Reset) {
  Arena arena(1024);
  float* a = arena.alloc<float>(10);
  arena.reset();
  float* b = arena.alloc<float>(5);
  EXPECT_EQ(a, b);
}


TEST(ArenaTest, SaveRestore) {
  Arena arena(1024);
  float* a = arena.alloc<float>(5);
  a[0] = 1.0f;
  std::size_t mark = arena.save();
  float* b = arena.alloc<float>(5);
  b[0] = 2.0f;
  arena.restore(mark);
  float* c = arena.alloc<float>(5);
  EXPECT_EQ(b, c);
  EXPECT_EQ(a[0], 1.0f);
  EXPECT_EQ(b[0], 2.0f);
  EXPECT_EQ(c[0], 2.0f);
}


TEST(ArenaTest, OutOfCapacity) {
  Arena arena(128);
  arena.alloc<uint8_t>(64);
  std::size_t checkpoint = arena.save();
  EXPECT_EQ(arena.alloc<uint8_t>(100), nullptr);
  EXPECT_EQ(arena.save(), checkpoint);
}

