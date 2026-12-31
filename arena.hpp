#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <sanitizer/asan_interface.h>


class Arena {
  public:
  explicit Arena(std::size_t capacity) {
    capacity_ = (capacity + 63) & ~std::size_t(63);
    assert(capacity_ != 0);
    base_ = static_cast<uint8_t*>(std::aligned_alloc(64, capacity_));
    if (base_ == nullptr) {
      fprintf(stderr, "Error creating arena with capacity %zu bytes\n", capacity_);
      std::abort();
    }
    ASAN_POISON_MEMORY_REGION(base_, capacity_);
  }
  ~Arena() {
    ASAN_UNPOISON_MEMORY_REGION(base_, capacity_);
    std::free(base_);
  }
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&& other) noexcept = delete;
  Arena& operator=(Arena&& other) noexcept = delete;

  template <typename T>
  T* alloc(std::size_t count, std::size_t align = 64) {
    assert(align > 0);
    assert(align <= 64);
    assert((align & (align - 1)) == 0);
    assert(align >= alignof(T));
    std::size_t aligned = (offset_ + align - 1) & ~(align - 1);
    std::size_t bytes = count * sizeof(T);
    if (aligned + bytes > capacity_) {
      fprintf(stderr,
              "Requested too many bytes in arena.\n"
              "Requested: %zu bytes\n"
              "Used:      %zu bytes\n"
              "Capacity:  %zu bytes\n",
              bytes, aligned, capacity_);
      std::abort();
    } else {
      ASAN_UNPOISON_MEMORY_REGION(base_ + aligned, bytes);
      offset_ = aligned + bytes;
      return reinterpret_cast<T*>(base_ + aligned);
    }
  }

  void reset() {
    ASAN_POISON_MEMORY_REGION(base_, capacity_);
    offset_ = 0;
  }

  std::size_t save() const {
    return offset_;
  }

  void restore(std::size_t mark) {
    assert(mark <= offset_);
    ASAN_POISON_MEMORY_REGION(base_ + mark, capacity_ - mark);
    offset_ = mark;
  }

private:
  uint8_t* base_;
  std::size_t capacity_;
  std::size_t offset_ = 0;

};
