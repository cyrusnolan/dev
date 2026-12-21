#pragma once
#include <initializer_list>
#include <cstring>


template <typename T>
void set_slice(T& data, std::initializer_list<T> vals) {
  std::memcpy(&data, vals.begin(), vals.size() * sizeof(T));
}

