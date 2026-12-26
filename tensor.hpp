#pragma once
#include "arena.hpp"
#include <cassert>
#include <cstddef>
#include <initializer_list>


template <typename T>
struct Tensor {
  T* data_ = nullptr;
  std::size_t ndim_ = 0;
  std::size_t shape_[4] = {};

  /*

    stride[d] is the number of elements to jump in data_[] when the index in dimension d increases by 1
    
    For example, consider an contiguous row-major tensor with three dimensions and shape (2, 3, 4). When the first two dimensions are fixed, the elements in the third dimension are neighbors in data_, so stride[2] = 1. Elements in the second dimension are separated in the flat array by a sweep through the thrid dimension, so stride[1] = 4. Elements in the first dimension are separated in the flat array by a sweep through the second dimension, so stride[0] = 4 * 3 = 12.

    For a contiguous row-major tensor with n dimensions:
    
      stride[n - 1] = 1
      stride[i] = stride[i + 1] * shape[i + 1]

  */
  std::size_t stride_[4] = {};

  std::size_t numel() const {
    std::size_t n;
    if (ndim_ == 0) {
      n = 0;
    } else {
      n = 1;
      for (std::size_t i = 0; i < ndim_; ++i) {
        n *= shape_[i];
      }
    }
    return n;
  }

  bool is_contiguous() const {
    std::size_t expected = 1;
    for (std::size_t i = ndim_; i-- > 0;) {
      if (shape_[i] > 1 && stride_[i] != expected) {
        return false;
      }
      expected *= shape_[i];
    }
    return true;
  }

  const T& operator()(std::size_t i) const {
    assert(ndim_ == 1);
    assert(i < shape_[0]);
    return data_[i * stride_[0]];
  }

  const T& operator()(std::size_t i, std::size_t j) const {
    assert(ndim_ == 2);
    assert(i < shape_[0] && j < shape_[1]);
    return data_[i*stride_[0] + j*stride_[1]];
  }

  const T& operator()(std::size_t i, std::size_t j, std::size_t k) const {
    assert(ndim_ == 3);
    assert(i < shape_[0] && j < shape_[1] && k < shape_[2]);
    return data_[i*stride_[0] + j*stride_[1] + k*stride_[2]];
  }
  
  const T& operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const {
    assert(ndim_ == 4);
    assert(i < shape_[0] && j < shape_[1] && k < shape_[2] && l < shape_[3]);
    return data_[i*stride_[0] + j*stride_[1] + k*stride_[2] + l*stride_[3]];
  }

  T& operator()(std::size_t i) {
    assert(ndim_ == 1);
    assert(i < shape_[0]);
    return data_[i * stride_[0]];
  }

  T& operator()(std::size_t i, std::size_t j) {
    assert(ndim_ == 2);
    assert(i < shape_[0] && j < shape_[1]);
    return data_[i*stride_[0] + j*stride_[1]];
  }

  T& operator()(std::size_t i, std::size_t j, std::size_t k) {
    assert(ndim_ == 3);
    assert(i < shape_[0] && j < shape_[1] && k < shape_[2]);
    return data_[i*stride_[0] + j*stride_[1] + k*stride_[2]];
  }
  
  T& operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
    assert(ndim_ == 4);
    assert(i < shape_[0] && j < shape_[1] && k < shape_[2] && l < shape_[3]);
    return data_[i*stride_[0] + j*stride_[1] + k*stride_[2] + l*stride_[3]];
  }

  Tensor<T> transpose(std::size_t dim_a, std::size_t dim_b) const {
    assert(dim_a < ndim_ && dim_b < ndim_);
    Tensor<T> transposed = *this;
    transposed.shape_[dim_a] = this->shape_[dim_b];
    transposed.stride_[dim_a] = this->stride_[dim_b];
    transposed.shape_[dim_b] = this->shape_[dim_a];
    transposed.stride_[dim_b] = this->stride_[dim_a];
    return transposed;
  }

  Tensor<T> reshape(std::initializer_list<std::size_t> dims) const {
    assert(this->is_contiguous());
    Tensor<T> tensor;
    tensor.ndim_ = dims.size();
    assert(tensor.ndim_ > 0 && tensor.ndim_ <= 4);
    for (std::size_t i = 0; i < tensor.ndim_; ++i) {
      tensor.shape_[i] = dims.begin()[i];
      assert(tensor.shape_[i] > 0);
    }
    assert(tensor.numel() == this->numel());
    tensor.stride_[tensor.ndim_ - 1] = 1;
    for (std::size_t i = tensor.ndim_ - 1; i > 0; --i) {
      tensor.stride_[i - 1] = tensor.stride_[i] * tensor.shape_[i];
    }
    tensor.data_ = this->data_;
    return tensor;
  }
};


template <typename T>
Tensor<T> make_tensor(Arena& arena, const std::size_t* dims, std::size_t ndim) {
  Tensor<T> tensor;
  tensor.ndim_ = ndim;
  assert(tensor.ndim_ > 0 && tensor.ndim_ <= 4);
  for (std::size_t i = 0; i < tensor.ndim_; ++i) {
    tensor.shape_[i] = dims[i];
    assert(tensor.shape_[i] > 0);
  }
  tensor.stride_[tensor.ndim_ - 1] = 1;
  for (std::size_t i = tensor.ndim_ - 1; i > 0; --i) {
    tensor.stride_[i - 1] = tensor.stride_[i] * tensor.shape_[i];
  }
  tensor.data_ = arena.alloc<T>(tensor.numel());
  assert(tensor.data_ != nullptr);
  return tensor;
}

template <typename T>
Tensor<T> make_tensor(Arena& arena, std::initializer_list<std::size_t> dims) {
  return make_tensor<T>(arena, dims.begin(), dims.size());
}


template <typename T>
Tensor<T> zeros(Arena& arena, const std::size_t* dims, std::size_t ndim) {
  Tensor<T> tensor = make_tensor<T>(arena, dims, ndim);
  for (std::size_t i = 0; i < tensor.numel(); ++i) {
    tensor.data_[i] = static_cast<T>(0);
  }
  return tensor;
}


template <typename T>
Tensor<T> zeros(Arena& arena, std::initializer_list<std::size_t> dims) {
  return zeros<T>(arena, dims.begin(), dims.size());
}

