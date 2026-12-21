#pragma once
#include "tensor.hpp"


template <typename T>
void add(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
  assert(a.is_contiguous());
  assert(b.is_contiguous());
  assert(out.is_contiguous());
  assert(out.ndim_ == a.ndim_);
  assert(out.ndim_ == b.ndim_);
  assert(out.ndim_ > 0);
  for (std::size_t i = 0; i < out.ndim_; ++i) {
    assert(out.shape_[i] == a.shape_[i]);
    assert(out.shape_[i] == b.shape_[i]);
  }
  for (std::size_t i = 0; i < out.numel(); ++i) {
    out.data_[i] = a.data_[i] + b.data_[i];
  }
}


template <typename T>
void mul(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
  assert(a.is_contiguous());
  assert(b.is_contiguous());
  assert(out.is_contiguous());
  assert(out.ndim_ == a.ndim_);
  assert(out.ndim_ == b.ndim_);
  assert(out.ndim_ > 0);
  for (std::size_t i = 0; i < out.ndim_; ++i) {
    assert(out.shape_[i] == a.shape_[i]);
    assert(out.shape_[i] == b.shape_[i]);
  }
  for (std::size_t i = 0; i < out.numel(); ++i) {
    out.data_[i] = a.data_[i] * b.data_[i];
  }
}


template <typename T>
void add_bias(const Tensor<T>& x, const Tensor<T>& bias, Tensor<T>& out) {
  assert(x.is_contiguous());
  assert(bias.is_contiguous());
  assert(out.is_contiguous());
  assert(out.ndim_ == x.ndim_);
  assert(out.ndim_ > 0);
  for (std::size_t i = 0; i < out.ndim_; ++i) {
    assert(out.shape_[i] == x.shape_[i]);
  }
  assert(bias.ndim_ == 1);
  assert(bias.shape_[0] == out.shape_[out.ndim_ - 1]);
  std::size_t D = bias.shape_[0];
  for (std::size_t r = 0; r < x.numel() / D; ++r) {
    for (std::size_t d = 0; d < D; ++d) {
      out.data_[r*D + d] = x.data_[r*D + d] + bias.data_[d];
    }
  }
}


template <typename T>
void scale(const Tensor<T>& x, T scalar, Tensor<T>& out) {
  assert(x.is_contiguous());
  assert(out.is_contiguous());
  assert(out.ndim_ == x.ndim_);
  assert(out.ndim_ > 0);
  for (std::size_t i = 0; i < out.ndim_; ++i) {
    assert(out.shape_[i] == x.shape_[i]);
  }
  for (std::size_t i = 0; i < out.numel(); ++i) {
    out.data_[i] = x.data_[i] * scalar;
  }
}


template <typename T>
void relu(const Tensor<T>& x, Tensor<T>& out) {
  assert(x.is_contiguous());
  assert(out.is_contiguous());
  assert(x.ndim_ == out.ndim_);
  assert(out.ndim_ > 0);
  for (std::size_t i = 0; i < out.ndim_; ++i) {
    assert(out.shape_[i] == x.shape_[i]);
  }
  for (std::size_t i = 0; i < out.numel(); ++i) {
    out.data_[i] = x.data_[i] < 0 ? static_cast<T>(0) : x.data_[i];
  }
}


template <typename T>
void matmul(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
  assert(a.ndim_ == 2);
  assert(b.ndim_ == 2);
  assert(out.ndim_ == 2);
  std::size_t R = out.shape_[0];
  assert(R == a.shape_[0]);
  std::size_t C = out.shape_[1];
  assert(C == b.shape_[1]);
  std::size_t K = a.shape_[1];
  assert(K == b.shape_[0]);
  for (std::size_t r = 0; r < R; ++r) {
    for (std::size_t c = 0; c < C; ++c) {
      T sum = 0;
      for (std::size_t k = 0; k < K; ++k) {
        sum += a(r, k) * b(k, c);
      }
      out(r, c) = sum;
    }
  }
}


template <typename T>
void bmm(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
  std::size_t N = out.ndim_;
  assert(N == a.ndim_);
  assert(N == b.ndim_);
  assert(N == 3 || N == 4);
  for (std::size_t i = 0; i < N - 2; ++i) {
    assert(out.shape_[i] == a.shape_[i]);
    assert(out.shape_[i] == b.shape_[i]);
  }
  std::size_t R = out.shape_[N - 2];
  assert(R == a.shape_[N - 2]);
  std::size_t C = out.shape_[N - 1];
  assert(C == b.shape_[N - 1]);
  std::size_t K = a.shape_[N - 1];
  assert(K == b.shape_[N - 2]);
  if (N == 3) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t c = 0; c < C; ++c) {
          T sum = 0;
          for (std::size_t k = 0; k < K; ++k) {
            sum += a(i, r, k) * b(i, k, c);
          }
          out(i, r, c) = sum;
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        for (std::size_t r = 0; r < R; ++r) {
          for (std::size_t c = 0; c < C; ++c) {
            T sum = 0;
            for (std::size_t k = 0; k < K; ++k) {
              sum += a(i, j, r, k) * b(i, j, k, c);
            }
            out(i, j, r, c) = sum;
          }
        }
      }
    }
  }
}

