#pragma once
#include "tensor.hpp"
#include <cmath>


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
void matmul_add(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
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
      out(r, c) += sum;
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


template <typename T>
void bmm_add(const Tensor<T>& a, const Tensor<T>& b, Tensor<T>& out) {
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
          out(i, r, c) += sum;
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
            out(i, j, r, c) += sum;
          }
        }
      }
    }
  }
}


template <typename T>
void softmax(const Tensor<T>& x, Tensor<T>& out) {
  /*
   * For an array z[D]:
   *
   *    S = Σ_{j = 1..D} exp(z_j - max(z))
   *
   * Then:
   *
   *                 exp(z_i - max(z))
   * softmax(z)_i = -------------------   for i = 1..D
   *                         S
   */
  assert(x.is_contiguous());
  assert(out.is_contiguous());
  std::size_t N = out.ndim_;
  assert(N == x.ndim_);
  assert(N > 0);
  for (std::size_t i = 0; i < N; ++i) {
    assert(out.shape_[i] == x.shape_[i]);
  }
  std::size_t D = out.shape_[N - 1];
  for (std::size_t r = 0; r < x.numel() / D; ++r) {
    T row_max = x.data_[r * D];
    for (std::size_t d = 1; d < D; ++d) {
      if (x.data_[r*D + d] > row_max) {
        row_max = x.data_[r*D + d];
      }
    }
    T sum = static_cast<T>(0);
    for (std::size_t d = 0; d < D; ++d) {
      std::size_t i = r*D + d;
      out.data_[i] = std::exp(x.data_[i] - row_max);
      sum += out.data_[i];
    }
    for (std::size_t d = 0; d < D; ++d) {
      out.data_[r*D + d] /= sum;
    }
  }
}


template <typename T>
void layernorm(const Tensor<T>& x, const Tensor<T>& gain, const Tensor<T>& bias, T eps, Tensor<T>& out) {
  /*
   * For an array z[D]:
   *
   *                   z_i - mean(z) 
   * layernorm(z)_i = --------------- * gain_i + bias_i   for i = 1..D
   *                       σ(z)
   */
  assert(x.is_contiguous());
  assert(gain.is_contiguous());
  assert(bias.is_contiguous());
  assert(out.is_contiguous());
  std::size_t N = out.ndim_;
  assert(N == x.ndim_);
  assert(N > 0);
  for (std::size_t i = 0; i < N; ++i) {
    assert(out.shape_[i] == x.shape_[i]);
  }
  assert(gain.ndim_ == 1);
  assert(gain.shape_[0] == out.shape_[N - 1]);
  assert(bias.ndim_ == 1);
  assert(bias.shape_[0] == out.shape_[N - 1]);
  std::size_t D = out.shape_[N - 1];
  for (std::size_t r = 0; r < x.numel() / D; ++r) {
    T sum = 0;
    for (std::size_t d = 0; d < D; ++d) {
      sum += x.data_[r*D + d];
    }
    T mean = sum / D;
    T sum_square_error = 0;
    for (std::size_t d = 0; d < D; ++d) {
      T error = x.data_[r*D + d] - mean;
      sum_square_error += error * error;
    }
    T sigma = std::sqrt(sum_square_error/D + eps);
    for (std::size_t d = 0; d < D; ++d) {
      std::size_t i = r*D + d;
      out.data_[i] = (x.data_[i] - mean)/sigma*gain.data_[d] + bias.data_[d];
    }
  }
}


template <typename T>
T cross_entropy(const Tensor<T>& logits, const Tensor<int32_t>& targets) {
  /*
   * For an array z[D], define:
   *
   *    S = Σ_{j=1..D} exp(z_j - max(z))
   *
   * Then:
   *            
   *    loss(z) = ln(S) - (z_t - max(z))   for t in {1..D}
   *
   * cross_entropy evaluates the loss for each row, then returns the mean over all the rows.
   */
  assert(logits.ndim_ == 2);
  assert(targets.ndim_ == 1);
  std::size_t R = logits.shape_[0];
  std::size_t C = logits.shape_[1];
  assert(R > 0 && C > 0);
  assert(targets.shape_[0] == R);
  T loss = 0;
  for (std::size_t r = 0; r < R; ++r) {
    int32_t target = targets(r);
    if (target < 0 || static_cast<std::size_t>(target) >= C) {
      fprintf(stderr, "Target %d in row %zu is out of range for %zu classes\n", target, r, C);
      std::abort();
    }
    T max = logits(r, 0);
    for (std::size_t c = 1; c < C; ++c) {
      if (logits(r, c) > max) {
        max = logits(r, c);
      }
    }
    T sum = 0;
    for (std::size_t c = 0; c < C; ++c) {
      sum += std::exp(logits(r, c) - max);
    }
    loss += std::log(sum) - (logits(r, targets(r)) - max);
  }
  loss /= R;
  return loss;
}


template <typename T>
void copy(const Tensor<T>& x, Tensor<T>& out) {
  std::size_t N = x.ndim_;
  assert(N == out.ndim_);
  assert(N > 0 && N <= 4);
  for (std::size_t i = 0; i < N; ++i) {
    assert(x.shape_[i] == out.shape_[i]);
  }
  if (N == 1) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      out(i) = x(i);
    } 
  } else if (N == 2) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        out(i, j) = x(i, j); 
      }
    }
  } else if (N == 3) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        for (std::size_t k = 0; k < out.shape_[2]; ++k) {
          out(i, j, k) = x(i, j, k);
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        for (std::size_t k = 0; k < out.shape_[2]; ++k) {
          for (std::size_t l = 0; l < out.shape_[3]; ++l) {
            out(i, j, k, l) = x(i, j, k, l);
          }
        }
      }
    }
  }
}


template <typename T>
void copy_add(const Tensor<T>& x, Tensor<T>& out) {
  std::size_t N = x.ndim_;
  assert(N == out.ndim_);
  assert(N > 0 && N <= 4);
  for (std::size_t i = 0; i < N; ++i) {
    assert(x.shape_[i] == out.shape_[i]);
  }
  if (N == 1) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      out(i) += x(i);
    } 
  } else if (N == 2) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        out(i, j) += x(i, j); 
      }
    }
  } else if (N == 3) {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        for (std::size_t k = 0; k < out.shape_[2]; ++k) {
          out(i, j, k) += x(i, j, k);
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < out.shape_[0]; ++i) {
      for (std::size_t j = 0; j < out.shape_[1]; ++j) {
        for (std::size_t k = 0; k < out.shape_[2]; ++k) {
          for (std::size_t l = 0; l < out.shape_[3]; ++l) {
            out(i, j, k, l) += x(i, j, k, l);
          }
        }
      }
    }
  }
}


template <typename T>
void sum(const Tensor<T>& x, Tensor<T>& out) {
  assert(x.is_contiguous());
  assert(x.numel() > 0);
  assert(out.ndim_ == 1);
  assert(out.shape_[0] == 1);
  T sum = 0;
  for (std::size_t i = 0; i < x.numel(); ++i) {
    sum += x.data_[i];
  }
  out.data_[0] = sum;
}

