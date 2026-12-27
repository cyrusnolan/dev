#pragma once
#include "arena.hpp"
#include "tensor.hpp"
#include "ops.hpp"
#include <initializer_list>


enum class Op {
  Add,
  Mul,
  Sum,
  MatMul,
  BatchMatMul,
  Relu,
  Bias,
  Scale,
  Copy,
  Softmax,
  CrossEntropy,
  Layernorm
};


template <typename T>
struct Variable {
  Tensor<T> value;
  Tensor<T> grad;
};


template <typename T>
Variable<T>* make_variable(Arena& arena, const std::size_t* dims, std::size_t ndim) {
  Variable<T>* variable = arena.alloc<Variable<T>>(1);
  assert(variable != nullptr);
  *variable = Variable<T>{};
  variable->value = make_tensor<T>(arena, dims, ndim);
  variable->grad = zeros<T>(arena, dims, ndim);
  return variable;
}


template <typename T>
Variable<T>* make_variable(Arena& arena, std::initializer_list<std::size_t> dims) {
  return make_variable<T>(arena, dims.begin(), dims.size());
}


template <typename T>
struct Entry {
  Op op;
  Variable<T>* a;
  Variable<T>* b;
  Variable<T>* out;
  T scalar = 1;
  const Tensor<int32_t>* targets = nullptr;
  Variable<T>* c = nullptr;
};


template <typename T>
struct Tape {
  Arena& arena_;
  std::size_t capacity_;
  std::size_t index_ = 0;
  Entry<T>* entry_;

  Tape(Arena& arena, std::size_t capacity) : arena_{arena}, capacity_{capacity} {
    entry_ = arena_.alloc<Entry<T>>(capacity_);
    assert(entry_ != nullptr);
  }

  void reset() {
    arena_.reset();
    entry_ = arena_.alloc<Entry<T>>(capacity_);
    assert(entry_ != nullptr);
    index_ = 0;
  }

  Variable<T>* add(Variable<T>* a, Variable<T>* b) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::add(a->value, b->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Add, a, b, out};
    return out;
  }

  Variable<T>* mul(Variable<T>* a, Variable<T>* b) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::mul(a->value, b->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Mul, a, b, out};
    return out;
  }

  Variable<T>* sum(Variable<T>* a) {
    Variable<T>* out = make_variable<T>(arena_, {1});
    ::sum(a->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Sum, a, nullptr, out};
    return out;
  }

  Variable<T>* matmul(Variable<T>* a, Variable<T>* b) {
    assert(a->value.ndim_ == 2);
    assert(b->value.ndim_ == 2);
    Variable<T>* out = make_variable<T>(arena_, {a->value.shape_[0], b->value.shape_[1]});
    ::matmul(a->value, b->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::MatMul, a, b, out};
    return out;
  }

  Variable<T>* relu(Variable<T>* a) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::relu(a->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Relu, a, nullptr, out};
    return out;
  }

  Variable<T>* add_bias(Variable<T>* a, Variable<T>* bias) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::add_bias(a->value, bias->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Bias, a, bias, out};
    return out;
  }

  Variable<T>* scale(Variable<T>* a, T scalar) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::scale(a->value, scalar, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Scale, a, nullptr, out, scalar};
    return out;
  }

  Variable<T>* reshape(Variable<T>* a, std::initializer_list<std::size_t> dims) {
    Variable<T>* out = arena_.alloc<Variable<T>>(1);
    assert(out != nullptr);
    out->value = a->value.reshape(dims);
    out->grad = a->grad.reshape(dims);
    return out;
  }

  Variable<T>* transpose(Variable<T>* a, std::size_t dim_a, std::size_t dim_b) {
    Variable<T>* out = arena_.alloc<Variable<T>>(1);
    assert(out != nullptr);
    out->value = a->value.transpose(dim_a, dim_b);
    out->grad = a->grad.transpose(dim_a, dim_b);
    return out;
  }

  Variable<T>* bmm(Variable<T>* a, Variable<T>* b) {
    std::size_t N = a->value.ndim_;
    assert(N > 0 && N <= 4);
    std::size_t dims[4];
    for (std::size_t i = 0; i < N; ++i) {
      dims[i] = a->value.shape_[i];
    }
    dims[N - 1] = b->value.shape_[N - 1];
    Variable<T>* out = make_variable<T>(arena_, dims, N);
    ::bmm(a->value, b->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::BatchMatMul, a, b, out};
    return out;
  }

  Variable<T>* copy(Variable<T>* a) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::copy(a->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Copy, a, nullptr, out};
    return out;
  }

  Variable<T>* softmax(Variable<T>* a) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::softmax(a->value, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Softmax, a, nullptr, out};
    return out;
  }

  Variable<T>* cross_entropy(Variable<T>* a, const Tensor<int32_t>* targets) {
    Variable<T>* out = make_variable<T>(arena_, {1});
    out->value(0) = ::cross_entropy(a->value, *targets);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::CrossEntropy, a, nullptr, out, 1, targets};
    return out;
  }

  Variable<T>* layernorm(Variable<T>* a, Variable<T>* gain, Variable<T>* bias, T eps) {
    Variable<T>* out = make_variable<T>(arena_, a->value.shape_, a->value.ndim_);
    ::layernorm(a->value, gain->value, bias->value, eps, out->value);
    assert(index_ < capacity_);
    entry_[index_++] = Entry<T>{Op::Layernorm, a, gain, out, eps, nullptr, bias};
    return out;
  }

  void backward(Variable<T>* loss) {
    assert(loss->value.numel() == 1);
    loss->grad.data_[0] = 1;
    for (std::size_t i = index_; i-- > 0; ) {
      Variable<T>* a = entry_[i].a;
      Variable<T>* b = entry_[i].b;
      Variable<T>* out = entry_[i].out;
      switch(entry_[i].op) {
        case Op::Add:
          for (std::size_t j = 0; j < a->value.numel(); ++j) {
            a->grad.data_[j] += out->grad.data_[j];
            b->grad.data_[j] += out->grad.data_[j];
          }
          break;
        case Op::Mul:
          for (std::size_t j = 0; j < a->value.numel(); ++j) {
            a->grad.data_[j] += out->grad.data_[j] * b->value.data_[j];
            b->grad.data_[j] += out->grad.data_[j] * a->value.data_[j];
          }
          break;
        case Op::Sum:
          for (std::size_t j = 0; j < a->value.numel(); ++j) {
            a->grad.data_[j] += out->grad.data_[0];
          }
          break;
        case Op::MatMul:
          matmul_add(out->grad, b->value.transpose(0, 1), a->grad);
          matmul_add(a->value.transpose(0, 1), out->grad, b->grad);
          break;
        case Op::BatchMatMul: {
          std::size_t N = a->value.ndim_;
          bmm_add(out->grad, b->value.transpose(N - 2, N - 1), a->grad);
          bmm_add(a->value.transpose(N - 2, N - 1), out->grad, b->grad);
          break;
        }
        case Op::Relu:
          for (std::size_t j = 0; j < a->value.numel(); ++j) {
            if (a->value.data_[j] > 0) {
              a->grad.data_[j] += out->grad.data_[j];
            }
          }
          break;
        case Op::Bias: {
          std::size_t D = b->grad.shape_[0];
          for (std::size_t r = 0; r < a->grad.numel() / D; ++r) {
            for (std::size_t d = 0; d < D; ++d) {
              T out_grad = out->grad.data_[r*D + d];
              a->grad.data_[r*D + d] += out_grad;
              b->grad.data_[d] += out_grad;
            }
          }
          break;
        }
        case Op::Scale:
          for (std::size_t j = 0; j < a->grad.numel(); ++j) {
            a->grad.data_[j] += out->grad.data_[j] * entry_[i].scalar;
          }
          break;
        case Op::Copy:
          copy_add(out->grad, a->grad);
          break;
        case Op::Softmax: {
          std::size_t D = a->value.shape_[a->value.ndim_ - 1];
          for (std::size_t r = 0; r < a->value.numel() / D; ++r) {
            T dot = 0;
            for (std::size_t d = 0; d < D; ++d) {
              std::size_t index = r*D + d;
              dot += out->grad.data_[index] * out->value.data_[index];
            }
            for (std::size_t d = 0; d < D; ++d) {
              std::size_t index = r*D + d;
              a->grad.data_[index] += out->value.data_[index] * (out->grad.data_[index] - dot);
            }
          }
          break;
        }
        case Op::CrossEntropy: {
          Tensor<T> p = make_tensor<T>(arena_, a->value.shape_, a->value.ndim_);
          ::softmax(a->value, p);
          T scale = out->grad(0) / a->value.shape_[0];
          for (std::size_t r = 0; r < a->grad.shape_[0]; ++r) {
            std::size_t target = (*entry_[i].targets)(r);
            for (std::size_t c = 0; c < a->grad.shape_[1]; ++c) {
              if (c == target) {
                a->grad(r, c) += scale * (p(r, c) - 1);
              } else {
                a->grad(r, c) += scale * p(r, c);
              }
            }
          }
          break;
        }
        case Op::Layernorm: {
          std::size_t D = a->grad.shape_[a->grad.ndim_ - 1];
          for (std::size_t r = 0; r < a->value.numel() / D; ++r) {
            T sum = 0;
            for (std::size_t d = 0; d < D; ++d) {
              sum += a->value.data_[r*D + d];
            }
            T mean = sum / D;
            T sum_square_error = 0;
            for (std::size_t d = 0; d < D; ++d) {
              T error = a->value.data_[r*D + d] - mean;
              sum_square_error += error * error;
            }
            T sigma = std::sqrt(sum_square_error/D + entry_[i].scalar);
            T mean_h = 0;
            T mean_hy = 0;
            for (std::size_t d = 0; d < D; ++d) {
              T y = (a->value.data_[r*D + d] - mean) / sigma;
              T h = out->grad.data_[r*D + d] * b->value.data_[d];
              b->grad.data_[d] += out->grad.data_[r*D + d] * y;
              entry_[i].c->grad.data_[d] += out->grad.data_[r*D + d];
              mean_h += h;
              mean_hy += h * y;
            }
            mean_h /= D;
            mean_hy /= D;
            for (std::size_t d = 0; d < D; ++d) {
              T y = (a->value.data_[r*D + d] - mean) / sigma;
              T h = out->grad.data_[r*D + d] * b->value.data_[d];
              a->grad.data_[r*D + d] += (h - mean_h - y*mean_hy) / sigma;
            }
          }
          break;
        }
      }
    }
  }
};

