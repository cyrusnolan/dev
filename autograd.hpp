#pragma once
#include "arena.hpp"
#include "tensor.hpp"
#include "ops.hpp"
#include <initializer_list>


enum class Op {
  Add,
  Mul,
  Sum,
  MatMul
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
      }
    }
  }
};

