#pragma once
#include "tensor.hpp"
#include "autograd.hpp"
#include <random>


template <typename T>
void random_normal(Tensor<T>& tensor, T std, std::mt19937& rng) {
  std::normal_distribution<T> dist(0.0, std);
  for (std::size_t i = 0; i < tensor.numel(); ++i) {
    tensor.data_[i] = dist(rng);
  }
}


template <typename T>
void zero_grad(Variable<T>** variables, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < variables[i]->grad.numel(); ++j) {
      variables[i]->grad.data_[j] = 0;
    }
  }
}


template <typename T>
void sgd_step(Variable<T>** variables, std::size_t count, double learning_rate) {
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < variables[i]->value.numel(); ++j) {
      variables[i]->value.data_[j] -= variables[i]->grad.data_[j] * learning_rate;
    }
  }
}

