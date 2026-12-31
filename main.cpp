#include "arena.hpp"
#include "tensor.hpp"
#include "autograd.hpp"
#include "tests/test_util.hpp"
#include <random>
#include "nn.hpp"


template <typename T>
Variable<T>* xor_forward(Tape<T>& tape, Variable<T>* x, Variable<T>** params) {
  Variable<T>* layer1 = tape.relu(tape.add_bias(tape.matmul(x, params[0]), params[1]));
  return tape.add_bias(tape.matmul(layer1, params[2]), params[3]);
}


int main()
{
  std::mt19937 rng(42);
  Arena warena{1 << 16};
  Arena tarena{1 << 16};
  Tape<float> tape(tarena, 8);

  Variable<float>* x = make_variable<float>(warena, {4, 2});
  set_slice<float>(x->value(0, 0), {0, 0, 0, 1, 1, 0, 1, 1});
  Tensor<int32_t> targets = make_tensor<int32_t>(warena, {4});
  set_slice<int32_t>(targets(0), {0, 1, 1, 0});
  Variable<float>* w1 = make_variable<float>(warena, {2, 16});
  Variable<float>* b1 = make_variable<float>(warena, {16});
  Variable<float>* w2 = make_variable<float>(warena, {16, 2});
  Variable<float>* b2 = make_variable<float>(warena, {2});
  random_normal<float>(w1->value, 1 / std::sqrt(2), rng);
  random_normal<float>(w2->value, 1 / std::sqrt(16), rng);
  for (std::size_t i = 0; i < b1->value.numel(); ++i) {
    b1->value.data_[i] = 0;
  }
  for (std::size_t i = 0; i < b2->value.numel(); ++i) {
    b2->value.data_[i] = 0;
  }
  Variable<float>* params[] = {w1, b1, w2, b2};
  double learning_rate = 0.1;
  for (std::size_t i = 0; i < 1000; ++i) {
    tape.reset();
    zero_grad(params, 4);
    Variable<float>* loss = tape.cross_entropy(xor_forward(tape, x, params), &targets);
    tape.backward(loss);
    sgd_step(params, 4, learning_rate);
    if (i % 100 == 0) {
      std::printf("Step: %zu   Loss: %f\n", i, loss->value.data_[0]);
    }
  }
  tape.reset();
  Variable<float>* layer2 = xor_forward(tape, x, params);
  for (std::size_t r = 0; r < 4; ++r) {
    int prediction = layer2->value(r, 1) > layer2->value(r, 0);
    std::printf("%.0f XOR %.0f = %d\n", x->value(r, 0), x->value(r, 1), prediction);
  }

  return 0;
}

