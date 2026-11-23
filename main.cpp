#include <vector>
#include <stdexcept>
#include <iostream>

struct Model {
  double w{0.0};
  double b{0.0};
};

double predict(const Model& model, double x)
{
  return model.w*x + model.b;
}

std::vector<double> error(const Model& model, const std::vector<double>& xs, const std::vector<double>& ys)
{
  if (xs.size() != ys.size())
  {
    throw std::invalid_argument("Arrays must have the same size");
  }

  size_t n = xs.size();
  std::vector<double> error(n);
  for (size_t i = 0; i < n; ++i)
  {
    error[i] = predict(model, xs[i]) - ys[i];
  }

  return error;
}

double loss(const Model& model, const std::vector<double>& xs, const std::vector<double>& ys)
{
  std::vector<double> e = error(model, xs, ys);
  double e2_sum{0.0};
  for (size_t i = 0; i < e.size(); ++i)
  {
    e2_sum += e[i] * e[i];
  }
  return e2_sum / e.size();
}

void update(Model& model, const std::vector<double>& xs, const std::vector<double>& ys, double rate)
{
  std::vector<double> e = error(model, xs, ys);
  double e_sum{0.0};
  double ex_sum{0.0};
  for (size_t i = 0; i < e.size(); ++i)
  {
    e_sum += e[i];
    ex_sum += e[i] * xs[i];
  }

  double dw = 2 * ex_sum / e.size();
  double db = 2 * e_sum / e.size();

  model.w -= rate * dw;
  model.b -= rate * db;
}

int main()
{
  std::vector<double> xs{-2.0, -1.0, 0.0, 1.0, 2.0};
  std::vector<double> ys{-7.0, -4.0, -1.0, 2.0, 5.0};
  double lr = 0.1;
  Model model;
  for (size_t i = 0; i < 200; ++i)
  {
    if (i % 20 == 0)
    {
      std::cout << "Loss: " << loss(model, xs, ys) << "\n";
    }
    update(model, xs, ys, lr);
  }

  return 0;
}

