#include <stdexcept>
#include <iostream>
#include <cstddef>
#include <format>


class Matrix {
public:
  Matrix(std::size_t rows, std::size_t cols) : rows_{rows}, cols_{cols}, data_{new double[rows * cols]()} {}
  ~Matrix() { delete[] data_; }

  std::size_t rows() const {
    return rows_;
  }

  std::size_t cols() const {
    return cols_;
  }

  double& at(std::size_t r, std::size_t c) {
    return *at_impl(r, c);
  }

  double at(std::size_t r, std::size_t c) const {
    return *at_impl(r, c);
  }

private:
  std::size_t rows_;
  std::size_t cols_;
  double* data_;

  double* at_impl(std::size_t r, std::size_t c) const { 
    if (r >= rows_ || c >= cols_) {
      throw std::out_of_range(std::format("Index ({}, {}) out of range for {}x{} matrix", r, c, rows_, cols_));
    }
    return data_ + (r*cols_ + c);
  }
};


void print(const Matrix& m){
  for (std::size_t r = 0; r < m.rows(); ++r) {
    std::cout << "[";
    for (std::size_t c = 0; c < m.cols(); ++c) {
      std::cout << m.at(r, c) << " ";
    }
    std::cout << "]\n";
  }
}


int main()
{
  Matrix m(2, 3);
  print(m);
  try {
    m.at(2, 0) = 1.0;
  } catch (const std::out_of_range& e) {
    std::cout << "caught: " << e.what() << '\n';
  }

  const Matrix& cm = m;
  print(cm);
  try{
    double a = cm.at(0,3);
    std::cout << a;
  } catch (const std::out_of_range& e) {
    std::cout << "caught: " << e.what() << '\n';
  }

  return 0;
}

