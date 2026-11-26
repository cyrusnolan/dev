#include <stdexcept>
#include <iostream>
#include <cstddef>
#include <format>
#include <utility>


class Matrix {
public:
  Matrix(std::size_t rows, std::size_t cols) : rows_{rows}, cols_{cols}, data_{new double[rows * cols]()} {}
  ~Matrix() { delete[] data_; }

  Matrix(const Matrix& other) : rows_{other.rows_}, cols_{other.cols_}, data_{new double[other.rows_ * other.cols_]} {
    std::cout << "Copy construct\n";
    for (std::size_t i = 0; i < rows_ * cols_; ++i) {
      data_[i] = other.data_[i];
    }
  }

  Matrix& operator=(const Matrix& other) {
    std::cout << "Copy assign\n";
    std::size_t n = other.rows_ * other.cols_;
    double* data = new double[n];
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = other.data_[i];
    }
    delete[] data_;
    rows_ = other.rows_;
    cols_ = other.cols_;
    data_ = data;
    return *this;
  }

  Matrix(Matrix&& other) noexcept : rows_{other.rows_}, cols_{other.cols_}, data_{other.data_} {
    std::cout << "Move construct\n";
    other.rows_ = 0;
    other.cols_ = 0;
    other.data_ = nullptr;
  }

  Matrix& operator=(Matrix&& other) noexcept {
    std::cout << "Move assign\n";
    if (this == &other) {
      return *this;
    }
    delete[] data_;
    rows_ = other.rows_;
    cols_ = other.cols_;
    data_ = other.data_;
    other.rows_ = 0;
    other.cols_ = 0;
    other.data_ = nullptr;
    return *this;
  }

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
  Matrix a(2, 2);
  Matrix b(3, 3);
  a.at(0, 0) = 1;
  b.at(2, 2) = 2;
  Matrix c = a; // Copy constructor
  Matrix d = std::move(a); // Move constructor
  b = c; // Copy assignment
  b = Matrix(1, 1); // Move assignment

  std::cout << "a.rows(): " << a.rows() << "\n"; // 0
  print(a); // prints nothing
  a = std::move(a); // should work

  print(b);
  c = std::move(c);
  print(c);

  return 0;
}

