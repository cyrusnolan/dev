#include <stdexcept>
#include <iostream>
#include <cstddef>
#include <format>
#include <utility>
#include <vector>


class Matrix {
public:
  Matrix(std::size_t rows, std::size_t cols) : rows_{rows}, cols_{cols}, data_(rows * cols) {}
  ~Matrix() = default;
  Matrix(const Matrix&) = default;
  Matrix& operator=(const Matrix&) = default;

  Matrix(Matrix&& other) noexcept : rows_{std::exchange(other.rows_, 0)}, cols_{std::exchange(other.cols_, 0)}, data_{std::exchange(other.data_, {})} {}

  Matrix& operator=(Matrix&& other) noexcept {
    rows_ = std::exchange(other.rows_, 0);
    cols_ = std::exchange(other.cols_, 0);
    data_ = std::exchange(other.data_, {});
    return *this;
  }

  std::size_t rows() const {
    return rows_;
  }

  std::size_t cols() const {
    return cols_;
  }

  double& at(std::size_t r, std::size_t c) {
    return data_[flat_index(r, c)];
  }

  double at(std::size_t r, std::size_t c) const {
    return data_[flat_index(r, c)];
  }

private:
  std::size_t rows_;
  std::size_t cols_;
  std::vector<double> data_;

  std::size_t flat_index(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) {
      throw std::out_of_range(std::format("Index ({}, {}) out of range for {}x{} matrix", r, c, rows_, cols_));
    }
    return r*cols_ + c;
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
  Matrix c = a;
  Matrix d = std::move(a); // Move constructor
  b = c;
  b = Matrix(1, 1); // Move assignment

  std::cout << "a.rows(): " << a.rows() << "\n"; // 0
  print(a); // prints nothing
  a = std::move(a); // should work

  print(b);
  c = std::move(c);
  print(c);

  return 0;
}

