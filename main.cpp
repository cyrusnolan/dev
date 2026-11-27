#include <stdexcept>
#include <iostream>
#include <cstddef>
#include <format>
#include <utility>
#include <vector>
#include <ostream>
#include <algorithm>
#include <string>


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

  double& operator()(std::size_t row, std::size_t col) {
    return data_[row*cols_ + col];
  }

  double operator()(std::size_t row, std::size_t col) const {
    return data_[row*cols_ + col];
  }

  Matrix& operator+=(const Matrix& rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
      throw std::invalid_argument(std::format("rhs shape ({}, {}) does not match lhs shape ({}, {})", rhs.rows_, rhs.cols_, rows_, cols_));
    }
    std::size_t n = rows_ * cols_;
    for (std::size_t i = 0; i < n; ++i) {
      data_[i] += rhs.data_[i];
    }
    return *this;
  }

  Matrix& operator*=(double s) {
    for (std::size_t n = 0; n < rows_ * cols_; ++n) {
      data_[n] *= s;
    }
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


Matrix operator+(Matrix lhs, const Matrix& rhs) {
  lhs += rhs;
  return lhs;
}


Matrix operator*(const Matrix& lhs, const Matrix& rhs) {
  if (lhs.cols() != rhs.rows()) {
    throw std::invalid_argument(std::format("lhs shape ({}, {}) is not compatible with rhs shape ({}, {}) for multiplication", lhs.rows(), lhs.cols(), rhs.rows(), rhs.cols()));
  }
  Matrix result(lhs.rows(), rhs.cols());
  // result(r,c) = sum over 0..k { lhs(r,k) * rhs(k,c) }
  for (std::size_t r = 0; r < result.rows(); ++r) {
    for (std::size_t c = 0; c < result.cols(); ++c) {
      double sum = 0;
      for (std::size_t k = 0; k < lhs.cols(); ++k) {
        sum += lhs(r, k) * rhs(k, c);
      }
      result(r, c) = sum;
    }
  }

  return result;
}


Matrix operator*(double s, Matrix m) {
  m *= s;
  return m;
}


Matrix operator*(Matrix m, double s) {
  m *= s;
  return m;
}


std::ostream& operator<<(std::ostream& os, const Matrix& m) {
  if (m.rows() == 0 || m.cols() == 0) {
    return os << "[]";
  }

  std::vector<std::string> cells;
  cells.reserve(m.rows() * m.cols());
  std::size_t width = 0;
  for (std::size_t r = 0; r < m.rows(); ++r) {
    for (std::size_t c = 0; c < m.cols(); ++c) {
      cells.push_back(std::format("{:.6g}", m(r, c)));
      width = std::max(width, cells.back().size());
    }
  }

  os << "[";
  for (std::size_t r = 0; r < m.rows(); ++r) {
    if (r > 0) {
      os << "\n ";
    }
    os << "[";
    for (std::size_t c = 0; c < m.cols(); ++c) {
      if (c > 0) {
        os << " ";
      }
      os << std::format("{:>{}}", cells[r*m.cols() + c], width);
    }
    os << "]";
  }
  return os << "]";
}


int main()
{
  Matrix a(2, 2);
  a(0, 0) = 1;
  a(0, 1) = 2;
  a(1, 0) = 3;
  a(1, 1) = 4;
  std::cout << a << "\n\n";

  Matrix b(2, 2);
  b(0, 0) = 5;
  b(0, 1) = 6;
  b(1, 0) = 7;
  b(1, 1) = 8;
  std::cout << b << "\n\n";

  std::cout << a * b << "\n\n";
  std::cout << b * a << "\n\n";
  std::cout << a + a << "\n\n";
  std::cout << 2 * a << "\n\n";
  std::cout << a * 2 << "\n\n";

  try {
    std::cout << Matrix(2, 3) * Matrix(2, 3) << "\n\n";
  } catch (const std::invalid_argument& e) {
    std::cout << e.what() << "\n";
  }

  return 0;
}

