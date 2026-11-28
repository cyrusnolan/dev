#pragma once
#include <cstddef>
#include <vector>
#include <utility>
#include <ostream>
#include <initializer_list>
#include <concepts>
#include <stdexcept>
#include <format>
#include <string>
#include <algorithm>
#include <type_traits>


template <std::floating_point T>
class Matrix {
public:
  Matrix(std::size_t rows, std::size_t cols) : rows_{rows}, cols_{cols}, data_(rows * cols) {}
  Matrix(std::size_t rows, std::size_t cols, std::initializer_list<T> values) :
    rows_{rows}, cols_{cols}, data_{values} {
      if (data_.size() != rows_ * cols_) {
        throw std::invalid_argument(std::format("Cannot initialize matrix of shape ({}, {}) from {} values", rows_, cols_, data_.size()));
      }
    }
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

  bool operator==(const Matrix&) const = default;

  T& operator()(std::size_t row, std::size_t col) {
    return data_[row*cols_ + col];
  }
  T operator()(std::size_t row, std::size_t col) const {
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

  Matrix& operator*=(T s) {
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

  T& at(std::size_t r, std::size_t c) {
    return data_[flat_index(r, c)];
  }
  T at(std::size_t r, std::size_t c) const {
    return data_[flat_index(r, c)];
  }

private:
  std::size_t rows_;
  std::size_t cols_;
  std::vector<T> data_;

  std::size_t flat_index(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) {
      throw std::out_of_range(std::format("Index ({}, {}) out of range for {}x{} matrix", r, c, rows_, cols_));
    }
    return r*cols_ + c;
  }
};


template <std::floating_point T>
Matrix<T> operator+(Matrix<T> lhs, const Matrix<T>& rhs) {
  lhs += rhs;
  return lhs;
}


template <std::floating_point T>
Matrix<T> operator*(const Matrix<T>& lhs, const Matrix<T>& rhs) {
  if (lhs.cols() != rhs.rows()) {
    throw std::invalid_argument(std::format("lhs shape ({}, {}) is not compatible with rhs shape ({}, {}) for multiplication", lhs.rows(), lhs.cols(), rhs.rows(), rhs.cols()));
  }
  Matrix<T> result(lhs.rows(), rhs.cols());
  // result(r,c) = sum over 0...k { lhs(r,k) * rhs(k,c) }
  for (std::size_t r = 0; r < result.rows(); ++r) {
    for (std::size_t c = 0; c < result.cols(); ++c) {
      T sum = 0;
      for (std::size_t k = 0; k < lhs.cols(); ++k) {
        sum += lhs(r, k) * rhs(k, c);
      }
      result(r, c) = sum;
    }
  }
  return result;
}


template <std::floating_point T>
Matrix<T> operator*(std::type_identity_t<T> s, Matrix<T> m) {
  m *= s;
  return m;
}


template <std::floating_point T>
Matrix<T> operator*(Matrix<T> m, std::type_identity_t<T> s) {
  m *= s;
  return m;
}


template <std::floating_point T>
std::ostream& operator<<(std::ostream& os, const Matrix<T>& m) {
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

