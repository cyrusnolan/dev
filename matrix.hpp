#pragma once
#include <cstddef>
#include <vector>
#include <utility>
#include <iosfwd>
#include <initializer_list>


class Matrix {
public:
  Matrix(std::size_t rows, std::size_t cols) : rows_{rows}, cols_{cols}, data_(rows * cols) {}
  Matrix(std::size_t rows, std::size_t cols, std::initializer_list<double> values);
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

  double& operator()(std::size_t row, std::size_t col) {
    return data_[row*cols_ + col];
  }
  double operator()(std::size_t row, std::size_t col) const {
    return data_[row*cols_ + col];
  }

  Matrix& operator+=(const Matrix& rhs);
  Matrix& operator*=(double s);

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

  std::size_t flat_index(std::size_t r, std::size_t c) const;
};


Matrix operator+(Matrix lhs, const Matrix& rhs);
Matrix operator*(const Matrix& lhs, const Matrix& rhs);
Matrix operator*(double s, Matrix m);
Matrix operator*(Matrix m, double s);
std::ostream& operator<<(std::ostream& os, const Matrix& m);

