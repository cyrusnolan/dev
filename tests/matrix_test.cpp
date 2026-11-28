#include "matrix.hpp"
#include <gtest/gtest.h>
#include <utility>
#include <ostream>


void PrintTo(const Matrix& m, std::ostream* os) {
  *os << "\n" << m;
}


TEST(Matrix, RowsColsConstruct) {
  Matrix A(2, 3);
  EXPECT_EQ(A, Matrix(2, 3, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}));
}


TEST(Matrix, RowsColsValuesConstruct) {
  EXPECT_THROW(Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0}), std::invalid_argument);
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  EXPECT_EQ(A.rows(), 2);
  EXPECT_EQ(A.cols(), 3);
  EXPECT_DOUBLE_EQ(A(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(A(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(A(0, 2), 3.0);
  EXPECT_DOUBLE_EQ(A(1, 0), 4.0);
  EXPECT_DOUBLE_EQ(A(1, 1), 5.0);
  EXPECT_DOUBLE_EQ(A(1, 2), 6.0);
}


TEST(Matrix, CopyConstruct) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix B = A;
  A.at(0, 0) = 7.0;
  EXPECT_EQ(A, Matrix(2, 3, {7.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
  EXPECT_EQ(B, Matrix(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TEST(Matrix, CopyAssign) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  B = A;
  A.at(0, 0) = 13.0;
  EXPECT_EQ(A, Matrix(2, 3, {13.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
  EXPECT_EQ(B, Matrix(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TEST(Matrix, MoveConstruct) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix B = std::move(A);
  EXPECT_EQ(A, Matrix(0, 0, {}));
  EXPECT_EQ(B, Matrix(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TEST(Matrix, MoveAssign) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  B = std::move(A);
  EXPECT_EQ(A, Matrix(0, 0, {}));
  EXPECT_EQ(B, Matrix(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TEST(Matrix, EqualityOperator) {
  EXPECT_TRUE(Matrix(1, 2, {1.0, 2.0}) == Matrix(1, 2, {1.0, 2.0}));
  EXPECT_FALSE(Matrix(1, 2, {1.0, 2.0}) == Matrix(1, 2, {1.0, 3.0}));
  EXPECT_FALSE(Matrix(1, 2, {1.0, 2.0}) == Matrix(2, 1, {1.0, 2.0}));
}


TEST(Matrix, Addition) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  EXPECT_THROW(A + B, std::invalid_argument);
  EXPECT_EQ(A + A, Matrix(2, 3, {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}));
}


TEST(Matrix, MatrixMultiplication) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  EXPECT_THROW(A * A, std::invalid_argument);
  EXPECT_EQ(A * B, Matrix(2, 2, {58.0, 64.0, 139.0, 154.0}));
  EXPECT_EQ(B * A, Matrix(3, 3, {39.0, 54.0, 69.0, 49.0, 68.0, 87.0, 59.0, 82.0, 105.0}));
}


TEST(Matrix, ScalarMultiplication) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  EXPECT_EQ(2.0 * A, Matrix(2, 3, {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}));
  EXPECT_EQ(A * 2.0, Matrix(2, 3, {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}));
}


TEST(Matrix, At) {
  Matrix A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  const Matrix B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  EXPECT_THROW(A.at(2, 0), std::out_of_range);
  EXPECT_THROW(A.at(0, 3), std::out_of_range);
  EXPECT_THROW(A.at(2, 3), std::out_of_range);
  EXPECT_THROW(B.at(3, 0), std::out_of_range);
  EXPECT_THROW(B.at(0, 2), std::out_of_range);
  EXPECT_THROW(B.at(3, 2), std::out_of_range);
  EXPECT_DOUBLE_EQ(A.at(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(A.at(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(A.at(0, 2), 3.0);
  EXPECT_DOUBLE_EQ(A.at(1, 0), 4.0);
  EXPECT_DOUBLE_EQ(A.at(1, 1), 5.0);
  EXPECT_DOUBLE_EQ(A.at(1, 2), 6.0);
  EXPECT_DOUBLE_EQ(B.at(0, 0), 7.0);
  EXPECT_DOUBLE_EQ(B.at(0, 1), 8.0);
  EXPECT_DOUBLE_EQ(B.at(1, 0), 9.0);
  EXPECT_DOUBLE_EQ(B.at(1, 1), 10.0);
  EXPECT_DOUBLE_EQ(B.at(2, 0), 11.0);
  EXPECT_DOUBLE_EQ(B.at(2, 1), 12.0);
}

