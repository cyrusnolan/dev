#include "matrix.hpp"
#include <gtest/gtest.h>
#include <utility>
#include <ostream>


template <std::floating_point T>
void PrintTo(const Matrix<T>& m, std::ostream* os) {
  *os << "\n" << m;
}


template <typename T>
class MatrixTest : public ::testing::Test{};
using ElementTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(MatrixTest, ElementTypes);


TYPED_TEST(MatrixTest, RowsColsConstruct) {
  Matrix<TypeParam> A(2, 3);
  EXPECT_EQ(A, Matrix<TypeParam>(2, 3, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}));
}


TYPED_TEST(MatrixTest, RowsColsValuesConstruct) {
  EXPECT_THROW(Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0}), std::invalid_argument);
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  EXPECT_EQ(A.rows(), 2);
  EXPECT_EQ(A.cols(), 3);
  EXPECT_EQ(A(0, 0), 1.0);
  EXPECT_EQ(A(0, 1), 2.0);
  EXPECT_EQ(A(0, 2), 3.0);
  EXPECT_EQ(A(1, 0), 4.0);
  EXPECT_EQ(A(1, 1), 5.0);
  EXPECT_EQ(A(1, 2), 6.0);
}


TYPED_TEST(MatrixTest, CopyConstruct) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<TypeParam> B = A;
  A.at(0, 0) = 7.0;
  EXPECT_EQ(A, Matrix<TypeParam>(2, 3, {7.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
  EXPECT_EQ(B, Matrix<TypeParam>(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TYPED_TEST(MatrixTest, CopyAssign) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<TypeParam> B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  B = A;
  A.at(0, 0) = 13.0;
  EXPECT_EQ(A, Matrix<TypeParam>(2, 3, {13.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
  EXPECT_EQ(B, Matrix<TypeParam>(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TYPED_TEST(MatrixTest, MoveConstruct) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<TypeParam> B = std::move(A);
  EXPECT_EQ(A, Matrix<TypeParam>(0, 0, {}));
  EXPECT_EQ(B, Matrix<TypeParam>(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TYPED_TEST(MatrixTest, MoveAssign) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<TypeParam> B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  B = std::move(A);
  EXPECT_EQ(A, Matrix<TypeParam>(0, 0, {}));
  EXPECT_EQ(B, Matrix<TypeParam>(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
}


TYPED_TEST(MatrixTest, EqualityOperator) {
  EXPECT_TRUE(Matrix<TypeParam>(1, 2, {1.0, 2.0}) == Matrix<TypeParam>(1, 2, {1.0, 2.0}));
  EXPECT_FALSE(Matrix<TypeParam>(1, 2, {1.0, 2.0}) == Matrix<TypeParam>(1, 2, {1.0, 3.0}));
  EXPECT_FALSE(Matrix<TypeParam>(1, 2, {1.0, 2.0}) == Matrix<TypeParam>(2, 1, {1.0, 2.0}));
}


TYPED_TEST(MatrixTest, Addition) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<TypeParam> B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  EXPECT_THROW(A + B, std::invalid_argument);
  EXPECT_EQ(A + A, Matrix<TypeParam>(2, 3, {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}));
}


TYPED_TEST(MatrixTest, MatrixMultiplication) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<TypeParam> B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  EXPECT_THROW(A * A, std::invalid_argument);
  EXPECT_EQ(A * B, Matrix<TypeParam>(2, 2, {58.0, 64.0, 139.0, 154.0}));
  EXPECT_EQ(B * A, Matrix<TypeParam>(3, 3, {39.0, 54.0, 69.0, 49.0, 68.0, 87.0, 59.0, 82.0, 105.0}));
}


TYPED_TEST(MatrixTest, ScalarMultiplication) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  EXPECT_EQ(2.0 * A, Matrix<TypeParam>(2, 3, {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}));
  EXPECT_EQ(A * 2.0, Matrix<TypeParam>(2, 3, {2.0, 4.0, 6.0, 8.0, 10.0, 12.0}));
}


TYPED_TEST(MatrixTest, At) {
  Matrix<TypeParam> A(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  const Matrix<TypeParam> B(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  EXPECT_THROW(A.at(2, 0), std::out_of_range);
  EXPECT_THROW(A.at(0, 3), std::out_of_range);
  EXPECT_THROW(A.at(2, 3), std::out_of_range);
  EXPECT_THROW(B.at(3, 0), std::out_of_range);
  EXPECT_THROW(B.at(0, 2), std::out_of_range);
  EXPECT_THROW(B.at(3, 2), std::out_of_range);
  EXPECT_EQ(A.at(0, 0), 1.0);
  EXPECT_EQ(A.at(0, 1), 2.0);
  EXPECT_EQ(A.at(0, 2), 3.0);
  EXPECT_EQ(A.at(1, 0), 4.0);
  EXPECT_EQ(A.at(1, 1), 5.0);
  EXPECT_EQ(A.at(1, 2), 6.0);
  EXPECT_EQ(B.at(0, 0), 7.0);
  EXPECT_EQ(B.at(0, 1), 8.0);
  EXPECT_EQ(B.at(1, 0), 9.0);
  EXPECT_EQ(B.at(1, 1), 10.0);
  EXPECT_EQ(B.at(2, 0), 11.0);
  EXPECT_EQ(B.at(2, 1), 12.0);
}

