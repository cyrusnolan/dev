#include "tensor.hpp"
#include <gtest/gtest.h>


TEST(TensorTest, Construction) {
  Arena arena(1024);

  Tensor<float> tensor_1d = make_tensor<float>(arena, {2});
  EXPECT_EQ(tensor_1d.ndim_, 1);
  EXPECT_EQ(tensor_1d.shape_[0], 2);
  EXPECT_EQ(tensor_1d.stride_[0], 1);
  EXPECT_EQ(tensor_1d.numel(), 2);
  EXPECT_TRUE(tensor_1d.is_contiguous());

  Tensor<float> tensor_2d = make_tensor<float>(arena, {2, 3});
  EXPECT_EQ(tensor_2d.ndim_, 2);
  EXPECT_EQ(tensor_2d.shape_[0], 2);
  EXPECT_EQ(tensor_2d.shape_[1], 3);
  EXPECT_EQ(tensor_2d.stride_[0], 3);
  EXPECT_EQ(tensor_2d.stride_[1], 1);
  EXPECT_EQ(tensor_2d.numel(), 6);
  EXPECT_TRUE(tensor_2d.is_contiguous());

  Tensor<float> tensor_3d = make_tensor<float>(arena, {2, 3, 4});
  EXPECT_EQ(tensor_3d.ndim_, 3);
  EXPECT_EQ(tensor_3d.shape_[0], 2);
  EXPECT_EQ(tensor_3d.shape_[1], 3);
  EXPECT_EQ(tensor_3d.shape_[2], 4);
  EXPECT_EQ(tensor_3d.stride_[0], 12);
  EXPECT_EQ(tensor_3d.stride_[1], 4);
  EXPECT_EQ(tensor_3d.stride_[2], 1);
  EXPECT_EQ(tensor_3d.numel(), 24);
  EXPECT_TRUE(tensor_3d.is_contiguous());

  Tensor<float> tensor_4d = make_tensor<float>(arena, {2, 3, 4, 5});
  EXPECT_EQ(tensor_4d.ndim_, 4);
  EXPECT_EQ(tensor_4d.shape_[0], 2);
  EXPECT_EQ(tensor_4d.shape_[1], 3);
  EXPECT_EQ(tensor_4d.shape_[2], 4);
  EXPECT_EQ(tensor_4d.shape_[3], 5);
  EXPECT_EQ(tensor_4d.stride_[0], 60);
  EXPECT_EQ(tensor_4d.stride_[1], 20);
  EXPECT_EQ(tensor_4d.stride_[2], 5);
  EXPECT_EQ(tensor_4d.stride_[3], 1);
  EXPECT_EQ(tensor_4d.numel(), 120);
  EXPECT_TRUE(tensor_4d.is_contiguous());
}


TEST(TensorTest, RowMajorIndexing) {
  Arena arena(1024);
  float value;

  Tensor<float> tensor_1d = make_tensor<float>(arena, {2});
  const Tensor<float>& tensor_1d_const = tensor_1d;
  value = 0;
  for (std::size_t i = 0; i < tensor_1d.shape_[0]; ++i) {
    tensor_1d(i) = ++value;
    EXPECT_EQ(tensor_1d_const(i), value);
  }
  for (std::size_t i = 0; i < tensor_1d.numel(); ++i) {
    EXPECT_EQ(tensor_1d.data_[i], static_cast<float>(i + 1));
  }

  Tensor<float> tensor_2d = make_tensor<float>(arena, {2, 3});
  const Tensor<float>& tensor_2d_const = tensor_2d;
  value = 0;
  for (std::size_t i = 0; i < tensor_2d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_2d.shape_[1]; ++j) {
      tensor_2d(i, j) = ++value;
      EXPECT_EQ(tensor_2d_const(i, j), value);
    }
  }
  for (std::size_t i = 0; i < tensor_2d.numel(); ++i) {
    EXPECT_EQ(tensor_2d.data_[i], static_cast<float>(i + 1));
  }
  
  Tensor<float> tensor_3d = make_tensor<float>(arena, {2, 3, 4});
  const Tensor<float>& tensor_3d_const = tensor_3d;
  value = 0;
  for (std::size_t i = 0; i < tensor_3d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_3d.shape_[1]; ++j) {
      for (std::size_t k = 0; k < tensor_3d.shape_[2]; ++k) {
        tensor_3d(i, j, k) = ++value;
        EXPECT_EQ(tensor_3d_const(i, j, k), value);
      }
    }
  }
  for (std::size_t i = 0; i < tensor_3d.numel(); ++i) {
    EXPECT_EQ(tensor_3d.data_[i], static_cast<float>(i + 1));
  }

  Tensor<float> tensor_4d = make_tensor<float>(arena, {2, 3, 4, 5});
  const Tensor<float>& tensor_4d_const = tensor_4d;
  value = 0;
  for (std::size_t i = 0; i < tensor_4d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_4d.shape_[1]; ++j) {
      for (std::size_t k = 0; k < tensor_4d.shape_[2]; ++k) {
        for (std::size_t l = 0; l < tensor_4d.shape_[3]; ++l) {
          tensor_4d(i, j, k, l) = ++value;
          EXPECT_EQ(tensor_4d_const(i, j, k, l), value);
        }
      }
    }
  }
  for (std::size_t i = 0; i < tensor_4d.numel(); ++i) {
    EXPECT_EQ(tensor_4d.data_[i], static_cast<float>(i + 1));
  }
}


TEST(TensorTest, TransposeSingleton) {
  Arena arena(1024);
  float value;

  Tensor<float> tensor_2d = make_tensor<float>(arena, {1, 4});
  value = 0;
  for (std::size_t i = 0; i < tensor_2d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_2d.shape_[1]; ++j) {
      tensor_2d(i, j) = ++value;
    }
  }
  const Tensor<float> tensor_2d_transposed = tensor_2d.transpose(0, 1);
  EXPECT_EQ(tensor_2d.data_, tensor_2d_transposed.data_);
  EXPECT_TRUE(tensor_2d_transposed.is_contiguous());
  for (std::size_t i = 0; i < tensor_2d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_2d.shape_[1]; ++j) {
      EXPECT_EQ(tensor_2d(i, j), tensor_2d_transposed(j, i));
    }
  }
}


TEST(TensorTest, TransposeNoSingleton) {
  Arena arena(1024);
  float value;

  Tensor<float> tensor_2d = make_tensor<float>(arena, {2, 3});
  value = 0;
  for (std::size_t i = 0; i < tensor_2d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_2d.shape_[1]; ++j) {
      tensor_2d(i, j) = ++value;
    }
  }
  const Tensor<float> tensor_2d_transposed = tensor_2d.transpose(0, 1);
  EXPECT_EQ(tensor_2d.data_, tensor_2d_transposed.data_);
  EXPECT_FALSE(tensor_2d_transposed.is_contiguous());
  for (std::size_t i = 0; i < tensor_2d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_2d.shape_[1]; ++j) {
      EXPECT_EQ(tensor_2d(i, j), tensor_2d_transposed(j, i));
    }
  }
}


TEST(TensorTest, Reshape) {
  Arena arena(1024);
  float value;

  Tensor<float> tensor_3d = make_tensor<float>(arena, {2, 3, 4});
  value = 0;
  for (std::size_t i = 0; i < tensor_3d.shape_[0]; ++i) {
    for (std::size_t j = 0; j < tensor_3d.shape_[1]; ++j) {
      for (std::size_t k = 0; k < tensor_3d.shape_[2]; ++k) {
        tensor_3d(i, j, k) = ++value;
      }
    }
  }
  const Tensor<float> tensor_2d = tensor_3d.reshape({6, 4});
  const Tensor<float> tensor_4d = tensor_3d.reshape({2, 3, 2, 2});
  EXPECT_EQ(tensor_3d.data_, tensor_2d.data_);
  EXPECT_EQ(tensor_3d.data_, tensor_4d.data_);
  EXPECT_TRUE(tensor_2d.is_contiguous());
  EXPECT_TRUE(tensor_4d.is_contiguous());
  EXPECT_EQ(tensor_3d(0, 0, 0), tensor_2d(0, 0));
  EXPECT_EQ(tensor_3d(0, 0, 0), tensor_4d(0, 0, 0, 0));
  EXPECT_EQ(tensor_3d(1, 2, 3), tensor_2d(5, 3));
  EXPECT_EQ(tensor_3d(1, 2, 3), tensor_4d(1, 2, 1, 1));
  EXPECT_EQ(tensor_3d(1, 1, 2), tensor_2d(4, 2));
  EXPECT_EQ(tensor_3d(1, 1, 2), tensor_4d(1, 1, 1, 0));
}


TEST(TensorTest, Zeros) {
  Arena arena(1024);

  Tensor<float> tensor_1d = zeros<float>(arena, {2});
  for (std::size_t i = 0; i < tensor_1d.numel(); ++i) {
    EXPECT_EQ(tensor_1d.data_[i], 0.f);
  }

  Tensor<float> tensor_2d = zeros<float>(arena, {2, 3});
  for (std::size_t i = 0; i < tensor_2d.numel(); ++i) {
    EXPECT_EQ(tensor_2d.data_[i], 0.f);
  }
  
  Tensor<float> tensor_3d = zeros<float>(arena, {2, 3, 4});
  for (std::size_t i = 0; i < tensor_3d.numel(); ++i) {
    EXPECT_EQ(tensor_3d.data_[i], 0.f);
  }

  Tensor<float> tensor_4d = zeros<float>(arena, {2, 3, 4, 5});
  for (std::size_t i = 0; i < tensor_4d.numel(); ++i) {
    EXPECT_EQ(tensor_4d.data_[i], 0.f);
  }
}

