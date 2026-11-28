#include "matrix.hpp"
#include <iostream>


int main()
{
  Matrix<double> A(2, 2, {1.0, 2.0, 3.0, 4.0});
  std::cout << A << "\n\n";

  Matrix<double> B(2, 2, {5.0, 6.0, 7.0, 8.0});
  std::cout << B << "\n\n";

  return 0;
}

