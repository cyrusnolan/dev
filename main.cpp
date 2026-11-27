#include "matrix.hpp"
#include <stdexcept>
#include <iostream>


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

