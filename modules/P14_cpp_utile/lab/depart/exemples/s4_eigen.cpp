// Example of P14 §5: the same memory read column by column, then row by row.
//   g++ -std=c++20 -O2 -I/usr/include/eigen3 s4_eigen.cpp -o s4 && ./s4
#include <iostream>
#include <vector>

#include <Eigen/Dense>

int main() {
  std::vector<float> data = {1, 2, 3, 4, 5, 6};  // a NumPy array (2, 3) in C order
  using RowMajor = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<Eigen::MatrixXf> wrong(data.data(), 2, 3);  // Eigen's default: column-major
  Eigen::Map<RowMajor> right(data.data(), 2, 3);
  std::cout << "column-major view:\n" << wrong << "\nrow-major view:\n" << right << "\n";

  Eigen::Vector3f w(0.5f, -1.0f, 2.0f);
  std::cout << "right * w = " << (right * w).transpose() << "\n";  // a matrix-vector product
  right(0, 0) = 100;  // a Map writes into the vector itself
  std::cout << "data[0] = " << data[0] << "\n";
  return 0;
}
