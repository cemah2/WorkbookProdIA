// Example of P14 §3: undefined behaviour, then a checked access.
//   g++ -std=c++20 -O2 s7_bounds.cpp -o s7 && ./s7
#include <iostream>
#include <vector>

int main() {
  std::vector<int> labels = {0, 3, 5};
  std::cout << "labels[3]    = " << labels[3] << "  (no check: undefined behaviour)\n";
  std::cout << "labels.at(3) = " << labels.at(3) << "\n";  // checked: throws
  return 0;
}
