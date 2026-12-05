// A program in two source files: main.cpp calls mean(), defined in stats.cpp (P14 lab, step B).
#include <iostream>
#include <vector>

#include "stats.hpp"

int main() {
  const std::vector<double> latencies_ms = {9.8, 10.1, 9.9, 12.4};
  std::cout << "mean latency: " << mean(latencies_ms) << " ms\n";
  return 0;  // 0: success, for the shell (echo $?)
}
