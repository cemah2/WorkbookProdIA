// The definition of mean(): its code, compiled once into stats.o (P14 lab, step B).
#include "stats.hpp"

double mean(const std::vector<double>& values) {
  if (values.empty()) {
    return 0.0;
  }
  double total = 0.0;
  for (double v : values) {  // a "range-based for": each element of values, in turn
    total += v;
  }
  return total / static_cast<double>(values.size());
}
