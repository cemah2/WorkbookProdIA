// Example of P14 §2: a compilation error, read in the message of g++.
//   g++ -std=c++20 -Wall s1_error.cpp -o s1
#include <vector>

int main() {
  std::vector<float> logits = {0.1f, 2.3f, -0.4f};
  float best = logits;  // a vector is not a float
  return 0;
}
