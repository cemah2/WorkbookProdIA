// Example of P14 §3: copies, references and destructors, made visible.
//   g++ -std=c++20 -Wall -O2 s2_basics.cpp -o s2 && ./s2
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// A class that says when it is created, copied and destroyed.
struct Buffer {
  std::string name;
  std::vector<float> values;
  Buffer(std::string n, std::size_t size) : name(std::move(n)), values(size) {
    std::cout << "  create " << name << " (" << size << " floats)\n";
  }
  Buffer(const Buffer& other) : name(other.name + "'"), values(other.values) {
    std::cout << "  COPY " << other.name << " -> " << name << "\n";
  }
  ~Buffer() { std::cout << "  destroy " << name << "\n"; }  // the destructor
};

float first_by_value(Buffer b) { return b.values[0]; }             // receives a copy
float first_by_ref(const Buffer& b) { return b.values[0]; }        // receives the original

int main() {
  std::cout << "1. a block { }:\n";
  {
    Buffer image("image", 36864);  // 3 x 96 x 128
  }                                // end of the block: destroyed here, automatically
  std::cout << "2. by value, then by const reference:\n";
  Buffer frame("frame", 589824);
  first_by_value(frame);
  first_by_ref(frame);
  std::cout << "3. std::unique_ptr: one owner, freed when it goes away\n";
  auto owned = std::make_unique<Buffer>("owned", 10);
  std::unique_ptr<Buffer> other = std::move(owned);  // the ownership moves; no copy
  std::cout << "  owned is " << (owned ? "set" : "empty") << ", other holds " << other->name << "\n";
  std::cout << "4. end of main:\n";
  return 0;
}
