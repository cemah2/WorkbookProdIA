// Three ways to multiply two matrices in C++, timed (P14 lab, step E).
//
//   ./build/matmul_bench            # n = 512
//   ./build/matmul_bench 256
//
// C = A B with A, B, C of size n x n in float32: 2 n^3 floating-point operations.
// naive_ijk: the textbook loops; naive_ikj: the same loops in another order; Eigen: the
// library. The program checks that the three results agree, then prints the median time.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

using Matrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The textbook formula C[i][j] = sum_k A[i][k] B[k][j]: the innermost loop walks down a
// COLUMN of B, jumping n floats at each step.
void naive_ijk(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& c,
               int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int k = 0; k < n; ++k) {
        sum += a[i * n + k] * b[k * n + j];
      }
      c[i * n + j] = sum;
    }
  }
}

// The same sums, loops swapped: the innermost loop walks along a ROW of B and of C, the
// order of memory; the compiler can then compute several j at once (vector instructions).
void naive_ikj(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& c,
               int n) {
  std::fill(c.begin(), c.end(), 0.0f);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < n; ++k) {
      const float aik = a[i * n + k];
      for (int j = 0; j < n; ++j) {
        c[i * n + j] += aik * b[k * n + j];
      }
    }
  }
}

// Median duration of ``run`` in milliseconds, over ``repeats`` calls after one warm-up call.
template <typename Function>
double median_ms(Function run, int repeats) {
  run();
  std::vector<double> times;
  for (int r = 0; r < repeats; ++r) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const auto stop = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

float max_gap(const std::vector<float>& x, const float* y) {
  float gap = 0.0f;
  for (std::size_t i = 0; i < x.size(); ++i) {
    gap = std::max(gap, std::abs(x[i] - y[i]));
  }
  return gap;
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::stoi(argv[1]) : 512;
  std::mt19937 generator(0);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> a(static_cast<std::size_t>(n) * n), b(a.size()), c1(a.size()), c2(a.size());
  for (auto& v : a) v = uniform(generator);
  for (auto& v : b) v = uniform(generator);

  // Eigen::Map: an Eigen matrix that READS the existing vectors, without copying them.
  Eigen::Map<const Matrix> ea(a.data(), n, n), eb(b.data(), n, n);
  Matrix ec(n, n);

  const double flops = 2.0 * n * n * n;
  const double ijk = median_ms([&] { naive_ijk(a, b, c1, n); }, 3);
  const double ikj = median_ms([&] { naive_ikj(a, b, c2, n); }, 5);
  const double eig = median_ms([&] { ec.noalias() = ea * eb; }, 9);

  std::cout << "n = " << n << ", float32, " << Eigen::nbThreads() << " thread(s) for Eigen\n";
  std::cout << "naive ijk: " << ijk << " ms (" << flops / ijk / 1e6 << " GFLOP/s)\n";
  std::cout << "naive ikj: " << ikj << " ms (" << flops / ikj / 1e6 << " GFLOP/s), max gap "
            << max_gap(c2, c1.data()) << "\n";
  std::cout << "Eigen    : " << eig << " ms (" << flops / eig / 1e6 << " GFLOP/s), max gap "
            << max_gap(c1, ec.data()) << "\n";
  return 0;
}
