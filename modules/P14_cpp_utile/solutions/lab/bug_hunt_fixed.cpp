// A small report on inference latencies, with THREE bugs to find (P14 lab, step D, P14.7).
//
// It compiles without a warning and prints numbers that look plausible: compile it with the
// sanitizers (cmake -B build-asan -DSANITIZE=ON ...) and let them point at each bug.
// Expected output once the three bugs are fixed:
//   mean of the last 3 latencies: 10.8 ms
//   first latency: 9.8 ms
//   memory for a batch of 1000 images: 2359296000 bytes
#include <cstdint>
#include <iostream>
#include <vector>

/// Mean of the last ``window`` values of ``values`` (window >= 1, window <= values.size()).
double recent_mean(const std::vector<double>& values, std::size_t window) {
  double total = 0.0;
  for (std::size_t i = values.size() - window; i < values.size(); ++i) {
    total += values[i];
  }
  return total / static_cast<double>(window);
}

/// Bytes needed by a batch of float32 images (batch, 3, height, width).
std::int64_t batch_bytes(int batch, int height, int width) {
  const std::int64_t bytes = std::int64_t{batch} * 3 * height * width * 4;  // 64-bit product
  return bytes;
}

int main() {
  std::vector<double> latencies_ms = {9.8, 10.1, 9.9, 12.4};

  std::cout << "mean of the last 3 latencies: " << recent_mean(latencies_ms, 3) << " ms\n";

  const double first = latencies_ms[0];    // keep the first measurement at hand
  latencies_ms.push_back(10.6);           // a new measurement arrives
  std::cout << "first latency: " << first << " ms\n";

  std::cout << "memory for a batch of 1000 images: " << batch_bytes(1000, 384, 512)
            << " bytes\n";
  return 0;
}
