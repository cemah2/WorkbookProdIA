// P14.6 - Shrink a camera frame for TriVision, in C++ (reference implementation).
//
// Header-only: a file that wants box_downscale writes #include "preprocess.hpp". The tests
// (through tests/preprocess_bindings.cpp), the lab's C++ program (trivision_infer.cpp) and its
// Python module (fastprep.cpp) all include this same file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace trivision {

/// Shrink an interleaved RGB frame by an integer factor, averaging each block of pixels.
///
/// Input: ``frame`` holds an image of ``height`` rows and ``width`` columns, row after row,
/// each pixel being three bytes R, G, B: the memory layout of a NumPy array of shape
/// (height, width, 3) in C order (what Pillow gives, and what a camera usually sends).
///
/// Output: a planar image of shape (3, height / factor, width / factor), in C order: all the
/// R values first (row after row), then all the G values, then all the B values: the layout
/// PyTorch and the TriVision ONNX model expect (N, 3, H, W) for one image.
///
/// Each output value is the mean of the factor x factor input values of the same channel
/// that it covers, rounded to the nearest integer, halves rounded up, computed with integers
/// only: (sum + area / 2) / area, where area = factor * factor and / is integer division.
/// Example: factor 2, a block 10 11 / 12 13 -> (46 + 2) / 4 = 12.
///
/// Throws std::invalid_argument when factor < 1, when height < 1 or width < 1, when height
/// or width is not a multiple of factor, or when frame.size() != height * width * 3.
/// The input is never modified; a new vector is returned.
inline std::vector<std::uint8_t> box_downscale(std::span<const std::uint8_t> frame, int height,
                                               int width, int factor) {
  if (factor < 1) {
    throw std::invalid_argument("factor must be >= 1, got " + std::to_string(factor));
  }
  if (height < 1 || width < 1) {
    throw std::invalid_argument("height and width must be >= 1, got " + std::to_string(height) +
                                " x " + std::to_string(width));
  }
  if (height % factor != 0 || width % factor != 0) {
    throw std::invalid_argument("height and width must be multiples of factor " +
                                std::to_string(factor));
  }
  const std::size_t rows = static_cast<std::size_t>(height);
  const std::size_t cols = static_cast<std::size_t>(width);
  if (frame.size() != rows * cols * 3) {
    throw std::invalid_argument("frame has " + std::to_string(frame.size()) +
                                " bytes, expected height * width * 3 = " +
                                std::to_string(rows * cols * 3));
  }

  const std::size_t f = static_cast<std::size_t>(factor);
  const std::size_t out_rows = rows / f;
  const std::size_t out_cols = cols / f;
  const std::size_t plane = out_rows * out_cols;  // values per channel in the output
  const std::uint32_t area = static_cast<std::uint32_t>(f * f);
  std::vector<std::uint8_t> out(3 * plane);

  for (std::size_t oy = 0; oy < out_rows; ++oy) {
    for (std::size_t ox = 0; ox < out_cols; ++ox) {
      // 32-bit sums: a block of 4 x 4 pixels already adds up to 16 * 255 = 4080 > 255.
      std::uint32_t sum[3] = {0, 0, 0};
      for (std::size_t dy = 0; dy < f; ++dy) {
        const std::uint8_t* pixel = frame.data() + ((oy * f + dy) * cols + ox * f) * 3;
        for (std::size_t dx = 0; dx < f; ++dx, pixel += 3) {
          sum[0] += pixel[0];
          sum[1] += pixel[1];
          sum[2] += pixel[2];
        }
      }
      for (std::size_t c = 0; c < 3; ++c) {
        out[c * plane + oy * out_cols + ox] = static_cast<std::uint8_t>((sum[c] + area / 2) / area);
      }
    }
  }
  return out;
}

}  // namespace trivision
