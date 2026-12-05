// P14.6 - Shrink a camera frame for TriVision, in C++.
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
  // TODO(P14.6): replace this line with your code.
  throw std::logic_error("not implemented: P14.6");
}

}  // namespace trivision
