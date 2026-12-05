// fastprep: YOUR box_downscale (katas/preprocess.hpp, P14.6) as a Python module (P14 lab).
//
// Built by CMake (target fastprep, pybind11_add_module). From Python:
//   import fastprep
//   chw = fastprep.box_downscale(frame, 4)   # frame: uint8 (384, 512, 3) -> (3, 96, 128)
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "preprocess.hpp"

namespace py = pybind11;

py::array_t<std::uint8_t> box_downscale(
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame, int factor) {
  if (frame.ndim() != 3 || frame.shape(2) != 3) {
    throw std::invalid_argument("frame must be a uint8 array (height, width, 3)");
  }
  const int height = static_cast<int>(frame.shape(0));
  const int width = static_cast<int>(frame.shape(1));
  std::span<const std::uint8_t> bytes(frame.data(), static_cast<std::size_t>(frame.size()));
  std::vector<std::uint8_t> out;
  {
    // The computation touches no Python object: other Python threads may run meanwhile.
    py::gil_scoped_release release;
    out = trivision::box_downscale(bytes, height, width, factor);
  }
  py::array_t<std::uint8_t> result({3, height / factor, width / factor});
  std::copy(out.begin(), out.end(), result.mutable_data());
  return result;
}

PYBIND11_MODULE(fastprep, m) {
  m.doc() = "TriVision preprocessing in C++ (the kata P14.6), for Python";
  m.def("box_downscale", &box_downscale, py::arg("frame"), py::arg("factor"),
        "uint8 (H, W, 3) -> uint8 (3, H / factor, W / factor), mean of each block.");
}
