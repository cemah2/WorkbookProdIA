// P14.5 - Softmax and top-k in C++, exposed to Python with pybind11.
//
// The tests compile this file into a Python module named postprocess (the name given to
// PYBIND11_MODULE must be the file's name) and compare it with NumPy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// A float32 NumPy array in C order. forcecast converts other dtypes (float64...), and c_style
// makes a contiguous copy of a non-contiguous view: the C++ code always sees rows of floats.
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

/// Softmax of each row of a 2-D float32 array (n, c) of logits.
///
/// Returns a new float32 array (n, c) whose rows are positive and sum to 1. Numerically
/// stable: the maximum of each row is subtracted before the exponential, so logits of 1000
/// give finite probabilities. Raises ValueError (std::invalid_argument) when ``logits`` is
/// not 2-D or has no column. Accepts any numeric array (converted to float32). n may be 0.
py::array_t<float> softmax(const FloatArray& logits) {
  // TODO(P14.5): replace this line with your code.
  throw std::logic_error("not implemented: P14.5");
}

/// The k largest values of each row of a 2-D float32 array (n, c), and their column indices.
///
/// Returns a tuple (indices, values): indices is int64 (n, k), values is float32 (n, k);
/// each row is sorted by decreasing value, and equal values keep the smaller index first
/// (like ``np.argsort(-scores, kind="stable")[:, :k]``). Raises ValueError when ``scores``
/// is not 2-D, has no column, or when k is not between 1 and c.
std::pair<py::array_t<std::int64_t>, py::array_t<float>> top_k(const FloatArray& scores, int k) {
  // TODO(P14.5): replace this line with your code.
  throw std::logic_error("not implemented: P14.5");
}

PYBIND11_MODULE(postprocess, m) {
  m.doc() = "Softmax and top-k of TriVision logits, in C++ (kata P14.5)";
  m.def("softmax", &softmax, py::arg("logits"), "Row-wise softmax of a 2-D float32 array.");
  // TODO(P14.5): expose top_k too, with the argument names scores and k (the tests call
  // top_k(scores, k=3)).
}
