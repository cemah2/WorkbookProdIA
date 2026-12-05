// P14.5 - Softmax and top-k in C++, exposed to Python with pybind11 (reference implementation).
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

namespace {

/// Throw std::invalid_argument (Python: ValueError) unless ``array`` is 2-D with columns.
void require_matrix(const FloatArray& array, const char* name) {
  if (array.ndim() != 2) {
    throw std::invalid_argument(std::string(name) + " must be a 2-D array (n, c), got " +
                                std::to_string(array.ndim()) + " dimension(s)");
  }
  if (array.shape(1) == 0) {
    throw std::invalid_argument(std::string(name) + " must have at least one column");
  }
}

}  // namespace

/// Softmax of each row of a 2-D float32 array (n, c) of logits.
///
/// Returns a new float32 array (n, c) whose rows are positive and sum to 1. Numerically
/// stable: the maximum of each row is subtracted before the exponential, so logits of 1000
/// give finite probabilities. Raises ValueError (std::invalid_argument) when ``logits`` is
/// not 2-D or has no column. Accepts any numeric array (converted to float32). n may be 0.
py::array_t<float> softmax(const FloatArray& logits) {
  require_matrix(logits, "logits");
  const py::ssize_t n = logits.shape(0);
  const py::ssize_t c = logits.shape(1);
  py::array_t<float> probs({n, c});
  auto in = logits.unchecked<2>();          // read-only view, no bounds check
  auto out = probs.mutable_unchecked<2>();  // writable view of the new array
  for (py::ssize_t i = 0; i < n; ++i) {
    float top = in(i, 0);
    for (py::ssize_t j = 1; j < c; ++j) {
      top = std::max(top, in(i, j));
    }
    double total = 0.0;  // the sum in double: c terms of up to 1 each
    for (py::ssize_t j = 0; j < c; ++j) {
      const float e = std::exp(in(i, j) - top);
      out(i, j) = e;
      total += e;
    }
    for (py::ssize_t j = 0; j < c; ++j) {
      out(i, j) = static_cast<float>(out(i, j) / total);
    }
  }
  return probs;
}

/// The k largest values of each row of a 2-D float32 array (n, c), and their column indices.
///
/// Returns a tuple (indices, values): indices is int64 (n, k), values is float32 (n, k);
/// each row is sorted by decreasing value, and equal values keep the smaller index first
/// (like ``np.argsort(-scores, kind="stable")[:, :k]``). Raises ValueError when ``scores``
/// is not 2-D, has no column, or when k is not between 1 and c.
std::pair<py::array_t<std::int64_t>, py::array_t<float>> top_k(const FloatArray& scores, int k) {
  require_matrix(scores, "scores");
  const py::ssize_t n = scores.shape(0);
  const py::ssize_t c = scores.shape(1);
  if (k < 1 || k > c) {
    throw std::invalid_argument("k must be between 1 and " + std::to_string(c) + ", got " +
                                std::to_string(k));
  }
  py::array_t<std::int64_t> indices({n, static_cast<py::ssize_t>(k)});
  py::array_t<float> values({n, static_cast<py::ssize_t>(k)});
  auto in = scores.unchecked<2>();
  auto idx = indices.mutable_unchecked<2>();
  auto val = values.mutable_unchecked<2>();
  std::vector<std::int64_t> order(static_cast<std::size_t>(c));
  for (py::ssize_t i = 0; i < n; ++i) {
    std::iota(order.begin(), order.end(), 0);  // 0, 1, ..., c - 1
    // Only the first k positions need to be sorted: partial_sort, not sort.
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](std::int64_t a, std::int64_t b) {
                        return in(i, a) > in(i, b) || (in(i, a) == in(i, b) && a < b);
                      });
    for (int j = 0; j < k; ++j) {
      idx(i, j) = order[static_cast<std::size_t>(j)];
      val(i, j) = in(i, order[static_cast<std::size_t>(j)]);
    }
  }
  return {indices, values};  // std::pair becomes a Python tuple
}

PYBIND11_MODULE(postprocess, m) {
  m.doc() = "Softmax and top-k of TriVision logits, in C++ (kata P14.5)";
  m.def("softmax", &softmax, py::arg("logits"), "Row-wise softmax of a 2-D float32 array.");
  m.def("top_k", &top_k, py::arg("scores"), py::arg("k"),
        "(indices, values) of the k largest values of each row, in decreasing order.");
}
