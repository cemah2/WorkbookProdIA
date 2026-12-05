// Example of P14 §6: a first Python module in C++ (see the fiche for the commands).
#include <stdexcept>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

double scale_sum(py::array_t<double, py::array::c_style | py::array::forcecast> values,
                 double factor) {
  if (factor <= 0) throw std::invalid_argument("factor must be positive");
  double total = 0.0;
  const double* data = values.data();  // the NumPy array's memory, without a copy
  for (py::ssize_t i = 0; i < values.size(); ++i) total += data[i] * factor;
  return total;
}

PYBIND11_MODULE(minimath, m) {
  m.doc() = "a first C++ module";
  m.def("scale_sum", &scale_sum, py::arg("values"), py::arg("factor") = 1.0,
        "Sum of values * factor.");
}
