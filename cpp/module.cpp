// Python bindings for the C++ DCT/DST backend (orthel.transforms._dtt).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/dtt.hpp"

namespace nb = nanobind;

namespace {

// Any layout: the kernels read and write through the arrays' strides.
using Array = nb::ndarray<nb::device::cpu>;

// The array's shape and strides (in elements) as int64_t.
void layout(const Array& a, std::vector<std::int64_t>& shape,
            std::vector<std::int64_t>& strides) {
  const auto ndim = a.ndim();
  shape.resize(ndim);
  strides.resize(ndim);
  std::int64_t compact = 1;  // DLPack: no strides means C-contiguous
  for (std::size_t d = ndim; d-- > 0;) {
    shape[d] = static_cast<std::int64_t>(a.shape(d));
    strides[d] = a.stride_ptr() ? a.stride(d) : compact;
    compact *= shape[d];
  }
}

// Whether no two elements of an array with this layout share memory.
bool non_overlapping(const std::vector<std::int64_t>& shape,
                     const std::vector<std::int64_t>& strides) {
  std::vector<std::size_t> dims;
  for (std::size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] == 0) return true;  // no elements at all
    if (shape[d] > 1) dims.push_back(d);
  }
  std::sort(dims.begin(), dims.end(),
            [&](std::size_t a, std::size_t b) { return strides[a] < strides[b]; });
  std::int64_t extent = 1;  // elements spanned by the dimensions so far
  for (const std::size_t d : dims) {
    if (strides[d] < extent) return false;
    extent = strides[d] * shape[d];
  }
  return true;
}

void dtt(const Array& in, Array& out, int axis, const std::string& op,
         bool transpose, int nthreads) {
  std::vector<std::int64_t> shape, in_strides, out_shape, out_strides;
  layout(in, shape, in_strides);
  layout(out, out_shape, out_strides);
  if (shape != out_shape)
    throw std::invalid_argument("input and output must have the same shape");
  if (in.dtype() != out.dtype())
    throw std::invalid_argument("input and output must have the same dtype");
  const auto ndim = static_cast<std::int64_t>(shape.size());
  if (axis < 0 || axis >= ndim)
    throw std::invalid_argument("axis out of range");
  if (!non_overlapping(out_shape, out_strides))
    throw std::invalid_argument("output elements must not share memory");

  const orthel::Recipe recipe = orthel::recipe(op, shape[axis], transpose);
  const std::int64_t threads = nthreads > 0 ? nthreads : 1;

  if (in.dtype() == nb::dtype<double>()) {
    nb::gil_scoped_release release;
    orthel::transform(static_cast<const double*>(in.data()), in_strides.data(),
                      static_cast<double*>(out.data()), out_strides.data(),
                      shape.data(), ndim, axis, recipe, threads);
  } else if (in.dtype() == nb::dtype<float>()) {
    nb::gil_scoped_release release;
    orthel::transform(static_cast<const float*>(in.data()), in_strides.data(),
                      static_cast<float*>(out.data()), out_strides.data(),
                      shape.data(), ndim, axis, recipe, threads);
  } else {
    throw nb::type_error("expected float32 or float64 data");
  }
}

std::int64_t max_direct_size(const std::string& op, std::int64_t n) {
  if (n < 1) throw std::invalid_argument("n must be positive");
  return orthel::get_plan<double>(orthel::kernel_of(op), n)->max_direct;
}

}  // namespace

NB_MODULE(_dtt, m) {
  m.doc() = "Fast DCT/DST kernels without an FFT.";
  // A converted output would be a copy, and the results would be lost.
  m.def("dtt", &dtt, nb::arg("input"), nb::arg("output").noconvert(),
        nb::arg("axis"),
        nb::arg("op"), nb::arg("transpose"), nb::arg("nthreads"),
        "Apply transform `op` (or its transpose) along `axis` into `output`.");
  m.def("max_direct_size", &max_direct_size, nb::arg("op"), nb::arg("n"),
        "Largest odd-size direct sum in the plan for `op` on `n` points.");
  // Lines per block.
  m.attr("block_float32") = orthel::detail::width<float>();
  m.attr("block_float64") = orthel::detail::width<double>();
}
