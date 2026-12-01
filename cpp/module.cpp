// Python bindings for the C++ DCT/DST backend (orthel.transforms._dtt).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "cpu/dtt.hpp"

namespace nb = nanobind;

namespace {

// Any layout: the kernels read and write through the arrays' strides.
using Array = nb::ndarray<nb::device::cpu>;

// The array's shape and strides (in elements) as int64_t.
void layout(const Array& array, std::vector<std::int64_t>& shape,
            std::vector<std::int64_t>& strides) {
  const auto ndim = array.ndim();
  shape.resize(ndim);
  strides.resize(ndim);
  std::int64_t compact = 1;  // DLPack: no strides means C-contiguous
  for (std::size_t dim = ndim; dim-- > 0;) {
    shape[dim] = static_cast<std::int64_t>(array.shape(dim));
    strides[dim] = array.stride_ptr() ? array.stride(dim) : compact;
    compact *= shape[dim];
  }
}

// Whether no two elements of an array with this layout share memory.
bool non_overlapping(const std::vector<std::int64_t>& shape,
                     const std::vector<std::int64_t>& strides) {
  std::vector<std::size_t> dims;
  for (std::size_t dim = 0; dim < shape.size(); ++dim) {
    if (shape[dim] == 0) return true;  // no elements at all
    if (shape[dim] > 1) dims.push_back(dim);
  }
  std::sort(dims.begin(), dims.end(),
            [&](std::size_t left, std::size_t right) { return strides[left] < strides[right]; });
  std::int64_t extent = 1;  // elements spanned by the dimensions so far
  for (const std::size_t dim : dims) {
    if (strides[dim] < extent) return false;
    extent = strides[dim] * shape[dim];
  }
  return true;
}

void dtt(const Array& in, Array& out, int axis, const std::string& op, bool transpose,
         int nthreads) {
  std::vector<std::int64_t> shape, in_strides, out_shape, out_strides;
  layout(in, shape, in_strides);
  layout(out, out_shape, out_strides);
  if (shape != out_shape) throw std::invalid_argument("input and output must have the same shape");
  if (in.dtype() != out.dtype())
    throw std::invalid_argument("input and output must have the same dtype");
  const auto ndim = static_cast<std::int64_t>(shape.size());
  if (axis < 0 || axis >= ndim) throw std::invalid_argument("axis out of range");
  if (!non_overlapping(out_shape, out_strides))
    throw std::invalid_argument("output elements must not share memory");

  const orthel::Recipe recipe = orthel::recipe(op, shape[axis], transpose);
  const std::int64_t threads = nthreads > 0 ? nthreads : 1;

  if (in.dtype() == nb::dtype<double>()) {
    nb::gil_scoped_release release;
    orthel::transform(static_cast<const double*>(in.data()), in_strides.data(),
                      static_cast<double*>(out.data()), out_strides.data(), shape.data(), ndim,
                      axis, recipe, threads);
  } else if (in.dtype() == nb::dtype<float>()) {
    nb::gil_scoped_release release;
    orthel::transform(static_cast<const float*>(in.data()), in_strides.data(),
                      static_cast<float*>(out.data()), out_strides.data(), shape.data(), ndim, axis,
                      recipe, threads);
  } else {
    throw nb::type_error("expected float32 or float64 data");
  }
}

std::int64_t max_direct_size(const std::string& op, std::int64_t length) {
  if (length < 1) throw std::invalid_argument("length must be positive");
  return orthel::get_plan<double>(orthel::kernel_of(op), length)->max_direct;
}

}  // namespace

// nanobind's macro declares a parameter named m and uses signed bit operations itself.
NB_MODULE(_dtt, module) {  // NOLINT(readability-identifier-length,bugprone-signed-bitwise)
  module.doc() = "Fast DCT/DST kernels without an FFT.";
  // A converted output would be a copy, and the results would be lost.
  module.def("dtt", &dtt, nb::arg("input"), nb::arg("output").noconvert(), nb::arg("axis"),
             nb::arg("op"), nb::arg("transpose"), nb::arg("nthreads"),
             "Apply transform `op` (or its transpose) along `axis` into `output`.");
  module.def("max_direct_size", &max_direct_size, nb::arg("op"), nb::arg("length"),
             "Largest odd-size direct sum in the plan for `op` on `length` points.");
  // Lines per block.
  module.attr("block_float32") = orthel::detail::block_lines<float>();
  module.attr("block_float64") = orthel::detail::block_lines<double>();
}
