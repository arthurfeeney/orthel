---
name: extensions
description: "How orthel exposes compiled (C++) extension ops to PyTorch: a torch.library custom op wrapped in a torch.autograd.Function with backward, jvp and vmap rules, so autograd, forward-mode AD, torch.func and torch.compile all work. Use when adding or changing an extension op or a backend built on one."
---

# Extension Ops

Use this guide when adding or changing an operation implemented outside PyTorch, such as the C++ kernels in
`cpp/`. `python/orthel/transforms/_op.py` is a reference implementation: the op `orthel::dtt`, which runs
the C++ kernels on CPU tensors and the Metal kernels on MPS tensors, wrapped by `_DttFunction` and called
through `apply_dtt`. Another backend of the same operation registers its kernels with the same op, rather
than adding a second op, so the autograd wrapper is shared.

Users must be able to use an extension op in every way they can use the `"torch"` backend: reverse- and
forward-mode AD, higher-order derivatives, `torch.func` transforms (`grad`, `jacrev`, `jacfwd`, `jvp`, `vmap`),
and `torch.compile`. With the `"auto"` backend, they may not even know which backend runs. A gap in one backend
silently breaks code that works on another; for example, an op with only a reverse-mode rule returns zero
Jacobians from `jacfwd` without raising.

## Structure

Build each extension op in two layers:

1. **A `torch.library.custom_op`** that calls the extension, with `register_fake` so `torch.compile` can trace
   it. It is not differentiable by itself and is only called from layer 2 (and by `torch.library.opcheck` in
   the tests).
2. **A `torch.autograd.Function`** around the op, which every caller goes through. Use the `setup_context`
   style (`forward` without `ctx`), which `torch.func` requires, and implement:
   - `backward`: the vector-Jacobian product.
   - `jvp`: the Jacobian-vector product, for forward-mode AD and `jacfwd`.
   - `vmap`: the batching rule. Move the batch dimension to a fixed position (usually 0), shift any dimension
     arguments to match, and return the output's batch dimension. Handle inputs that are not batched
     (`in_dims` entry `None`).

   Inside `backward`, `jvp` and `vmap`, call the `Function` again (`.apply`), not the raw op, so that the
   results are themselves differentiable and batchable: this gives double backward, forward-over-reverse, and
   nested `vmap`.

Expose the `Function` through a small named function (like `apply_dtt`) and dispatch to that, never to the raw
op or the class directly.

For a linear op, as all of orthel's transforms are, every rule follows from the op itself: the tangent is the op
applied to the input's tangent, and the gradient is the transpose (adjoint) applied to the output's gradient.
The extension should provide the transpose as an option of the same op, rather than a separate one.

## Tests

Test every extension op through the public API on every device and backend (see testing.md), with:
- `torch.autograd.gradcheck` with `check_forward_ad=True`, `check_batched_grad=True` and
  `check_batched_forward_grad=True`, and `torch.autograd.gradgradcheck` with `check_fwd_over_rev=True`, in
  float64.
- `torch.func.jacfwd` and `torch.func.jacrev` against an independent reference, such as the operator's matrix
  for a linear op.
- `torch.func.vmap`, single and nested and over a non-leading dimension, against the unbatched call on the
  batched input.
- `torch.library.opcheck` on the raw custom op.
- `torch.compile(fullgraph=True)` without graph breaks.
