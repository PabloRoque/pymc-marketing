#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""First-order linear recursion as a PyTensor Op."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.compile import optdb
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.graph.rewriting.basic import dfs_rewriter, node_rewriter
from pytensor.link.numba.dispatch.basic import (
    default_hash_key_from_props,
    numba_njit,
    register_funcify_and_cache_key,
)
from pytensor.scalar import upcast
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.rewriting.basic import register_specialize

# Numba kernels are cached on disk by key: hash this file into it, so any edit to a
# kernel invalidates the cached machine code instead of silently reusing it.
_SOURCE_HASH = sha256(Path(__file__).read_bytes()).hexdigest()


class LinearRecursion(Op):
    r"""Run :math:`s_t = a s_{t-1} + u_t` along the last axis, starting from :math:`s_{-1} = s_0`.

    ``u`` has shape ``(*batch, t)`` and ``a`` and ``s0`` have shape ``batch``. The core
    signature is ``(t),(),()->(t)``, so it can be used with ``Blockwise`` or
    ``XBlockwise``; the Op also runs a whole batch itself, stepping every series
    forward together, and a rewrite removes the ``Blockwise`` wrapper. With
    ``reverse=True`` time runs backwards, :math:`s_t = a s_{t+1} + u_t`.

    The gradient is the same recursion run in the other direction, so derivatives of
    any order are available on every backend.
    """

    __props__ = ("reverse",)
    gufunc_signature = "(t),(),()->(t)"

    def __init__(self, reverse: bool = False) -> None:
        self.reverse = reverse

    def make_node(self, u, a, s0):
        """Upcast the inputs to a common float dtype and build the node."""
        u, a, s0 = (pt.as_tensor_variable(v) for v in (u, a, s0))
        if u.type.ndim < 1 or not a.type.ndim == s0.type.ndim == u.type.ndim - 1:
            raise TypeError("expected u (*batch, t) and a, s0 with shape batch")
        dtype = upcast(u.type.dtype, a.type.dtype, s0.type.dtype)
        if not dtype.startswith("float"):
            dtype = "float64"
        u, a, s0 = (v.astype(dtype) for v in (u, a, s0))
        return Apply(self, [u, a, s0], [u.type()])

    def infer_shape(self, node, input_shapes):
        """Return the shape of ``u``, which the output shares."""
        return [input_shapes[0]]

    def perform(self, node, inputs, output_storage):
        """Run the recursion in NumPy, writing each date into the output without temporaries."""
        u, a, s0 = inputs
        n = u.shape[-1]
        # time-major buffer, so each date is one contiguous row
        out = np.empty((n, *u.shape[:-1]), dtype=node.outputs[0].type.dtype)
        u_tm = np.moveaxis(u, -1, 0)
        prev = s0
        for t in range(n - 1, -1, -1) if self.reverse else range(n):
            row = out[t, ...]  # a view even when there is no batch
            np.multiply(a, prev, out=row)
            row += u_tm[t, ...]
            prev = row
        output_storage[0][0] = np.moveaxis(out, 0, -1)

    def pullback(self, inputs, outputs, cotangents):
        """Return the vector-Jacobian product, using the reversed recursion."""
        _u, a, s0 = inputs
        (s,) = outputs
        (g,) = cotangents
        lam = LinearRecursion(not self.reverse)(g, a, pt.zeros_like(s0))
        if self.reverse:  # s[t] depends on s[t + 1]; s0 feeds the last date
            a_bar = (lam[..., :-1] * s[..., 1:]).sum(-1) + lam[..., -1] * s0
            lam_first = lam[..., -1]
        else:
            a_bar = (lam[..., 1:] * s[..., :-1]).sum(-1) + lam[..., 0] * s0
            lam_first = lam[..., 0]
        return [lam, a_bar, a * lam_first]


@register_specialize
@node_rewriter([Blockwise])
def local_blockwise_linear_recursion(fgraph, node):
    """Drop the Blockwise wrapper: LinearRecursion runs the whole batch itself."""
    if not isinstance(node.op.core_op, LinearRecursion):
        return None
    u, a, s0 = node.inputs
    shape = node.outputs[0].shape
    u = pt.broadcast_to(u, shape)
    a, s0 = pt.broadcast_to(a, shape[:-1]), pt.broadcast_to(s0, shape[:-1])
    return [node.op.core_op(u, a, s0)]


@register_funcify_and_cache_key(LinearRecursion)
def _numba_funcify_linear_recursion(op, node, **kwargs):
    reverse = op.reverse
    dtype = np.dtype(node.outputs[0].type.dtype)
    ndim = node.inputs[0].type.ndim
    to_time_major = (ndim - 1, *range(ndim - 1))
    from_time_major = (*range(1, ndim), 0)

    @numba_njit
    def linear_recursion(u, a, s0):
        # Time-major rows, so each date updates every series from contiguous memory; the
        # transpose is free when u already sits in memory with time first. Each row is
        # computed from the previous one, so there is no separate state to carry.
        u_tb = np.ascontiguousarray(np.transpose(u, to_time_major))
        n = u_tb.shape[0]
        b = u_tb.size // n if n else 0
        u_2d = u_tb.reshape((n, b))
        coef = np.ascontiguousarray(a).reshape(b)
        init = np.ascontiguousarray(s0).reshape(b)
        out_2d = np.empty((n, b), dtype=dtype)
        if n:
            first = n - 1 if reverse else 0
            for i in range(b):
                out_2d[first, i] = coef[i] * init[i] + u_2d[first, i]
        for step in range(1, n):
            t = n - 1 - step if reverse else step
            p = t + 1 if reverse else t - 1
            for i in range(b):
                out_2d[t, i] = coef[i] * out_2d[p, i] + u_2d[t, i]
        return np.transpose(out_2d.reshape(u_tb.shape), from_time_major)

    cache_key = default_hash_key_from_props(
        op, dtype=str(dtype), ndim=ndim, source=_SOURCE_HASH
    )
    return linear_recursion, cache_key


@node_rewriter([LinearRecursion, Blockwise])
def linear_recursion_to_scan(fgraph, node):
    """Express the recursion as a Scan, which the JAX backend lowers to ``jax.lax.scan``."""
    op = node.op.core_op if isinstance(node.op, Blockwise) else node.op
    if not isinstance(op, LinearRecursion):
        return None
    u, a, s0 = node.inputs
    batch_ndim = u.type.ndim - 1
    a = pt.broadcast_to(a, u.shape[:-1])
    s0 = pt.broadcast_to(s0, u.shape[:-1])
    states = pytensor.scan(
        lambda u_t, state, coef: coef * state + u_t,
        sequences=[pt.moveaxis(u, -1, 0)],
        outputs_info=[s0],
        non_sequences=[a],
        go_backwards=op.reverse,
        return_updates=False,
    )
    if op.reverse:
        states = states[::-1]
    out = pt.moveaxis(states, 0, -1) if batch_ndim else states
    return [out.astype(node.outputs[0].type.dtype)]


optdb.register(
    "jax_linear_recursion_to_scan",
    dfs_rewriter(linear_recursion_to_scan),
    "jax",
    position=0.9,  # before canonicalize, so the Scan rewrites tidy the new Scan
)
