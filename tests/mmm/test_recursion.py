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
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytensor.xtensor as ptx
import pytest
from pytensor.gradient import verify_grad
from pytensor.graph import rewrite_graph
from pytensor.tensor.blockwise import Blockwise

from pymc_marketing.mmm.recursion import LinearRecursion
from pymc_marketing.mmm.transformers import (
    ConvMode,
    batched_convolution,
    geometric_adstock,
)

LOWER = ("lower_xtensor", "canonicalize", "stabilize")
BACKENDS = [
    "FAST_RUN",
    "NUMBA",
    pytest.param("JAX", marks=pytest.mark.filterwarnings("ignore")),
]


def _reference_recursion(u, a, s0, reverse):
    out = np.empty_like(u)
    state = s0
    for t in range(len(u) - 1, -1, -1) if reverse else range(len(u)):
        state = a * state + u[t]
        out[t] = state
    return out


@pytest.mark.parametrize("mode", BACKENDS)
@pytest.mark.parametrize("reverse", [False, True])
def test_linear_recursion_matches_reference(mode, reverse) -> None:
    if mode in ("NUMBA", "JAX"):
        pytest.importorskip(mode.lower())
    rng = np.random.default_rng(0)
    u, a, s0 = rng.normal(size=(3, 9)), rng.uniform(size=3), rng.normal(size=3)
    ut, at, s0t = (
        pt.tensor("u", shape=(3, 9)),
        pt.tensor("a", shape=(3,)),
        pt.tensor("s0", shape=(3,)),
    )
    out = Blockwise(LinearRecursion(reverse))(ut, at, s0t)
    outputs = [out, *pt.grad((out**2).sum(), [ut, at, s0t])]
    got = pytensor.function([ut, at, s0t], outputs, mode=mode)(u, a, s0)
    want = pytensor.function([ut, at, s0t], outputs, mode="FAST_COMPILE")(u, a, s0)
    expected = [_reference_recursion(u[i], a[i], s0[i], reverse) for i in range(3)]
    np.testing.assert_allclose(got[0], expected, rtol=1e-12)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_linear_recursion_gradient_matches_finite_differences(reverse) -> None:
    rng = np.random.default_rng(1)
    verify_grad(
        LinearRecursion(reverse),
        [rng.normal(size=6), np.array(0.7), np.array(0.3)],
        rng=np.random.default_rng(2),
    )


def _convolution_adstock(x, alpha, l_max, dim, normalize, mode):
    """The convolution formulation geometric_adstock used before the recursion."""
    lags = ptx.as_xtensor(pt.arange(l_max, dtype="float64"), dims=("lag",))
    w = ptx.math.power(alpha, lags)
    w = w / w.sum(dim="lag") if normalize else w
    return batched_convolution(x, w, dim=dim, kernel_dim="lag", mode=mode)


@pytest.mark.parametrize("mode", list(ConvMode))
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("l_max", [1, 2, 5, 30])  # 30 is longer than the series
@pytest.mark.parametrize("alpha_dims", [(), ("channel",), ("geo",), ("geo", "channel")])
def test_geometric_adstock_matches_convolution(
    mode, normalize, l_max, alpha_dims
) -> None:
    rng = np.random.default_rng(3)
    sizes = {"geo": 2, "date": 20, "channel": 3}
    x_val = rng.exponential(size=(2, 20, 3))
    alpha_val = rng.uniform(0.05, 0.95, size=tuple(sizes[d] for d in alpha_dims))
    x_t, alpha_t = pt.tensor3("x"), pt.tensor("alpha", shape=(None,) * len(alpha_dims))
    x = ptx.as_xtensor(x_t, dims=("geo", "date", "channel"))
    alpha = ptx.as_xtensor(alpha_t, dims=alpha_dims)

    new = geometric_adstock(
        x, alpha, l_max=l_max, dim="date", normalize=normalize, mode=mode
    )
    old = _convolution_adstock(x, alpha, l_max, "date", normalize, mode)
    assert new.dims == old.dims

    outs = []
    for y in (new, old):
        y = rewrite_graph(y.values, include=LOWER)
        loss = (y * np.linspace(0.5, 1.5, 20)).sum()
        # with l_max=1 the output does not depend on alpha, so canonicalize removes it
        grads = pt.grad(loss, [x_t, alpha_t], disconnected_inputs="ignore")
        fn = pytensor.function([x_t, alpha_t], [y, *grads], mode="FAST_COMPILE")
        outs.append(fn(x_val, alpha_val))
    for got, want in zip(*outs, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mode", list(ConvMode))
def test_geometric_adstock_second_derivative_matches_convolution(mode) -> None:
    x = ptx.as_xtensor(
        pt.as_tensor(np.random.default_rng(4).exponential(size=(25, 2))),
        dims=("date", "channel"),
    )
    alpha = pt.vector("alpha")
    alpha_x = ptx.as_xtensor(alpha, dims=("channel",))
    hessians = []
    for fn in (geometric_adstock, _convolution_adstock):
        y = fn(x, alpha_x, l_max=6, dim="date", normalize=True, mode=mode)
        loss = (rewrite_graph(y.values, include=LOWER) ** 2).sum()
        hessians.append(
            pytensor.function([alpha], pt.hessian(loss, alpha))(np.array([0.3, 0.8]))
        )
    np.testing.assert_allclose(*hessians, rtol=1e-10)


@pytest.mark.parametrize("alpha_val", [1e-12, 1.0])
def test_geometric_adstock_gradient_finite_at_alpha_bounds(alpha_val) -> None:
    x = ptx.as_xtensor(
        pt.as_tensor(np.random.default_rng(5).exponential(size=12)), dims=("date",)
    )
    alpha = pt.scalar("alpha")
    for mode in ConvMode:
        y = geometric_adstock(
            x, ptx.as_xtensor(alpha), l_max=4, dim="date", normalize=True, mode=mode
        )
        y = rewrite_graph(y.values, include=LOWER)
        value, grad = pytensor.function([alpha], [y, pt.grad(y.sum(), alpha)])(
            alpha_val
        )
        assert np.all(np.isfinite(value)) and np.isfinite(grad)


@pytest.mark.parametrize("backend", ["NUMBA", "JAX"])
def test_geometric_adstock_backends_match(backend) -> None:
    pytest.importorskip(backend.lower())
    rng = np.random.default_rng(6)
    # Static shapes, as PyMC's JAX samplers see them after replacing shared data by constants.
    inputs = [pt.tensor("x", shape=(2, 15, 3)), pt.tensor("alpha", shape=(3,))]
    x = ptx.as_xtensor(inputs[0], dims=("geo", "date", "channel"))
    alpha = ptx.as_xtensor(inputs[1], dims=("channel",))
    y = geometric_adstock(
        x, alpha, l_max=8, dim="date", normalize=True, mode=ConvMode.Overlap
    )
    y = rewrite_graph(y.values, include=LOWER)
    outputs = [y, *pt.grad((y**2).sum(), inputs)]
    values = (rng.exponential(size=(2, 15, 3)), rng.uniform(size=3))
    got = pytensor.function(inputs, outputs, mode=backend)(*values)
    want = pytensor.function(inputs, outputs, mode="FAST_RUN")(*values)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("alpha_val", [0.9, 0.999, 1.0])
def test_geometric_adstock_float32_close_to_float64(alpha_val) -> None:
    """The recursion runs in float64 inside, so float32 inputs keep float32-level accuracy near alpha=1."""
    x_val = np.random.default_rng(7).exponential(size=(131, 2))
    results = {}
    for dtype in ("float32", "float64"):
        x_t, alpha_t = (
            pt.tensor("x", shape=(131, 2), dtype=dtype),
            pt.tensor("alpha", shape=(2,), dtype=dtype),
        )
        y = geometric_adstock(
            ptx.as_xtensor(x_t, dims=("date", "channel")),
            ptx.as_xtensor(alpha_t, dims=("channel",)),
            l_max=12,
            dim="date",
            normalize=True,
        )
        assert y.type.dtype == dtype
        y = rewrite_graph(y.values, include=LOWER)
        fn = pytensor.function(
            [x_t, alpha_t], [y, pt.grad(y.sum(), alpha_t)], mode="FAST_COMPILE"
        )
        results[dtype] = fn(x_val.astype(dtype), np.full(2, alpha_val, dtype=dtype))
    for got, want in zip(results["float32"], results["float64"], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5)
