"""Forward and gradient parity of every op against torch.autograd."""

import numpy as np
import pytest

from tensor_grad import Tensor, cross_entropy, embedding, no_grad

torch = pytest.importorskip("torch")
F = torch.nn.functional

ATOL = 1e-5


def check(ours_fn, torch_fn, *arrays):
    """Runs both functions on the same inputs and compares output and input gradients."""
    ours = [Tensor(a, requires_grad=True) for a in arrays]
    theirs = [torch.tensor(np.asarray(a, dtype=np.float32), requires_grad=True) for a in arrays]
    y, ty = ours_fn(*ours), torch_fn(*theirs)
    assert y.shape == tuple(ty.shape)
    np.testing.assert_allclose(y.data, ty.detach().numpy(), atol=ATOL, rtol=0)
    seed = np.random.default_rng(0).normal(size=y.shape).astype(np.float32)
    y.backward(seed)
    ty.backward(torch.tensor(seed))
    for o, t in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(o.grad, t.grad.numpy(), atol=ATOL, rtol=0)


def arr(*shape, low=None, high=None):
    rng = np.random.default_rng(len(shape) * 101 + sum(shape))
    if low is None:
        return rng.normal(size=shape).astype(np.float32)
    return rng.uniform(low, high, size=shape).astype(np.float32)


BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
}


@pytest.mark.parametrize("name", BINARY)
@pytest.mark.parametrize("shapes", [((3, 4), (3, 4)), ((2, 3, 4), (4,)), ((3, 1), (1, 4))])
def test_binary_ops_with_broadcasting(name, shapes):
    fn = BINARY[name]
    check(fn, fn, arr(*shapes[0]), arr(*shapes[1], low=0.5, high=2.0))


UNARY = {
    "neg": (lambda x: -x, lambda x: -x),
    "scalar_ops": (lambda x: (2.0 - x) * 3.0 + 1.0, lambda x: (2.0 - x) * 3.0 + 1.0),
    "rtruediv": (lambda x: 2.0 / x, lambda x: 2.0 / x),
    "pow": (lambda x: x**3, lambda x: x**3),
    "pow_half": (lambda x: x**0.5, lambda x: x**0.5),
    "exp": (lambda x: x.exp(), torch.exp),
    "log": (lambda x: x.log(), torch.log),
    "relu": (lambda x: (x - 1.0).relu(), lambda x: F.relu(x - 1.0)),
    "tanh": (lambda x: x.tanh(), torch.tanh),
    "sigmoid": (lambda x: x.sigmoid(), torch.sigmoid),
    "silu": (lambda x: x.silu(), F.silu),
    "softmax": (lambda x: x.softmax(axis=-1), lambda x: torch.softmax(x, dim=-1)),
    "softmax_axis0": (lambda x: x.softmax(axis=0), lambda x: torch.softmax(x, dim=0)),
    "sum": (lambda x: x.sum(), lambda x: x.sum()),
    "sum_axis": (lambda x: x.sum(axis=1), lambda x: x.sum(dim=1)),
    "sum_axes": (lambda x: x.sum(axis=(0, -1)), lambda x: x.sum(dim=(0, -1))),
    "mean_keepdims": (
        lambda x: x.mean(axis=-1, keepdims=True),
        lambda x: x.mean(dim=-1, keepdim=True),
    ),
    "reshape": (lambda x: x.reshape(6, -1), lambda x: x.reshape(6, -1)),
    "transpose": (lambda x: x.transpose(2, 0, 1), lambda x: x.permute(2, 0, 1)),
    "transpose_default": (lambda x: x.transpose(), lambda x: x.permute(2, 1, 0)),
    "slice": (lambda x: x[1:, :, ::2], lambda x: x[1:, :, ::2]),
    "repeated_index": (
        lambda x: x[np.array([0, 0, 1])],
        lambda x: x[torch.tensor([0, 0, 1])],
    ),
}


@pytest.mark.parametrize("name", UNARY)
def test_unary_ops(name):
    ours, theirs = UNARY[name]
    check(ours, theirs, arr(2, 3, 4, low=0.2, high=2.0))


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [((3, 4), (4, 5)), ((2, 3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5)), ((4,), (4, 5)),
     ((3, 4), (4,)), ((4,), (4,)), ((2, 3, 4), (4,))],
)
def test_matmul(a_shape, b_shape):
    check(lambda a, b: a @ b, lambda a, b: a @ b, arr(*a_shape), arr(*b_shape))


def test_rms_norm():
    def reference(x, w):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * w

    check(lambda x, w: x.rms_norm(w), reference, arr(2, 3, 8), arr(8, low=0.5, high=1.5))


def test_embedding_accumulates_repeated_indices():
    idx = np.array([[1, 3, 1], [0, 1, 4]])
    check(lambda t: embedding(t, idx), lambda t: t[torch.tensor(idx)], arr(5, 4))


def test_cross_entropy():
    targets = np.array([[1, 4, 2], [5, 0, 3]])
    check(
        lambda x: cross_entropy(x, targets),
        lambda x: F.cross_entropy(x.reshape(-1, 6), torch.tensor(targets).reshape(-1)),
        arr(2, 3, 6),
    )


@pytest.mark.parametrize("bad", [-1, 6])
def test_cross_entropy_rejects_out_of_range_targets(bad):
    with pytest.raises(ValueError):
        cross_entropy(Tensor(np.zeros((1, 6))), np.array([bad]))


def test_reused_nodes():
    def graph(x):
        y = x * x
        return (y + y * x + x).sum()

    check(graph, graph, arr(3, 3))


def test_leaf_gradients_accumulate_across_backward_calls():
    x = Tensor([1.0, 2.0], requires_grad=True)
    hidden = x * 3.0
    loss = (hidden * hidden).sum()
    loss.backward()
    first = x.grad.copy()
    loss.backward()
    np.testing.assert_allclose(x.grad, 2 * first)


def test_deep_graph_does_not_hit_recursion_limit():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(20_000):
        y = y + 1.0
    y.backward()
    assert x.grad == 1.0


def test_numpy_array_on_the_left_returns_a_tensor():
    x = Tensor(np.ones((2, 2)), requires_grad=True)
    for out in (np.ones((2, 2)) * x, np.ones((2, 2)) + x, np.ones((2, 2)) @ x):
        assert isinstance(out, Tensor)
        assert out.requires_grad


def test_no_grad_builds_no_graph():
    with no_grad():
        param = Tensor([1.0], requires_grad=True)
        out = param * 2.0
    assert not out.requires_grad
    # A leaf created inside no_grad() is still trainable afterwards, as in PyTorch.
    assert param.requires_grad
