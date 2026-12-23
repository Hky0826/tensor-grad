"""Reverse-mode automatic differentiation over NumPy float32 arrays.

Each differentiable op computes its forward value and hands ``_make`` a closure that
maps the output gradient to one gradient per parent. ``Tensor.backward`` walks the graph
in reverse topological order, so adding an op is just a forward expression plus its
vector-Jacobian product.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

_GRAD_ENABLED = True

# Maps the gradient of an op's output to the gradient of each parent (None = not needed).
BackwardFn = Callable[[np.ndarray], Sequence["np.ndarray | None"]]


@contextmanager
def no_grad() -> Iterator[None]:
    """Disables graph construction, for inference and parameter updates."""
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


def _unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Reduces broadcasted gradient dimensions back to `target_shape`."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return np.asarray(grad, dtype=np.float32)


def _zeros(shape: tuple[int, ...]) -> np.ndarray:
    # Unlike zeros_like, np.zeros takes no physical memory until it is written to,
    # so a large model that is only used for inference does not pay for its gradients.
    return np.zeros(shape, dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class Tensor:
    """A NumPy float32 array that records the operations applied to it."""

    # Makes `ndarray <op> Tensor` defer to the reflected Tensor method
    # instead of NumPy building an object array.
    __array_ufunc__ = None

    def __init__(self, data: np.ndarray | list | float, requires_grad: bool = False) -> None:
        self.data: np.ndarray = np.asarray(data, dtype=np.float32)
        self.requires_grad: bool = bool(requires_grad)
        self.grad: np.ndarray | None = _zeros(self.shape) if self.requires_grad else None
        self._parents: tuple[Tensor, ...] = ()
        self._backward: BackwardFn | None = None
        self._op: str = ""

    @classmethod
    def _make(
        cls, data: np.ndarray, parents: tuple[Tensor, ...], backward: BackwardFn, op: str
    ) -> Tensor:
        out = cls(data)
        out._op = op
        if _GRAD_ENABLED and any(p.requires_grad for p in parents):
            out.requires_grad = True
            out.grad = _zeros(out.shape)
            out._parents = parents
            out._backward = backward
        return out

    def __repr__(self) -> str:
        op = f", op={self._op!r}" if self._op else ""
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}{op})"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def item(self) -> float:
        return float(self.data.item())

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = _zeros(self.shape)

    def _accumulate_grad(self, g: np.ndarray) -> None:
        reduced = _unbroadcast(g, self.data.shape)
        self.grad = reduced.copy() if self.grad is None else self.grad + reduced

    def _topological_order(self) -> list[Tensor]:
        # Iterative, so long chains of ops do not hit Python's recursion limit.
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif id(node) not in visited:
                visited.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents if p.requires_grad)
        return order

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Accumulates d(self)/d(leaf) into every leaf's `.grad`.

        As in PyTorch, leaf gradients add up across calls until `zero_grad()`.
        `grad` is the upstream gradient and defaults to ones.
        """
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a Tensor with requires_grad=False")
        seed = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float32)
        if seed.shape != self.data.shape:
            raise ValueError(f"grad shape {seed.shape} does not match tensor shape {self.shape}")

        order = self._topological_order()
        # Intermediate gradients belong to one backward pass only.
        for node in order:
            if node._backward is not None:
                node.grad = _zeros(node.shape)
        self._accumulate_grad(seed)

        for node in reversed(order):
            if node._backward is None or node.grad is None:
                continue
            for parent, g in zip(node._parents, node._backward(node.grad), strict=True):
                if g is not None and parent.requires_grad:
                    parent._accumulate_grad(g)

    # ----- arithmetic -----

    def __add__(self, other: Tensor | np.ndarray | float) -> Tensor:
        other = _as_tensor(other)
        return Tensor._make(self.data + other.data, (self, other), lambda g: (g, g), "add")

    __radd__ = __add__

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Tensor | np.ndarray | float) -> Tensor:
        return self + (-_as_tensor(other))

    def __rsub__(self, other: np.ndarray | float) -> Tensor:
        return (-self) + other

    def __mul__(self, other: Tensor | np.ndarray | float) -> Tensor:
        other = _as_tensor(other)
        a, b = self.data, other.data
        return Tensor._make(a * b, (self, other), lambda g: (g * b, g * a), "mul")

    __rmul__ = __mul__

    def __truediv__(self, other: Tensor | np.ndarray | float) -> Tensor:
        other = _as_tensor(other)
        a, b = self.data, other.data
        return Tensor._make(a / b, (self, other), lambda g: (g / b, -g * a / (b * b)), "div")

    def __rtruediv__(self, other: np.ndarray | float) -> Tensor:
        return _as_tensor(other) / self

    def __pow__(self, exponent: float) -> Tensor:
        x = self.data
        p = float(exponent)

        def backward(g: np.ndarray) -> tuple[np.ndarray]:
            return (np.zeros_like(x) if p == 0.0 else g * p * x ** (p - 1.0),)

        return Tensor._make(x**p, (self,), backward, "pow")

    def __matmul__(self, other: Tensor) -> Tensor:
        other = _as_tensor(other)
        if self.ndim == 1 or other.ndim == 1:
            # NumPy semantics: a 1-D operand gains a unit axis which is dropped afterwards.
            lhs = self.reshape(1, -1) if self.ndim == 1 else self
            rhs = other.reshape(-1, 1) if other.ndim == 1 else other
            out = lhs @ rhs
            shape = list(out.shape)
            if other.ndim == 1:
                del shape[-1]
            if self.ndim == 1:
                del shape[-1 if other.ndim == 1 else -2]
            return out.reshape(tuple(shape))

        a, b = self.data, other.data

        def backward(g: np.ndarray) -> list[np.ndarray | None]:
            ga = g @ np.swapaxes(b, -1, -2) if self.requires_grad else None
            gb = np.swapaxes(a, -1, -2) @ g if other.requires_grad else None
            return [ga, gb]

        return Tensor._make(a @ b, (self, other), backward, "matmul")

    def __rmatmul__(self, other: np.ndarray) -> Tensor:
        return _as_tensor(other) @ self

    # ----- shape -----

    def reshape(self, *shape: int | tuple[int, ...]) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        orig = self.shape
        return Tensor._make(
            self.data.reshape(shape), (self,), lambda g: (g.reshape(orig),), "reshape"
        )

    def transpose(self, *axes: int) -> Tensor:
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        axes = axes or tuple(reversed(range(self.ndim)))
        inverse = np.argsort([a % self.ndim for a in axes])
        return Tensor._make(
            np.transpose(self.data, axes),
            (self,),
            lambda g: (np.transpose(g, inverse),),
            "transpose",
        )

    def swapaxes(self, a: int, b: int) -> Tensor:
        axes = list(range(self.ndim))
        axes[a], axes[b] = axes[b], axes[a]
        return self.transpose(*axes)

    def __getitem__(self, key: Any) -> Tensor:
        def backward(g: np.ndarray) -> tuple[np.ndarray]:
            full = np.zeros_like(self.data)
            # add.at, not `+=`: integer-array indices may repeat.
            np.add.at(full, key, g)
            return (full,)

        return Tensor._make(self.data[key], (self,), backward, "getitem")

    # ----- reductions -----

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        shape = self.shape

        def backward(g: np.ndarray) -> tuple[np.ndarray]:
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis=axis)
            return (np.broadcast_to(g, shape),)

        total = np.sum(self.data, axis=axis, keepdims=keepdims)  # type: ignore[call-overload]
        return Tensor._make(total, (self,), backward, "sum")

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            count = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            count = int(np.prod([self.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    # ----- elementwise -----

    def exp(self) -> Tensor:
        y = np.exp(self.data)
        return Tensor._make(y, (self,), lambda g: (g * y,), "exp")

    def log(self) -> Tensor:
        x = self.data
        return Tensor._make(np.log(x), (self,), lambda g: (g / x,), "log")

    def relu(self) -> Tensor:
        positive = self.data > 0
        return Tensor._make(self.data * positive, (self,), lambda g: (g * positive,), "relu")

    def tanh(self) -> Tensor:
        y = np.tanh(self.data)
        return Tensor._make(y, (self,), lambda g: (g * (1.0 - y * y),), "tanh")

    def sigmoid(self) -> Tensor:
        y = _sigmoid(self.data)
        return Tensor._make(y, (self,), lambda g: (g * y * (1.0 - y),), "sigmoid")

    def silu(self) -> Tensor:
        x = self.data
        sig = _sigmoid(x)
        return Tensor._make(x * sig, (self,), lambda g: (g * sig * (1.0 + x * (1.0 - sig)),), "silu")

    # ----- normalisation -----

    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)

        def backward(g: np.ndarray) -> tuple[np.ndarray]:
            return (probs * (g - np.sum(g * probs, axis=axis, keepdims=True)),)

        return Tensor._make(probs, (self,), backward, "softmax")

    def rms_norm(self, weight: Tensor, eps: float = 1e-6) -> Tensor:
        """Fused RMSNorm over the last axis: `x / sqrt(mean(x^2) + eps) * weight`."""
        inv_rms = 1.0 / np.sqrt(np.mean(self.data * self.data, axis=-1, keepdims=True) + eps)
        x_norm = self.data * inv_rms
        w = weight.data

        def backward(g: np.ndarray) -> list[np.ndarray | None]:
            gx = None
            if self.requires_grad:
                gn = g * w
                gx = inv_rms * (gn - x_norm * np.mean(gn * x_norm, axis=-1, keepdims=True))
            gw = g * x_norm if weight.requires_grad else None
            return [gx, gw]

        return Tensor._make(x_norm * w, (self, weight), backward, "rms_norm")


def _as_tensor(value: Tensor | np.ndarray | float) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)


def embedding(table: Tensor, indices: np.ndarray) -> Tensor:
    """Row lookup `table[indices]`; repeated indices accumulate their gradients."""
    return table[np.asarray(indices, dtype=np.int64)]


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Fused, numerically stable mean cross-entropy of (..., vocab) logits and integer targets."""
    vocab = logits.shape[-1]
    flat_logits = logits.data.reshape(-1, vocab)
    flat_targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    n = flat_targets.shape[0]
    if n != flat_logits.shape[0]:
        raise ValueError(f"expected {flat_logits.shape[0]} targets, got {n}")
    if n and (flat_targets.min() < 0 or flat_targets.max() >= vocab):
        raise ValueError(f"targets must be in [0, {vocab})")

    shifted = flat_logits - np.max(flat_logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    rows = np.arange(n)
    loss = -np.mean(log_probs[rows, flat_targets])

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        grad = np.exp(log_probs)
        grad[rows, flat_targets] -= 1.0
        grad *= float(g) / n
        return (grad.reshape(logits.shape),)

    return Tensor._make(loss, (logits,), backward, "cross_entropy")
