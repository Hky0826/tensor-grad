from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np

_GRAD_ENABLED = True


@contextmanager
def no_grad() -> Iterator[None]:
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
    return grad.astype(np.float32, copy=False)


class Tensor:
    """Reverse-mode automatic differentiation Tensor backed by NumPy float32 arrays."""

    def __init__(
        self,
        data: np.ndarray | list | float | int,
        requires_grad: bool = False,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        arr = np.asarray(data, dtype=np.float32)
        self.data: np.ndarray = arr
        self.requires_grad: bool = bool(requires_grad and _GRAD_ENABLED)
        self.grad: np.ndarray | None = (
            np.zeros_like(arr, dtype=np.float32) if self.requires_grad else None
        )
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Tensor] = set(_children) if self.requires_grad else set()
        self._op: str = _op

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = np.zeros_like(self.data, dtype=np.float32)

    def _accumulate_grad(self, g: np.ndarray) -> None:
        if not self.requires_grad:
            return
        reduced = _unbroadcast(g, self.data.shape)
        if self.grad is None:
            self.grad = reduced.copy()
        else:
            self.grad = self.grad + reduced

    def backward(self, grad: np.ndarray | None = None) -> None:
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a Tensor with requires_grad=False")
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(v: Tensor) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = (
            np.ones_like(self.data, dtype=np.float32)
            if grad is None
            else np.asarray(grad, dtype=np.float32)
        )
        for node in reversed(topo):
            node._backward()

    def __add__(self, other: Tensor | float | int) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data + other_t.data, requires_grad=req, _children=(self, other_t), _op="add")

        def _bw() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad)
            other_t._accumulate_grad(out.grad)

        out._backward = _bw
        return out

    def __radd__(self, other: float | int) -> Tensor:
        return self.__add__(other)

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Tensor | float | int) -> Tensor:
        return self + (-other if isinstance(other, Tensor) else -float(other))

    def __rsub__(self, other: float | int) -> Tensor:
        return (-self) + other

    def __mul__(self, other: Tensor | float | int) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data * other_t.data, requires_grad=req, _children=(self, other_t), _op="mul")

        def _bw() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad * other_t.data)
            other_t._accumulate_grad(out.grad * self.data)

        out._backward = _bw
        return out

    def __rmul__(self, other: float | int) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other: Tensor | float | int) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        req = self.requires_grad or other_t.requires_grad
        out = Tensor(self.data / other_t.data, requires_grad=req, _children=(self, other_t), _op="div")

        def _bw() -> None:
            if out.grad is None:
                return
            self._accumulate_grad(out.grad / other_t.data)
            other_t._accumulate_grad(-out.grad * self.data / (other_t.data ** 2))

        out._backward = _bw
        return out

    def __matmul__(self, other: Tensor) -> Tensor:
        req = self.requires_grad or other.requires_grad
        out = Tensor(self.data @ other.data, requires_grad=req, _children=(self, other), _op="matmul")

        def _bw() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(out.grad @ np.swapaxes(other.data, -1, -2))
            if other.requires_grad:
                other._accumulate_grad(np.swapaxes(self.data, -1, -2) @ out.grad)

        out._backward = _bw
        return out

    def reshape(self, *shape: int) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        orig_shape = self.data.shape
        out = Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad, _children=(self,), _op="reshape")

        def _bw() -> None:
            if out.grad is not None:
                self._accumulate_grad(out.grad.reshape(orig_shape))

        out._backward = _bw
        return out

    def transpose(self, *axes: int) -> Tensor:
        inv_axes = np.argsort(axes)
        out = Tensor(
            np.transpose(self.data, axes),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="transpose",
        )

        def _bw() -> None:
            if out.grad is not None:
                self._accumulate_grad(np.transpose(out.grad, inv_axes))

        out._backward = _bw
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="sum",
        )

        def _bw() -> None:
            if out.grad is None:
                return
            g = out.grad
            if not keepdims and axis is not None:
                axes = (axis,) if isinstance(axis, int) else axis
                for ax in sorted(a if a >= 0 else self.data.ndim + a for a in axes):
                    g = np.expand_dims(g, axis=ax)
            self._accumulate_grad(np.broadcast_to(g, self.data.shape).astype(np.float32))

        out._backward = _bw
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        denom = self.data.size if axis is None else (
            self.data.shape[axis] if isinstance(axis, int) else int(np.prod([self.data.shape[a] for a in axis]))
        )
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / float(denom))

    def silu(self) -> Tensor:
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.data, -40.0, 40.0)))
        out = Tensor(self.data * sig, requires_grad=self.requires_grad, _children=(self,), _op="silu")

        def _bw() -> None:
            if out.grad is not None:
                grad_silu = sig * (1.0 + self.data * (1.0 - sig))
                self._accumulate_grad(out.grad * grad_silu)

        out._backward = _bw
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)
        out = Tensor(probs, requires_grad=self.requires_grad, _children=(self,), _op="softmax")

        def _bw() -> None:
            if out.grad is None:
                return
            dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
            self._accumulate_grad(probs * (out.grad - dot))

        out._backward = _bw
        return out

    def rms_norm(self, weight: Tensor, eps: float = 1e-6) -> Tensor:
        ms = np.mean(self.data * self.data, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + eps)
        x_norm = self.data * inv_rms
        out_data = x_norm * weight.data
        req = self.requires_grad or weight.requires_grad
        out = Tensor(out_data, requires_grad=req, _children=(self, weight), _op="rms_norm")

        def _bw() -> None:
            if out.grad is None:
                return
            if weight.requires_grad:
                weight._accumulate_grad(out.grad * x_norm)
            if self.requires_grad:
                dx_norm = out.grad * weight.data
                d_mean = np.mean(dx_norm * x_norm, axis=-1, keepdims=True)
                dx = inv_rms * (dx_norm - x_norm * d_mean)
                self._accumulate_grad(dx)

        out._backward = _bw
        return out


def embedding(table: Tensor, indices: np.ndarray) -> Tensor:
    idx = np.asarray(indices, dtype=np.int64)
    out = Tensor(table.data[idx], requires_grad=table.requires_grad, _children=(table,), _op="embedding")

    def _bw() -> None:
        if out.grad is None or not table.requires_grad:
            return
        g_table = np.zeros_like(table.data, dtype=np.float32)
        np.add.at(g_table, idx, out.grad)
        table._accumulate_grad(g_table)

    out._backward = _bw
    return out


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Fused numerically stable cross-entropy over (..., vocab_size) logits and integer targets."""
    flat_logits = logits.data.reshape(-1, logits.data.shape[-1])
    flat_targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    n = flat_targets.shape[0]

    shifted = flat_logits - np.max(flat_logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp
    probs = np.exp(log_probs)
    loss_val = -np.mean(log_probs[np.arange(n), flat_targets])

    out = Tensor(loss_val, requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

    def _bw() -> None:
        if out.grad is None or not logits.requires_grad:
            return
        grad_flat = probs.copy()
        grad_flat[np.arange(n), flat_targets] -= 1.0
        grad_flat *= float(out.grad) / float(n)
        logits._accumulate_grad(grad_flat.reshape(logits.data.shape))

    out._backward = _bw
    return out
