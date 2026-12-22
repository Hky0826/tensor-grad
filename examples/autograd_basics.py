"""Fit y = sin(x) with a two-layer network using only the autograd engine.

Run with:  python examples/autograd_basics.py
"""

import numpy as np

from tensor_grad import AdamW, Tensor

rng = np.random.default_rng(0)
x = Tensor(np.linspace(-np.pi, np.pi, 128).reshape(-1, 1))
y = Tensor(np.sin(x.data))


def param(*shape: int) -> Tensor:
    return Tensor(rng.normal(0.0, 0.5, size=shape), requires_grad=True)


w1, b1, w2, b2 = param(1, 32), param(32), param(32, 1), param(1)
opt = AdamW([w1, b1, w2, b2], lr=2e-2, weight_decay=0.0)

for step in range(1, 401):
    prediction = (x @ w1 + b1).tanh() @ w2 + b2
    loss = ((prediction - y) ** 2).mean()

    for p in opt.params:
        p.zero_grad()
    loss.backward()
    opt.step()

    if step % 100 == 0:
        print(f"step {step}: mean squared error {loss.item():.5f}")
