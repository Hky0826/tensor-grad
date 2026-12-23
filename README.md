# tensor-grad

[![CI](https://github.com/Hky0826/tensor-grad/actions/workflows/ci.yml/badge.svg)](https://github.com/Hky0826/tensor-grad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A Llama-style Transformer you can read from end to end:** the autograd engine, the BPE tokenizer and the model are about 1,400 lines of Python on top of NumPy. It trains small models from scratch, and it runs real pretrained ones such as SmolLM2. PyTorch is used only in the tests, as the reference.

It is meant for learning how these pieces work, not for training large models.

## Quickstart

```bash
git clone https://github.com/Hky0826/tensor-grad
cd tensor-grad
pip install -e .          # only needs NumPy
tensor-grad demo          # train a tiny model on a built-in sample, in seconds
```

Train on any UTF-8 text file, then continue a prompt:

```bash
tensor-grad train my_text.txt --out model.npz --steps 2000
tensor-grad generate model.npz --prompt "Once upon" --temperature 0.8 --top-k 40
```

Run `tensor-grad train --help` for the model size and training options.

## Run a pretrained model

```bash
tensor-grad download HuggingFaceTB/SmolLM2-135M     # about 270 MB
tensor-grad generate SmolLM2-135M --prompt "def fibonacci(n):" --temperature 0 --max-new-tokens 60
```

```text
def fibonacci(n):
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)

print(fibonacci(10))
```

Still only NumPy: the `.safetensors` weights and `tokenizer.json` are read directly in [`pretrained.py`](tensor_grad/pretrained.py). SmolLM2-135M generates about 50 tokens a second on a 4-core cloud CPU and needs about 1 GB of memory.

Other models with the plain Llama architecture load the same way, as long as they fit in memory as `float32` (4 bytes per parameter). Llama 3.1 and later use a modified position encoding that is not supported, and are refused with an error rather than run incorrectly.

## The autograd engine

```python
from tensor_grad import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
w = Tensor([[0.5], [-1.0]], requires_grad=True)

loss = ((x @ w).tanh() ** 2).mean()
loss.backward()

print(loss.item())
print(w.grad)
```

[`examples/autograd_basics.py`](examples/autograd_basics.py) fits `sin(x)` with a two-layer network using nothing but `Tensor` and `AdamW`.

Adding an operation takes a forward expression and a function that maps the output gradient to the input gradients:

```python
def exp(self) -> Tensor:
    y = np.exp(self.data)
    return Tensor._make(y, (self,), lambda g: (g * y,), "exp")
```

## Code tour

Read them in this order:

| File | What is in it |
| --- | --- |
| [`tensor_grad/tensor.py`](tensor_grad/tensor.py) | `Tensor`, broadcasting-aware reverse-mode autograd, fused softmax, RMSNorm and cross-entropy |
| [`tensor_grad/bpe.py`](tensor_grad/bpe.py) | Byte-level BPE: train, encode, decode, save and load |
| [`tensor_grad/transformer.py`](tensor_grad/transformer.py) | RoPE, causal self-attention, grouped-query attention, KV-cache, SwiGLU, sampling, checkpoints, AdamW |
| [`tensor_grad/pretrained.py`](tensor_grad/pretrained.py) | Reading Hugging Face weights and tokenizers |
| [`tensor_grad/cli.py`](tensor_grad/cli.py) | The `demo`, `train`, `download` and `generate` commands |

[ARCHITECTURE.md](ARCHITECTURE.md) has a diagram of how they fit together.

## How it is checked

```bash
pip install -e ".[dev]"
pytest
```

- Every operation, and the gradient of every model parameter, is compared with `torch.autograd` to within an absolute tolerance of `1e-5` on small test inputs. The arithmetic is `float32`, so other model sizes can differ by more in absolute terms where gradients are large.
- The `AdamW` update and gradient clipping are compared with `torch.optim.AdamW`.
- Decoding with the KV-cache is compared with recomputing the whole sequence.
- Models loaded from Hugging Face files are compared with `transformers` (logits within `1e-5` on small models), and the tokenizer with `tokenizers`. With SmolLM2-135M, 100 greedily generated tokens were identical in both. That check is not part of the test suite, because it needs the download.
- The vectorised tokenizer is compared with a naive reference implementation.

## What the KV-cache buys

Greedy generation with a 4-layer, 128-dimensional model on a CPU cloud machine:

| Sequence length | With KV-cache | Recomputing every step |
| ---: | ---: | ---: |
| 64 | 0.06 s | 0.13 s |
| 128 | 0.10 s | 0.39 s |
| 256 | 0.21 s | 1.71 s |
| 512 | 0.48 s | 12.74 s |

Timings depend on the machine; the point is how the gap grows with length.

## Limitations

- CPU and `float32` only.
- The KV-cache is for inference: no gradient flows through cached keys and values.
- One prompt is generated at a time.
- A context cannot exceed `max_seq_len`; there is no sliding window.

## License

[MIT](LICENSE)
