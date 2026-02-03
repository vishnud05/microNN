# MicroNN — Educational Neural Network Library

MicroNN is a small, educational neural-network library implemented to explore how automatic differentiation, backpropagation, and basic optimizers work. This is an experimental learning project — it is not production-ready and is intentionally minimal, inspired by the design patterns of PyTorch to make the API familiar.

This README documents the project end-to-end: purpose, structure, usage, developer workflow (with `uv`), key APIs, provided examples, limitations, and recommended next steps.

---

## Project Goals

- Implement a minimal autograd `Value` type with backward propagation.
- Provide a `Module` base class (PyTorch-style) with automatic parameter tracking and `zero_grad()`.
- Build simple layers (`Neuron`, `Linear`, `MLP`) and a `Sequential` container.
- Provide common activation helpers (as both functional API and module wrappers).
- Implement common loss functions and optimizers (MSE, MAE, Huber, BCE, CrossEntropy; SGD, Adam, RMSprop) so you can run basic training loops.
- Keep the code pedagogical and easy to read — for learning and experimentation.

> Note: This library is intentionally simplified for educational purposes. It does not match PyTorch performance, API completeness, or numerical robustness.

---

## Quick Links

- Code entry points:
  - Core autograd: `src/core/Value.py`
  - Module system: `src/micronn/nn/module.py`
  - Layers & models: `src/micronn/nn/nn.py` (Neuron/Linear/MLP)
  - Sequential container: `src/micronn/nn/sequential.py`
  - Activations: `src/micronn/activation/activation.py` and `src/micronn/activation/__init__.py`
  - Losses: `src/micronn/nn/loss.py`
  - Optimizers: `src/micronn/nn/optimizer.py`
  - Examples: `examples/module_demo.py`, `examples/activation_demo.py`, `examples/loss_optimizer_demo.py`

(See the `src/` and `examples/` directories for full source and runnable demos.)

---

## Installation (recommended: `uv`)

This project uses `uv` to manage Python versions and dependencies. If you already created a `uv` environment, skip to "Use the project".

1. Install `uv` (if missing):

```powershell
pip install uv
# or the installer script
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

2. Initialize / sync the project (from repository root):

```powershell
cd C:\Users\vishn\Vishnu\dev\builds\microNN
uv init --lib            # only if you haven't already initialized the project with uv
uv python pin 3.12       # or the Python version you want to use
uv add numpy graphviz    # example: installs numpy and graphviz into uv-managed environment
uv sync                  # install packages listed in pyproject.toml
```

Notes:

- `uv add <pkg>` updates your `pyproject.toml` and lockfile. Prefer `uv add` over plain `pip install`.
- Use `uv run` to execute scripts inside the uv-managed environment (no manual activation needed):

```powershell
uv run python examples/module_demo.py
```

---

## Quick Start — Running Examples

Run the simple module demo (shows `Module`, `zero_grad`, `Sequential`):

```powershell
uv run python examples/module_demo.py
```

Run the activation examples (functional vs module wrappers):

```powershell
uv run python examples/activation_demo.py
```

Run the loss & optimizer demos (training loop examples):

```powershell
uv run python examples/loss_optimizer_demo.py
```

Each example prints outputs and demonstrates core APIs.

---

## Key Concepts and API

This section summarizes the main APIs and how they relate.

### `Value` (core.autograd)

- File: `src/core/Value.py`
- Represents a scalar with a `.data` (numpy float64) and `.grad` (numpy float64).
- Supports arithmetic operators (`+`, `-`, `*`, `/`, `**`) and `exp()` / `abs()`.
- `Value.backward()` builds a topological ordering and calls stored backward functions to populate `.grad`.

Purpose: teach how computational graphs are built and how gradients propagate through operations.

### `Module` base class

- File: `src/micronn/nn/module.py`
- Behaves like a small `nn.Module`:
  - `__setattr__` registers `Value` instances as parameters and `Module` instances as submodules automatically.
  - `parameters()` returns a flat list of all `Value` parameters in the module tree.
  - `zero_grad()` resets all parameter gradients to zero.
  - `forward()` to be implemented by subclasses; `__call__()` invokes `forward()`.

Usage example:

```python
from micronn.nn import Module, Linear
class MyNet(Module):
    def __init__(self):
        super().__init__()
        self.fc = Linear(10, 5)  # automatically tracked
    def forward(self, x):
        return self.fc(x)
```

### Layers & Models

- File: `src/micronn/nn/nn.py`
- Provided primitives:
  - `Neuron`, `Linear` (fully-connected), `MLP`
- `Sequential` container in `src/micronn/nn/sequential.py` stacks `Module` instances in order and calls them sequentially.

Activation options:

- Functional API via the `activation` singleton: e.g. `activation.relu(x)` returns `Value` or list of `Value`.
- Module wrappers for use inside `Sequential`: `ReLU()`, `Tanh()`, `Sigmoid()` — these are `Module` subclasses that call the functional activation internally.

This dual API makes it easy to use activations either inline or as layers in `Sequential`.

### Loss Functions

- File: `src/micronn/nn/loss.py`
- Implemented losses (class + functional alias):
  - `MSELoss` / `mse_loss` (regression)
  - `MAELoss` / `mae_loss` (robust regression)
  - `HuberLoss` / `huber_loss` (smooth L1)
  - `BCELoss` / `bce_loss` (binary cross entropy; expects sigmoid outputs)
  - `CrossEntropyLoss` / `cross_entropy_loss` (multi-class; accepts logits)

Losses accept both single `Value` or lists of `Value` where appropriate.

### Optimizers

- File: `src/micronn/nn/optimizer.py`
- Implemented optimizers:
  - `SGD` (with optional momentum and weight decay)
  - `Adam` (with bias correction)
  - `RMSprop`

Each optimizer accepts `model.parameters()` and exposes `zero_grad()` and `step()`.

Example training step:

```python
loss = loss_fn(pred, target)
optimizer.zero_grad()   # or model.zero_grad()
loss.backward()
optimizer.step()
```

---

## Project Structure (important files)

- `pyproject.toml` — project metadata and `uv`-managed dependencies
- `src/core/Value.py` — scalar `Value` + autograd implementation
- `src/micronn/nn/module.py` — `Module` base class
- `src/micronn/nn/sequential.py` — `Sequential` container
- `src/micronn/nn/nn.py` — Neuron / Linear / MLP implementations
- `src/micronn/activation/activation.py` — activation functions + module wrappers
- `src/micronn/nn/loss.py` — loss functions
- `src/micronn/nn/optimizer.py` — optimizers
- `examples/` — runnable demos (module_demo, activation_demo, loss_optimizer_demo)
- `docs/` — additional guides and notes

---

## Limitations & Important Notes

- Numerical stability, broadcasting, GPU acceleration, batched operations, autograd for vector/tensor types, and many important features are intentionally omitted.
- The library uses scalar `Value` objects and lists of `Value` for vectors; it is not optimized for real datasets or heavy training.
- The `Value` class arithmetic is simplified and does not cover all corner cases (complex-valued gradients, non-integer exponent gradients, etc.).
- Losses and optimizers are basic and meant for teaching — treat results as illustrative, not production-grade.

Be careful when using with large learning rates — the examples are small, and numerical overflow is possible.

---

## Development & Contributing

If you want to extend the project, here are sensible next steps:

- Add batched `Tensor`/ndarray support (vectorized operations using NumPy)
- Improve `Value` gradients and edge cases (non-integer exponents, safe logs, clamping)
- Add parameter initialization strategies (Xavier, He)
- Add more activations and layer types (Conv, BatchNorm)
- Implement save/load for parameters
- Add unit tests for all core features

Style notes for contributors:

- Keep code explicit and pedagogical — prefer clarity over cleverness
- Add examples in `examples/` demonstrating new features
- Update `docs/` with usage and theory notes

---

## How to run the tests/examples (recap)

```powershell
# From repo root
uv sync
uv run python examples/module_demo.py
uv run python examples/activation_demo.py
uv run python examples/loss_optimizer_demo.py
```

---

## License & Attribution

This repository is the author's personal learning project. Use it freely for learning or reference. If you republish or reuse materials, please attribute the original author.

---

## Final words

`MicroNN` is a compact, hands-on environment to understand how autodiff, backpropagation, modules, and simple optimizers tie together. It is intentionally minimal — the goal is learning, not replacement of existing frameworks. If you'd like, I can help:

- Add unit tests for core components
- Implement a simple `Tensor` type backed by NumPy for vectorized operations
- Add a small tutorial notebook showing step-by-step backprop through a tiny MLP

If you want any of those next, tell me which and I will implement it.
