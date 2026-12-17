# Course 16 — Introduction to Deep Learning with PyTorch

*Part 4: Deep learning and computer vision · My version of DataCamp's "Introduction to Deep Learning with PyTorch"*

| | |
|---|---|
| Time | 8–10 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1 (train/test, metrics, scaling) and Course 3, Chapter 2 (loss functions — you trained a model by minimizing a loss by hand) |
| You'll use | PyTorch, TorchMetrics, scikit-learn, NumPy, pandas, matplotlib |
| You'll finish with | A neural network vs. XGBoost comparison on tabular data, in its own Git repo |

---

## How to use this course

Same structure as before. Deep learning uses **neural networks**: many simple layers stacked together, trained by gradient descent. You've already met every core idea — a linear layer is logistic regression's weighted sum (Course 3), a loss function measures error, and training minimizes it. PyTorch is the library that lets you build and train these models flexibly; it's the most widely used deep-learning framework in research and increasingly in industry.

### Setup

```bash
pip install torch torchmetrics scikit-learn pandas matplotlib
```

Everything in this course runs on a laptop CPU in seconds. GPUs matter for big models and images (Course 17 and beyond).

### Datasets

All from scikit-learn, so nothing to download:

- **Breast cancer** — binary classification (in place of DataCamp's water-potability data; same kind of task).
- **Wine** — three-class classification.
- **Diabetes** — regression.
- **Digits** — 8×8 handwritten digit images, for transfer learning.

### Learning goals

By the end of this course you can:

- Create and manipulate **tensors**, and explain how they relate to NumPy arrays.
- Build networks from **linear layers** and **activation functions**, and count their **parameters**.
- Choose output activations and **loss functions** for binary, multi-class and regression problems.
- Explain **backpropagation** and **gradient descent**, and use **optimizers**.
- Write **training and evaluation loops** with `Dataset` and `DataLoader`.
- Improve models with **initialization**, **transfer learning**, **dropout** and **hyperparameter search**, and evaluate them with **TorchMetrics**.

---

# Chapter 1 — Introduction to PyTorch

### 1.1 What deep learning is

A **neural network** passes data through a series of **layers**. Each layer computes weighted sums of its inputs (like linear regression), then usually applies a simple non-linear function. Stacking many layers lets the network learn very complex patterns — which is why it's called *deep* learning.

Deep learning dominates where data is large and unstructured: images, audio, text (Course 13's transformers are neural networks), and increasingly large tabular problems. On small tabular datasets, tree ensembles like XGBoost are often just as good — the course project tests that.

### 1.2 Tensors

PyTorch's core data structure is the **tensor**: a multi-dimensional array, like a NumPy array, but able to live on a GPU and to track how it was computed (for automatic gradients, Chapter 2).

```python
import numpy as np
import torch

a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(a)
print("shape:", a.shape, " dtype:", a.dtype, " device:", a.device)

from_numpy = torch.from_numpy(np.array([[1, 2], [3, 4]]))
print(from_numpy, from_numpy.dtype)
```

- `shape` gives the size of each dimension (2 rows, 3 columns).
- `dtype` is the number type. Neural networks almost always use `torch.float32`.
- `device` is where the tensor lives: `cpu`, or `cuda` / `mps` for a GPU.

`torch.from_numpy` shares memory with the NumPy array (no copy). Note the integer dtype — you'll usually convert with `.float()`.

### 1.3 Tensor operations

```python
b = torch.ones(2, 3)
print(a + b)                      # element-wise addition
print(a * b)                      # element-wise multiplication
w = torch.tensor([[1.0], [0.5], [-1.0]])
print(a @ w)                      # matrix multiplication: (2x3) @ (3x1) = (2x1)
print(a.mean(), a.sum(dim=0), a.max(dim=1).values)
print(a.reshape(3, 2), a.T.shape)
```

- `@` is matrix multiplication — the heart of every linear layer.
- `dim=0` operates down the rows (giving one value per column); `dim=1` across the columns.
- Shapes must be compatible. Most early bugs in PyTorch are **shape mismatches** — print shapes often.

### 1.4 Your first neural network

A **linear layer** (`nn.Linear`) computes `output = input @ weights.T + bias` — the weighted sum from linear and logistic regression, for several outputs at once.

```python
import torch.nn as nn

torch.manual_seed(42)
features = torch.tensor([[0.5, -1.2, 3.0, 0.7]])          # one sample, 4 features

layer = nn.Linear(in_features=4, out_features=2)
print(layer(features))
print("weights shape:", layer.weight.shape, " bias shape:", layer.bias.shape)
```

Stack layers with `nn.Sequential`. Data flows through them in order:

```python
model = nn.Sequential(
    nn.Linear(4, 8),      # 4 input features -> 8 hidden values
    nn.Linear(8, 8),
    nn.Linear(8, 1),      # -> 1 output
)
print(model(features))
```

The middle layers are **hidden layers**: their outputs are internal values, not predictions. `torch.manual_seed` makes the random starting weights repeatable.

There's a catch: a stack of linear layers is still just **one** linear function (multiplying matrices together gives another matrix). To learn non-linear patterns, you need **activation functions** between the layers — Chapter 2.

### 1.5 Counting parameters

Every weight and bias is a **parameter** learned during training:

```python
def count_params(m):
    return sum(p.numel() for p in m.parameters())

print("Parameters:", count_params(model))
for name, p in model.named_parameters():
    print(f"{name:<10} {tuple(p.shape)}")
```

A `Linear(n_in, n_out)` layer has `n_in × n_out` weights plus `n_out` biases: here 4×8+8 = 40, 8×8+8 = 72 and 8×1+1 = 9, totalling 121. More parameters means more capacity to learn — and more capacity to overfit, more memory and slower training.

### Chapter 1 exercises

**Exercise 1.1 — Tensor practice.** Create a 3×4 tensor of random numbers with `torch.rand`, then: (a) compute the mean of each column, (b) multiply it by a 4×2 tensor of ones, (c) convert the result to a NumPy array, (d) move the original to a GPU **if one is available**.

```python
x = torch.rand(3, 4)
# TODO: (a), (b), (c)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
# TODO: (d) x.to(device)
```

**Exercise 1.2 — Linear layer by hand.** Using the `layer` from 1.4, compute its output yourself with `features @ layer.weight.T + layer.bias` and check it equals `layer(features)`. Then confirm that two stacked linear layers equal one linear layer: compute the combined weight matrix and bias of `nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))` and compare outputs.

**Exercise 1.3 — Parameter budgets.** Without running code, calculate the parameters of a network with layers 30 → 64 → 32 → 1. Then check with `count_params`. How many parameters would a 30 → 256 → 256 → 1 network have?

### Chapter 1 quiz

1. Name two things a tensor can do that a NumPy array can't.
2. What does a linear layer compute?
3. How many parameters does `nn.Linear(10, 5)` have?
4. Why can't you build a non-linear model from linear layers alone?
5. What's the most common kind of early PyTorch bug?

### Chapter 1 solutions

**Exercise 1.1**

```python
x = torch.rand(3, 4)
print("(a)", x.mean(dim=0))
y = x @ torch.ones(4, 2)
print("(b)", y.shape)
print("(c)", type(y.numpy()))
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("(d)", x.to(device).device)
```

*Why:* `dim=0` gives one mean per column. `.numpy()` works for CPU tensors that don't require gradients. `.to(device)` returns a copy on that device; on a laptop without a GPU it stays on the CPU, which is fine. ("mps" is the GPU on Apple Silicon Macs.)

**Exercise 1.2**

```python
manual = features @ layer.weight.T + layer.bias
print(torch.allclose(manual, layer(features)))

two = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
W1, b1, W2, b2 = two[0].weight, two[0].bias, two[1].weight, two[1].bias
W = W2 @ W1
b = W2 @ b1 + b2
print(torch.allclose(features @ W.T + b, two(features)))
```

*Why:* layer 2 applied to layer 1 is `W2(W1x + b1) + b2 = (W2W1)x + (W2b1 + b2)` — a single linear function. Depth only adds power when there's a non-linear step in between.

**Exercise 1.3**

```python
small = nn.Sequential(nn.Linear(30, 64), nn.Linear(64, 32), nn.Linear(32, 1))
big = nn.Sequential(nn.Linear(30, 256), nn.Linear(256, 256), nn.Linear(256, 1))
print(count_params(small), count_params(big))
```

*Why:* 30×64+64 = 1,984; 64×32+32 = 2,080; 32×1+1 = 33; total 4,097. The wide network has 7,936 + 65,792 + 257 = 73,985 parameters, about 18 times as many — for a dataset of 569 rows, far more capacity than needed.

**Quiz answers**

1. Run on a GPU, and record operations to compute gradients automatically.
2. A weighted sum of the inputs plus a bias, for each output: `x @ W.T + b`.
3. 10 × 5 weights + 5 biases = 55.
4. Combining linear functions gives another linear function.
5. Shape mismatches.

---

# Chapter 2 — Neural Network Architecture and Hyperparameters

### 2.1 Activation functions

**Activation functions** add non-linearity. Two are used at the **output** to turn raw scores into probabilities:

- **Sigmoid** squashes a single score into 0–1 — for **binary** classification (same as logistic regression).
- **Softmax** turns a vector of scores into probabilities that sum to 1 — for **multi-class** classification.

```python
import torch
import torch.nn as nn

scores = torch.tensor([[2.0, -1.0, 0.5]])
print("sigmoid:", torch.sigmoid(torch.tensor([2.0, 0.0, -2.0])))
probs = nn.Softmax(dim=-1)(scores)
print("softmax:", probs, "sum:", probs.sum())
```

`dim=-1` applies softmax across the last dimension — the classes — for each sample.

Between hidden layers, the most common choice is **ReLU** (Chapter 3): it outputs `max(0, x)`.

### 2.2 The forward pass

The **forward pass** runs inputs through the network to get outputs. The output layer depends on the task:

```python
torch.manual_seed(0)
x = torch.randn(5, 6)                      # 5 samples, 6 features

binary = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid())
multiclass = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 3), nn.Softmax(dim=-1))
regression = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 1))

print("binary:", binary(x).shape, binary(x)[:2].detach().ravel())
print("multi-class:", multiclass(x).shape, multiclass(x)[0].detach())
print("regression:", regression(x).shape)
```

| Task | Output layer | Output |
|---|---|---|
| Binary classification | 1 unit (+ sigmoid) | probability of class 1 |
| Multi-class (k classes) | k units (+ softmax) | k probabilities summing to 1 |
| Regression | 1 unit, no activation | any number |

`.detach()` removes a tensor from gradient tracking, which is needed before printing or converting results we don't train on.

### 2.3 Loss functions

The **loss** measures how wrong the predictions are (Course 3). PyTorch provides the standard ones:

| Task | Loss | Expects |
|---|---|---|
| Binary | `nn.BCEWithLogitsLoss` | raw scores (no sigmoid) + 0/1 float targets |
| Multi-class | `nn.CrossEntropyLoss` | raw scores (no softmax) + class-index targets |
| Regression | `nn.MSELoss` | predictions + float targets |

**Important:** `BCEWithLogitsLoss` and `CrossEntropyLoss` apply the sigmoid/softmax **internally**, in a numerically stable way. So when training, your model should output **raw scores** (called **logits**) — leave the final sigmoid/softmax out, and apply it only when you want probabilities.

```python
logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 3.0]])
targets = torch.tensor([0, 2])                       # class indices, not one-hot
print("cross-entropy:", nn.CrossEntropyLoss()(logits, targets).item())

# The same, computed by hand: average of -log(probability of the true class)
probs = torch.softmax(logits, dim=-1)
print("by hand:      ", (-torch.log(probs[torch.arange(2), targets])).mean().item())
```

Cross-entropy is −log(probability of the correct class): 0 when the model is certain and right, large when it's confident and wrong.

### 2.4 One-hot encoding and class indices

Targets for `CrossEntropyLoss` are **class indices** (0, 1, 2…). Some code uses **one-hot** vectors instead:

```python
import torch.nn.functional as F
labels = torch.tensor([0, 2, 1])
print(F.one_hot(labels, num_classes=3))
```

`CrossEntropyLoss` also accepts one-hot (or "soft") probabilities as float targets, but plain class indices are simpler and standard.

### 2.5 Gradients and backpropagation

Training adjusts every parameter to reduce the loss. To know which **direction** to move each one, we need the **gradient**: how much the loss changes when that parameter changes a little.

**Backpropagation** computes all gradients efficiently by working backward from the loss through each layer (the chain rule from calculus). PyTorch does it automatically — **autograd** — when you call `.backward()`:

```python
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 1))
x = torch.randn(5, 6)
y = torch.randn(5, 1)

loss = nn.MSELoss()(model(x), y)
loss.backward()                                     # fills .grad for every parameter
print("loss:", loss.item())
print("gradient of first layer's weights:", model[0].weight.grad.shape)
print(model[0].weight.grad[0])
```

`.item()` turns a one-number tensor into a Python number.

### 2.6 Gradient descent and optimizers

**Gradient descent** moves each parameter a small step **against** its gradient:

```
new parameter = old parameter − learning_rate × gradient
```

You could do it by hand:

```python
lr = 0.01
with torch.no_grad():                               # don't track these updates as part of the model
    for p in model.parameters():
        p -= lr * p.grad
model.zero_grad()                                   # clear gradients before the next step
print("loss after one step:", nn.MSELoss()(model(x), y).item())
```

In practice an **optimizer** does this:

```python
import torch.optim as optim

optimizer = optim.SGD(model.parameters(), lr=0.01)
for step in range(5):
    optimizer.zero_grad()                           # 1. clear old gradients
    loss = nn.MSELoss()(model(x), y)                # 2. forward pass + loss
    loss.backward()                                 # 3. compute gradients
    optimizer.step()                                # 4. update parameters
    print(f"step {step}: loss {loss.item():.4f}")
```

These four lines — **zero_grad, forward, backward, step** — are the core of every PyTorch training loop. Forgetting `zero_grad` is a classic bug: gradients **add up** across calls by default.

`optim.Adam` is the most common optimizer in practice: it adapts the step size for each parameter and usually needs less tuning than plain SGD.

### Chapter 2 exercises

**Exercise 2.1 — Logits vs. probabilities.** For a binary model, compute `BCEWithLogitsLoss` on raw scores `[2.0, -1.0, 0.0]` with targets `[1., 0., 1.]`. Then compute `BCELoss` (which expects probabilities) on `torch.sigmoid` of the same scores. They match. Now pass a huge score (100.0) for a wrong example to both. What happens?

**Exercise 2.2 — Watch gradient descent.** Fit a single `nn.Linear(1, 1)` to the points y = 3x + 2 (plus a little noise) with SGD at learning rates 0.001, 0.1 and 1.5, 50 steps each. Plot the loss curves. What happens at each rate?

```python
torch.manual_seed(0)
xs = torch.linspace(-1, 1, 50).reshape(-1, 1)
ys = 3 * xs + 2 + 0.1 * torch.randn_like(xs)
for lr in [0.001, 0.1, 1.5]:
    lin = nn.Linear(1, 1)
    opt = optim.SGD(lin.parameters(), lr=lr)
    losses = []
    for _ in range(50):
        # TODO: zero_grad, forward, loss, backward, step; record loss.item()
        pass
```

**Exercise 2.3 — The missing zero_grad.** Repeat the 5-step loop from 2.6 **without** `optimizer.zero_grad()`, and print the gradient norm of the first layer at each step (`model[0].weight.grad.norm()`). What happens, and why?

### Chapter 2 quiz

1. Which output activation for binary classification? For multi-class?
2. Why leave the sigmoid/softmax out of a model trained with `BCEWithLogitsLoss` or `CrossEntropyLoss`?
3. What target format does `CrossEntropyLoss` expect?
4. What does `loss.backward()` do?
5. List the four steps of a training step.

### Chapter 2 solutions

**Exercise 2.1**

```python
scores = torch.tensor([2.0, -1.0, 0.0])
targets = torch.tensor([1.0, 0.0, 1.0])
print(nn.BCEWithLogitsLoss()(scores, targets).item(), nn.BCELoss()(torch.sigmoid(scores), targets).item())

bad = torch.tensor([100.0, -1.0, 0.0])
bad_t = torch.tensor([0.0, 0.0, 1.0])
print("with logits:", nn.BCEWithLogitsLoss()(bad, bad_t).item())
print("via sigmoid:", nn.BCELoss()(torch.sigmoid(bad), bad_t).item())
```

*Why:* sigmoid(100) rounds to exactly 1.0 in float32, so log(1 − 1) would be minus infinity. `BCELoss` clamps it to a fixed cap and loses the real size of the error; `BCEWithLogitsLoss` computes the loss directly from the score with a stable formula and gets the true large value (~100). That's why you train on logits.

**Exercise 2.2**

```python
import matplotlib.pyplot as plt

torch.manual_seed(0)
xs = torch.linspace(-1, 1, 50).reshape(-1, 1)
ys = 3 * xs + 2 + 0.1 * torch.randn_like(xs)
for lr in [0.001, 0.1, 1.5]:
    torch.manual_seed(1)
    lin = nn.Linear(1, 1)
    opt = optim.SGD(lin.parameters(), lr=lr)
    losses = []
    for _ in range(50):
        opt.zero_grad()
        loss = nn.MSELoss()(lin(xs), ys)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    plt.plot(losses, label=f"lr={lr}")
    print(f"lr={lr}: final weight {lin.weight.item():.2f}, bias {lin.bias.item():.2f}, loss {losses[-1]:.4f}")
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.show()
```

*Why:* at 0.001 the steps are tiny and the loss barely moves in 50 steps. At 0.1 it converges to weight ≈ 3 and bias ≈ 2. At 1.5 the steps overshoot the minimum, bouncing back and forth with growing size — the loss **diverges**. The learning rate is the single most important training hyperparameter.

**Exercise 2.3**

```python
torch.manual_seed(0)
m = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 1))
opt = optim.SGD(m.parameters(), lr=0.01)
for step in range(5):
    loss = nn.MSELoss()(m(x), y)
    loss.backward()
    print(f"step {step}: grad norm {m[0].weight.grad.norm().item():.4f}")
    opt.step()
```

*Why:* without `zero_grad`, each `backward()` **adds** the new gradients to the old ones, so the stored gradient keeps growing and each step uses a mix of stale gradients. Training goes wrong in a way that's easy to miss. (Accumulating on purpose is a real technique — "gradient accumulation" — for simulating big batches, but then you zero deliberately every few steps.)

**Quiz answers**

1. Sigmoid; softmax.
2. Those losses apply it internally in a numerically stable way; applying it twice would be wrong.
3. Integer class indices (0 to k−1).
4. Computes the gradient of the loss with respect to every parameter (backpropagation) and stores it in `.grad`.
5. Zero the gradients, forward pass and loss, backward pass, optimizer step.

---

# Chapter 3 — Training a Neural Network with PyTorch

### 3.1 Datasets and DataLoaders

Training uses small random groups of rows called **mini-batches**: each step computes the loss on one batch. That's faster than using all rows at once and the randomness helps training. `TensorDataset` pairs features with targets; `DataLoader` shuffles and batches them:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
scaler = StandardScaler().fit(X_train)
y_mean, y_std = y_train.mean(), y_train.std()

def to_tensor(a):
    return torch.tensor(a, dtype=torch.float32)

train_ds = TensorDataset(to_tensor(scaler.transform(X_train)), to_tensor((y_train - y_mean) / y_std).reshape(-1, 1))
test_ds = TensorDataset(to_tensor(scaler.transform(X_test)), to_tensor((y_test - y_mean) / y_std).reshape(-1, 1))

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=64)

features, targets = next(iter(train_loader))
print(features.shape, targets.shape)
```

- Neural networks need **scaled inputs** (Course 8) — large raw values make training slow and unstable. The scaler is fitted on training data only.
- We also standardize the **target** for regression, so the network's output is on a convenient scale; predictions are converted back afterwards.
- `reshape(-1, 1)` makes targets a column, matching the model's output shape `(batch, 1)`.
- `shuffle=True` for training; test data needs no shuffling.

### 3.2 The training loop

One **epoch** is one pass through all the training batches:

```python
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
    return total / len(loader.dataset)

def evaluate(model, loader, criterion):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            total += criterion(model(xb), yb).item() * len(xb)
    return total / len(loader.dataset)

history = []
for epoch in range(100):
    tr = train_epoch(model, train_loader, criterion, optimizer)
    te = evaluate(model, test_loader, criterion)
    history.append((tr, te))
print(f"final train loss {history[-1][0]:.3f}, test loss {history[-1][1]:.3f}")
```

- `model.train()` and `model.eval()` switch layers like dropout (Chapter 4) between training and evaluation behavior. Always call them.
- `torch.no_grad()` turns off gradient tracking during evaluation — faster, and avoids accidental training.
- Losses are weighted by batch size so the epoch average is exact even if the last batch is smaller.

In real projects, watch a **validation** set during training and keep the test set for the end (Course 11); here the test set stands in for validation to keep things short.

### 3.3 Did it work?

```python
hist = np.array(history)
plt.plot(hist[:, 0], label="train"); plt.plot(hist[:, 1], label="test")
plt.xlabel("epoch"); plt.ylabel("MSE (standardized target)"); plt.legend(); plt.show()

model.eval()
with torch.no_grad():
    pred = model(test_ds.tensors[0]).numpy().ravel() * y_std + y_mean
rmse = np.sqrt(np.mean((pred - y_test) ** 2))
print(f"Neural network test RMSE: {rmse:.1f}")

from sklearn.linear_model import LinearRegression
lin = LinearRegression().fit(X_train, y_train)
print(f"Linear regression test RMSE: {np.sqrt(np.mean((lin.predict(X_test) - y_test) ** 2)):.1f}")
```

`test_ds.tensors[0]` is the whole feature tensor. Predictions are converted back to the original scale.

On this small dataset (442 patients), the network does **no better** than plain linear regression — and the training curve may show it starting to overfit. Neural networks shine with lots of data and complex patterns; with small tabular data, always compare against a simple baseline.

### 3.4 ReLU, leaky ReLU and vanishing gradients

Activation functions between hidden layers:

```python
x = torch.linspace(-3, 3, 200)
fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, (name, fn) in zip(axes, [("sigmoid", torch.sigmoid), ("ReLU", nn.ReLU()),
                                 ("leaky ReLU", nn.LeakyReLU(negative_slope=0.1))]):
    ax.plot(x, fn(x)); ax.set_title(name); ax.axhline(0, color="grey", linewidth=0.5)
plt.show()
```

- **Sigmoid** in hidden layers has a problem: its slope is at most 0.25 and nearly 0 for large inputs. Backpropagation **multiplies** slopes layer by layer, so in deep networks the gradients reaching early layers shrink toward zero — the **vanishing gradient** problem. Early layers then barely learn.
- **ReLU** (`max(0, x)`) has slope 1 for positive inputs, so gradients pass through undiminished. It's the default for hidden layers.
- ReLU's weakness: for negative inputs its slope is 0. A neuron that only ever receives negative inputs stops learning ("dying ReLU"). **Leaky ReLU** keeps a small slope (here 0.1) for negatives.

See vanishing gradients directly:

```python
def first_layer_grad(activation, depth=10):
    torch.manual_seed(0)
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(16, 16), activation()]
    net = nn.Sequential(*layers, nn.Linear(16, 1))
    loss = net(torch.randn(64, 16)).pow(2).mean()
    loss.backward()
    return net[0].weight.grad.norm().item()

for act in [nn.Sigmoid, nn.ReLU, nn.LeakyReLU]:
    print(f"{act.__name__:>10}: first-layer gradient norm {first_layer_grad(act):.2e}")
```

With 10 sigmoid layers, the first layer's gradient is many orders of magnitude smaller than with ReLU.

### 3.5 Learning rate and momentum

**Momentum** makes SGD keep moving in the direction it has been going, like a ball rolling downhill: it speeds through flat regions and smooths out zig-zags. Compare settings on the breast cancer data:

```python
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=0, stratify=yc)
sc = StandardScaler().fit(Xc_tr)
cancer_train = DataLoader(TensorDataset(to_tensor(sc.transform(Xc_tr)), to_tensor(yc_tr).reshape(-1, 1)),
                          batch_size=32, shuffle=True)
cancer_test = DataLoader(TensorDataset(to_tensor(sc.transform(Xc_te)), to_tensor(yc_te).reshape(-1, 1)), batch_size=128)

def run(lr, momentum, epochs=30):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    crit = nn.BCEWithLogitsLoss()
    return [train_epoch(net, cancer_train, crit, opt) for _ in range(epochs)]

for lr, mom in [(0.001, 0.0), (0.001, 0.9), (0.01, 0.0), (0.01, 0.9), (0.5, 0.9)]:
    curve = run(lr, mom)
    plt.plot(curve, label=f"lr={lr}, momentum={mom}")
    print(f"lr={lr:<5} momentum={mom}: final training loss {curve[-1]:.3f}")
plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend(); plt.yscale("log"); plt.show()
```

Small learning rates without momentum crawl; momentum helps a lot; very large rates make the loss jumpy. A good learning rate is usually found by trying values spread over orders of magnitude (0.0001 … 0.1), just like Course 12.

### Chapter 3 exercises

**Exercise 3.1 — Classification training loop.** Train a binary classifier on the breast cancer data with `BCEWithLogitsLoss` and Adam (lr 0.001) for 50 epochs. Track training loss and **test accuracy** each epoch (predict class 1 when the logit > 0). Plot both. What accuracy do you reach?

**Exercise 3.2 — Batch size.** Train the same model with batch sizes 8, 32, 128 and full-batch (all training rows). Keep the number of epochs fixed at 50. Compare final test accuracy and the number of optimizer steps taken. Which converges fastest per epoch? Per second?

**Exercise 3.3 — Multi-class.** Train a network on the wine data (13 features, 3 classes) with `CrossEntropyLoss`. Remember: the targets must be `torch.long` class indices, and the output layer has 3 units with no softmax. Report test accuracy and the predicted probabilities for the first three test wines (apply softmax yourself).

> Hint: `torch.tensor(y, dtype=torch.long)`; predicted class = `logits.argmax(dim=1)`.

### Chapter 3 quiz

1. What's a mini-batch, and why use them?
2. Why must neural network inputs be scaled?
3. What do `model.train()` and `model.eval()` change?
4. What's the vanishing gradient problem, and which activation helps?
5. What does momentum do?

### Chapter 3 solutions

**Exercise 3.1**

```python
torch.manual_seed(0)
clf = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.Adam(clf.parameters(), lr=0.001)
crit = nn.BCEWithLogitsLoss()

def accuracy(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in loader:
            correct += ((model(xb) > 0).float() == yb).sum().item()
    return correct / len(loader.dataset)

losses, accs = [], []
for _ in range(50):
    losses.append(train_epoch(clf, cancer_train, crit, opt))
    accs.append(accuracy(clf, cancer_test))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(losses); ax[0].set_title("training loss")
ax[1].plot(accs); ax[1].set_title("test accuracy")
plt.show()
print("Final test accuracy:", round(accs[-1], 3))
```

*Why:* a logit above 0 means probability above 0.5, so no sigmoid is needed to make class predictions. Accuracy climbs to about 0.95 — in the same range as logistic regression in Course 3. On this data a straight boundary is already nearly perfect, so a neural network has little to add.

**Exercise 3.2**

```python
import time
Xtr_t = to_tensor(sc.transform(Xc_tr)); ytr_t = to_tensor(yc_tr).reshape(-1, 1)
for bs in [8, 32, 128, len(Xc_tr)]:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = optim.Adam(net.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=bs, shuffle=True)
    t0 = time.perf_counter()
    for _ in range(50):
        train_epoch(net, loader, nn.BCEWithLogitsLoss(), opt)
    print(f"batch {bs:>3}: {50 * len(loader):>5} steps, accuracy {accuracy(net, cancer_test):.3f}, "
          f"{time.perf_counter() - t0:.1f}s")
```

*Why:* small batches take many more steps per epoch, so they make more progress per epoch but take longer per epoch. Full-batch takes one step per epoch, so after 50 epochs it has barely trained. On GPUs, larger batches use the hardware better; a common default is 32–256.

**Exercise 3.3**

```python
from sklearn.datasets import load_wine
Xw, yw = load_wine(return_X_y=True)
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.25, random_state=0, stratify=yw)
sw = StandardScaler().fit(Xw_tr)
wtrain = DataLoader(TensorDataset(to_tensor(sw.transform(Xw_tr)), torch.tensor(yw_tr, dtype=torch.long)),
                    batch_size=16, shuffle=True)
Xw_te_t = to_tensor(sw.transform(Xw_te))

torch.manual_seed(0)
wnet = nn.Sequential(nn.Linear(13, 16), nn.ReLU(), nn.Linear(16, 3))
wopt = optim.Adam(wnet.parameters(), lr=0.01)
for _ in range(50):
    train_epoch(wnet, wtrain, nn.CrossEntropyLoss(), wopt)

wnet.eval()
with torch.no_grad():
    logits = wnet(Xw_te_t)
print("Test accuracy:", (logits.argmax(dim=1).numpy() == yw_te).mean().round(3))
print(torch.softmax(logits[:3], dim=1).numpy().round(3))
```

*Why:* targets are `long` integers because `CrossEntropyLoss` uses them as indices into the score vector. `argmax` picks the highest-scoring class; softmax is only needed to show probabilities. Wine is easy, so accuracy is near 1.0.

**Quiz answers**

1. A small random group of training rows used for one update; faster than full batches, and the randomness helps training.
2. Large or uneven input scales make gradients badly sized, so training is slow and unstable.
3. They switch layers like dropout and batch normalization between training and evaluation behavior.
4. Gradients shrinking toward zero as they pass back through many layers (especially with sigmoid); ReLU (or leaky ReLU) helps.
5. Keeps updates moving in the recent direction, speeding through flat regions and smoothing zig-zags.

---

# Chapter 4 — Evaluating and Improving Models

### 4.1 Layer initialization

Training starts from random weights. Their **scale** matters: too large and activations explode; too small and they vanish. PyTorch's default initialization is sensible, but you can control it:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def to_tensor(a):
    return torch.tensor(a, dtype=torch.float32)

layer = nn.Linear(64, 64)
print("default std:", layer.weight.std().item())
nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
print("Kaiming (He) std:", layer.weight.std().item())
nn.init.zeros_(layer.bias)
```

**Kaiming (He)** initialization is designed for ReLU networks, **Xavier (Glorot)** for sigmoid/tanh. The trailing underscore in `kaiming_uniform_` means "modify in place".

### 4.2 Evaluation loops and TorchMetrics

Set up a classifier on the breast cancer data, then evaluate with **TorchMetrics**, which computes metrics batch by batch and combines them correctly:

```python
import torchmetrics

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=0, stratify=y_tr)
sc = StandardScaler().fit(X_tr)
make_loader = lambda Xa, ya, shuffle: DataLoader(
    TensorDataset(to_tensor(sc.transform(Xa)), to_tensor(ya).reshape(-1, 1)), batch_size=32, shuffle=shuffle)
train_loader, val_loader, test_loader = make_loader(X_tr, y_tr, True), make_loader(X_val, y_val, False), make_loader(X_te, y_te, False)

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()

def evaluate(model, loader):
    model.eval()
    acc = torchmetrics.classification.BinaryAccuracy()
    auc = torchmetrics.classification.BinaryAUROC()
    with torch.no_grad():
        for xb, yb in loader:
            probs = torch.sigmoid(model(xb))
            acc.update(probs, yb.int())
            auc.update(probs, yb.int())
    return acc.compute().item(), auc.compute().item()

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 1))
opt = optim.Adam(model.parameters(), lr=0.001)
for _ in range(40):
    train_epoch(model, train_loader, nn.BCEWithLogitsLoss(), opt)
print("Validation accuracy and AUC:", [round(v, 3) for v in evaluate(model, val_loader)])
```

- `update` adds each batch's predictions; `compute` returns the metric over everything seen; `reset` clears it.
- TorchMetrics has classification, regression, image and text metrics, and works on the GPU.

### 4.3 Overfitting and dropout

Neural networks overfit easily: with enough parameters, they memorize the training data. Signs: training loss keeps falling while validation loss rises. The diabetes regression from Chapter 3 — 442 patients and a big network — shows it clearly:

```python
from sklearn.datasets import load_diabetes

Xd, yd = load_diabetes(return_X_y=True)
Xd_tr, Xd_val, yd_tr, yd_val = train_test_split(Xd, yd, test_size=0.3, random_state=0)
sd = StandardScaler().fit(Xd_tr)
yd_mean, yd_std = yd_tr.mean(), yd_tr.std()
reg_train = DataLoader(TensorDataset(to_tensor(sd.transform(Xd_tr)), to_tensor((yd_tr - yd_mean) / yd_std).reshape(-1, 1)),
                       batch_size=32, shuffle=True)
Xd_val_t = to_tensor(sd.transform(Xd_val))
yd_val_t = to_tensor((yd_val - yd_mean) / yd_std).reshape(-1, 1)

def big_net(dropout=0.0):
    return nn.Sequential(nn.Linear(10, 256), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1))

def train_with_curves(model, epochs=150, lr=0.001, weight_decay=0.0):
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.MSELoss()
    tr_l, va_l = [], []
    for _ in range(epochs):
        train_epoch(model, reg_train, crit, opt)
        model.eval()
        with torch.no_grad():
            tr_l.append(sum(crit(model(xb), yb).item() * len(xb) for xb, yb in reg_train) / len(reg_train.dataset))
            va_l.append(crit(model(Xd_val_t), yd_val_t).item())
    return tr_l, va_l

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
for ax, rate in zip(axes, [0.0, 0.5]):
    torch.manual_seed(0)
    tr, va = train_with_curves(big_net(rate))
    ax.plot(tr, label="train"); ax.plot(va, label="validation"); ax.set_title(f"dropout {rate}"); ax.legend()
    print(f"dropout {rate}: lowest validation MSE {min(va):.3f} at epoch {int(np.argmin(va))}, final {va[-1]:.3f}")
plt.show()
```

Without dropout, validation error bottoms out within a few epochs and then climbs steeply as the network memorizes the 309 training patients; training error keeps falling. **Dropout** randomly sets a fraction of a layer's outputs to zero on each training step, so the network can't rely on any single neuron and learns more robust patterns. At evaluation time dropout is switched **off** (`model.eval()`). Here it slows the memorization a lot — the final validation error is far lower — though both still drift upward with too many epochs.

Other remedies:

- **Weight decay** (`weight_decay=` in the optimizer) — L2 regularization, as in Course 3.
- **Early stopping** — keep the model from the epoch with the best validation loss (Exercise 4.1).
- A **smaller network** or **more data**.

### 4.4 Transfer learning and fine-tuning

**Transfer learning** reuses a model trained on one task as the starting point for another. Early layers learn general features (strokes and shapes for images, word meanings for text) that can serve other tasks; only the final layer needs to be new. It's how almost all practical deep learning works today: Course 13's transformers were all pretrained, then fine-tuned.

A small demonstration with the digit images: pretrain a network to recognize all ten digits on half the images, then reuse it for a **new task** — "is the digit odd or even?" — with only **20 labeled examples** from the other half.

```python
digits = load_digits()
Xd_img = digits.data / 16.0                       # pixel values 0–16 -> 0–1
yd_img = digits.target
perm = np.random.default_rng(0).permutation(len(Xd_img))
half_a, half_b = perm[:900], perm[900:]           # pretraining images / new-task images

def train_multi(model, loader, epochs, lr=0.003, params=None):
    opt = optim.Adam(params if params is not None else model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); nn.CrossEntropyLoss()(model(xb), yb).backward(); opt.step()

# 1. Pretrain on ten-digit recognition
torch.manual_seed(0)
body = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
pretrained = nn.Sequential(body, nn.Linear(64, 10))
train_multi(pretrained, DataLoader(TensorDataset(to_tensor(Xd_img[half_a]), torch.tensor(yd_img[half_a])),
                                   batch_size=32, shuffle=True), epochs=30)

# 2. New task: odd (1) vs even (0), with 20 labeled images from the other half
y_odd = (yd_img % 2).astype(np.int64)
few = np.random.default_rng(1).choice(half_b, 20, replace=False)
test_idx = np.setdiff1d(half_b, few)
few_loader = DataLoader(TensorDataset(to_tensor(Xd_img[few]), torch.tensor(y_odd[few])), batch_size=16, shuffle=True)

def odd_even_acc(model):
    model.eval()
    with torch.no_grad():
        return (model(to_tensor(Xd_img[test_idx])).argmax(1).numpy() == y_odd[test_idx]).mean()
```

Compare three ways of learning the new task:

```python
import copy

# (a) From scratch
torch.manual_seed(0)
scratch = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
train_multi(scratch, few_loader, epochs=100)

# (b) Frozen body: reuse the pretrained layers unchanged, train only a new final layer
frozen_body = copy.deepcopy(body)
for p in frozen_body.parameters():
    p.requires_grad = False
torch.manual_seed(0)
frozen = nn.Sequential(frozen_body, nn.Linear(64, 2))
train_multi(frozen, few_loader, epochs=100, lr=0.01, params=frozen[1].parameters())

# (c) Fine-tune: start from the pretrained layers and train everything, with a smaller learning rate
torch.manual_seed(0)
fine = nn.Sequential(copy.deepcopy(body), nn.Linear(64, 2))
train_multi(fine, few_loader, epochs=100, lr=0.001)

for name, m in [("from scratch", scratch), ("frozen body", frozen), ("fine-tuned", fine)]:
    print(f"{name:>13}: odd/even accuracy {odd_even_acc(m):.3f}")
```

- `requires_grad = False` **freezes** parameters: they get no gradients and don't change.
- `copy.deepcopy` makes independent copies, so the three experiments don't share weights.

On this particular sample of 20 images the three end up close. With so few examples, *which* 20 you happen to get matters as much as the method — Exercise 4.3 averages over five samples, and there the frozen pretrained features win clearly with 10–50 examples: they already separate the ten digits, so one new layer on top is enough. **Freezing** works best when data is scarce and the tasks are related; **fine-tuning** all layers (with a smaller learning rate) adapts further when you have a bit more data.

Transfer isn't automatic. It helps when the old task taught features the new task needs. Exercise 4.3 also shows a case where it **hurts**.

### 4.5 Hyperparameter search

The tools from Course 12 apply. A simple random search over learning rate, hidden size and dropout, scored on the validation set:

```python
rng = np.random.default_rng(0)
results = []
for trial in range(12):
    lr = 10 ** rng.uniform(-4, -1.5)
    hidden = int(rng.choice([16, 32, 64, 128]))
    drop = float(rng.uniform(0.0, 0.5))
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(30, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 1))
    opt = optim.Adam(m.parameters(), lr=lr)
    for _ in range(40):
        train_epoch(m, train_loader, nn.BCEWithLogitsLoss(), opt)
    acc, auc = evaluate(m, val_loader)
    results.append({"lr": lr, "hidden": hidden, "dropout": drop, "val_auc": auc, "val_acc": acc})

res = pd.DataFrame(results).sort_values("val_auc", ascending=False)
print(res.head().round(4))
```

The validation set is small (86 rows), so several settings tie near the top; prefer the simplest. Then retrain the chosen setting and score it **once** on the test set:

```python
best = res.iloc[0]
torch.manual_seed(0)
final = nn.Sequential(nn.Linear(30, int(best.hidden)), nn.ReLU(), nn.Dropout(best.dropout), nn.Linear(int(best.hidden), 1))
opt = optim.Adam(final.parameters(), lr=best.lr)
for _ in range(40):
    train_epoch(final, train_loader, nn.BCEWithLogitsLoss(), opt)
print("Test accuracy and AUC:", [round(v, 3) for v in evaluate(final, test_loader)])
```

The test score comes out a few points below the best validation score. With only 86 validation rows, picking the best of 12 settings partly picks the luckiest one — the selection effect from Course 11 — so expect such gaps with small data, and use cross-validation or a bigger validation set when you can.

For bigger searches, Optuna (Course 12) works with PyTorch the same way: put the training loop inside the objective function.

### 4.6 Saving and loading

```python
torch.save(final.state_dict(), "cancer_net.pt")

reloaded = nn.Sequential(nn.Linear(30, int(best.hidden)), nn.ReLU(), nn.Dropout(best.dropout), nn.Linear(int(best.hidden), 1))
reloaded.load_state_dict(torch.load("cancer_net.pt"))
reloaded.eval()
print("Same predictions:", torch.allclose(final.eval()(to_tensor(sc.transform(X_te[:5]))),
                                          reloaded(to_tensor(sc.transform(X_te[:5])))))
```

A **state dict** holds the parameter values only, so you rebuild the same architecture before loading. Save the **scaler** too (with `joblib`): a model is useless without the exact preprocessing it was trained with.

### Chapter 4 exercises

**Exercise 4.1 — Early stopping.** Write `train_early_stopping(model, max_epochs=300, patience=15)` for the diabetes network: keep a copy of the model's `state_dict` whenever the validation loss reaches a new low, stop if it hasn't improved for `patience` epochs, and restore the best weights at the end. Apply it to `big_net(0.0)`. At which epoch does it stop, and what's the validation loss of the restored model?

> Hint: `best_state = copy.deepcopy(model.state_dict())` and `model.load_state_dict(best_state)`.

**Exercise 4.2 — Dropout rate and weight decay.** Train `big_net` with dropout rates 0, 0.2, 0.5 and 0.8 (150 epochs each) and plot the validation curves on one chart. Then try dropout 0 with `weight_decay` of 0.01 and 0.1. Which setting gives the lowest validation error at the end of training?

**Exercise 4.3 — When does pretraining help?** (a) Repeat the odd/even comparison with 10, 20, 50 and 200 training images, averaging each result over 5 random samples. Plot accuracy against the number of images for the three approaches. (b) Now try a different new task: pretrain on digits 0–4 only, then learn to recognize digits 5–9 from 50 images. How do the three approaches compare now, and why?

### Chapter 4 quiz

1. Which initialization is designed for ReLU networks?
2. Why must you call `model.eval()` before evaluating a model with dropout?
3. Name three ways to reduce overfitting in a neural network.
4. What's the difference between freezing and fine-tuning, and what is negative transfer?
5. What does a `state_dict` contain, and what else must you save to use the model later?

### Chapter 4 solutions

**Exercise 4.1**

```python
import copy

def train_early_stopping(model, max_epochs=300, patience=15, lr=0.001):
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    for epoch in range(max_epochs):
        train_epoch(model, reg_train, crit, opt)
        model.eval()
        with torch.no_grad():
            val = crit(model(Xd_val_t), yd_val_t).item()
        if val < best_loss:
            best_loss, best_state, best_epoch, waited = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return best_epoch, epoch, best_loss

torch.manual_seed(0)
net = big_net(0.0)
best_epoch, stopped, best_loss = train_early_stopping(net)
print(f"Best epoch {best_epoch}, stopped at {stopped}, restored validation MSE {best_loss:.3f}")
```

*Why:* `deepcopy` is essential — `state_dict()` returns references to the live weights, which keep changing. The best epoch comes very early for this over-sized network, and training stops `patience` epochs later with the best weights restored. That's the same idea as XGBoost's early stopping in Course 5. In a real project the validation set used for stopping must be separate from the final test set.

**Exercise 4.2**

```python
for rate in [0.0, 0.2, 0.5, 0.8]:
    torch.manual_seed(0)
    _, va = train_with_curves(big_net(rate))
    plt.plot(va, label=f"dropout {rate}")
    print(f"dropout {rate}: min validation MSE {min(va):.3f}, final {va[-1]:.3f}")
for wd in [0.01, 0.1]:
    torch.manual_seed(0)
    _, va = train_with_curves(big_net(0.0), weight_decay=wd)
    plt.plot(va, linestyle="--", label=f"weight decay {wd}")
    print(f"weight decay {wd}: min validation MSE {min(va):.3f}, final {va[-1]:.3f}")
plt.xlabel("epoch"); plt.ylabel("validation MSE"); plt.legend(); plt.show()
```

*Why:* on this tiny, noisy dataset, the strongest settings win: dropout 0.8 and weight decay 0.1 give the lowest final validation error, because they almost stop the network from memorizing. Their lowest points are no better than milder settings, though — they mainly prevent the later climb. On larger datasets, such heavy regularization would make the network underfit; like `C` or `alpha` in earlier courses, these are knobs to tune, not to max out. (Adam applies weight decay in a way that interacts with its adaptive steps; `optim.AdamW` is the variant designed for it.) Combining moderate regularization with early stopping is the usual recipe.

**Exercise 4.3**

```python
def compare(task_body, train_pool, test_pool, labels, n, seeds=5, n_classes=2):
    out = []
    for seed in range(seeds):
        idx = np.random.default_rng(seed).choice(train_pool, n, replace=False)
        te = np.setdiff1d(test_pool, idx)
        loader = DataLoader(TensorDataset(to_tensor(Xd_img[idx]), torch.tensor(labels[idx])), batch_size=16, shuffle=True)
        def acc(m):
            m.eval()
            with torch.no_grad():
                return (m(to_tensor(Xd_img[te])).argmax(1).numpy() == labels[te]).mean()
        torch.manual_seed(seed)
        s = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes))
        train_multi(s, loader, epochs=100)
        fb = copy.deepcopy(task_body)
        for p in fb.parameters():
            p.requires_grad = False
        torch.manual_seed(seed)
        f = nn.Sequential(fb, nn.Linear(64, n_classes)); train_multi(f, loader, 100, lr=0.01, params=f[1].parameters())
        torch.manual_seed(seed)
        ft = nn.Sequential(copy.deepcopy(task_body), nn.Linear(64, n_classes)); train_multi(ft, loader, 100, lr=0.001)
        out.append([acc(s), acc(f), acc(ft)])
    return np.mean(out, axis=0)

# (a) odd vs even, pretrained on all ten digits
sizes = [10, 20, 50, 200]
curves = np.array([compare(body, half_b, half_b, y_odd, n) for n in sizes])
for i, name in enumerate(["from scratch", "frozen body", "fine-tuned"]):
    plt.plot(sizes, curves[:, i], "o-", label=name)
plt.xscale("log"); plt.xlabel("labeled images"); plt.ylabel("odd/even accuracy"); plt.legend(); plt.show()
print(pd.DataFrame(curves, index=sizes, columns=["scratch", "frozen", "fine-tuned"]).round(3))

# (b) pretrain on digits 0-4, then learn digits 5-9
low, high = np.where(yd_img < 5)[0], np.where(yd_img >= 5)[0]
torch.manual_seed(0)
body04 = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
train_multi(nn.Sequential(body04, nn.Linear(64, 5)),
            DataLoader(TensorDataset(to_tensor(Xd_img[low]), torch.tensor(yd_img[low])), batch_size=32, shuffle=True), 30)
y_59 = np.where(yd_img >= 5, yd_img - 5, 0).astype(np.int64)
print("0-4 -> 5-9 with 50 images:", compare(body04, high, high, y_59, 50, n_classes=5).round(3))
```

*Why:* (a) with 10–50 labels the frozen pretrained features win clearly: they already separate the digits, so one layer on top is enough. By 200 labels, training from scratch has caught up — there's now enough data to learn the features directly. That's the general rule: transfer learning matters most when labeled data is scarce.

(b) Here pretraining **hurts**: the frozen body does worst and fine-tuning is below training from scratch. Features learned to tell 0–4 apart (a network only needs to separate those five shapes) don't capture what distinguishes 5–9, and starting from them can lead fine-tuning astray. This is **negative transfer**. Real pretrained models avoid it by learning from huge, varied data — millions of images of thousands of kinds — so their features are general enough for almost any new task.

**Quiz answers**

1. Kaiming (He) initialization.
2. To switch dropout off. In training mode it randomly zeroes outputs (and scales the rest up), so predictions would be noisy and change from one call to the next.
3. Any three of: dropout, weight decay, early stopping, a smaller network, more data.
4. Freezing keeps pretrained layers fixed and trains only new layers; fine-tuning updates all layers (usually with a smaller learning rate). Negative transfer is when pretrained features make the new task worse, because the old task didn't teach features the new one needs.
5. The model's parameter values; you also need the architecture code and the preprocessing (e.g., the fitted scaler).

---

# Course project — Neural Net vs. XGBoost

### The brief

Your team keeps hearing that "deep learning beats everything". On tabular data, does it? Using the same credit-card fraud data as Course 5, build a well-trained neural network and compare it fairly with your tuned XGBoost model.

### Data

**Credit Card Fraud Detection** (Kaggle, ULB) — the Course 5 project data. Reuse your time-ordered train / validation / test split.

### Steps

1. **Repo and README** (`fraud-nn-vs-xgboost`), the question first.
2. **Preprocessing.** Scale `Amount` and `Time` (or log-transform `Amount` first); the PCA features are already scaled. Save the scaler.
3. **Imbalance.** Use `BCEWithLogitsLoss(pos_weight=...)` with roughly negatives ÷ positives, and compare with no weighting.
4. **Baseline network.** Two hidden layers (64, 32), ReLU, Adam. Track validation PR AUC each epoch with TorchMetrics (`BinaryAveragePrecision`).
5. **Improve.** Dropout, weight decay, early stopping on validation PR AUC, and a learning-rate search.
6. **Search.** Random search or Optuna over learning rate, hidden sizes, dropout and batch size (about 20 trials).
7. **Repeatability.** Train the final setting with five different seeds; report the mean and spread of validation PR AUC. (Neural networks vary between runs much more than XGBoost does.)
8. **Fair comparison.** Same test set, same metric (PR AUC), same cost-based threshold method as Course 5. Add training time and prediction time.
9. **Ensemble.** Average the network's and XGBoost's predicted probabilities. Does the blend beat both?
10. **README.** Answer the question with numbers: on this data, does the neural network beat XGBoost? When would you choose it anyway?

### What "done" looks like

| Area | Done when… |
|---|---|
| Fairness | Same split, metric and threshold method as the XGBoost model |
| Training | Early stopping on validation PR AUC; best weights restored |
| Imbalance | `pos_weight` compared with no weighting |
| Variability | Five seeds; mean and spread reported |
| Comparison | Accuracy metrics plus training and prediction time |
| Conclusion | Clear answer with a recommendation |

### Stretch goals

- Add **embedding layers** for a categorical feature (e.g. hour of day as a category) — the standard way neural networks handle categories.
- Train on a GPU (Google Colab is free) and compare training time.
- Use the network's last hidden layer as **features** for XGBoost.

---

# Cheat sheet

```python
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

x = torch.tensor(arr, dtype=torch.float32); x.shape; x.to(device); x @ w
model = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, n_out))
sum(p.numel() for p in model.parameters())

# Loss (model outputs raw logits)
nn.BCEWithLogitsLoss(pos_weight=...)   # binary, float 0/1 targets shaped (n, 1)
nn.CrossEntropyLoss()                  # multi-class, long class-index targets
nn.MSELoss()                           # regression

loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
for epoch in range(n):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad(); loss = criterion(model(xb), yb); loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad(): ...           # evaluate

torch.save(model.state_dict(), "m.pt"); model.load_state_dict(torch.load("m.pt"))
p.requires_grad = False                # freeze
```

| Situation | Reach for |
|---|---|
| Binary / multi-class / regression output | 1 logit / k logits / 1 value |
| Hidden layer activation | ReLU (leaky ReLU if neurons die) |
| Optimizer | Adam (lr ~1e-3) to start |
| Overfitting | Dropout, weight decay, early stopping, smaller net |
| Little labeled data | Transfer learning: freeze, then fine-tune |
| Small tabular data | Compare against XGBoost / logistic regression first |

# Glossary

- **Neural network / layer / hidden layer:** stacked transformations / one transformation / a layer between input and output.
- **Tensor:** PyTorch's multi-dimensional array, which can live on a GPU and track gradients.
- **Linear layer:** weighted sums plus biases.
- **Activation function:** a non-linear function between layers (ReLU, sigmoid, softmax).
- **Logits:** raw output scores before sigmoid/softmax.
- **Cross-entropy:** −log of the probability given to the correct class.
- **Gradient / backpropagation / autograd:** slope of the loss for each parameter / computing all gradients backward through the network / PyTorch's automatic gradient system.
- **Gradient descent / learning rate / momentum:** stepping against the gradient / step size / keeping recent direction.
- **Optimizer:** the algorithm that updates parameters (SGD, Adam).
- **Mini-batch / epoch:** a group of rows per update / one pass over all training data.
- **Vanishing gradients:** gradients shrinking through many layers.
- **Dropout / weight decay / early stopping:** randomly zeroing outputs in training / L2 penalty / stopping at the best validation score.
- **Initialization:** how starting weights are chosen (Kaiming, Xavier).
- **Transfer learning / freezing / fine-tuning:** reusing a trained model / keeping layers fixed / continuing to train them.
- **State dict:** a model's saved parameter values.

**Next:** Course 17 — Intermediate Deep Learning with PyTorch.
