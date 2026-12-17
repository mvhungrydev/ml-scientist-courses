# Course 17 — Intermediate Deep Learning with PyTorch

*Part 4: Deep learning and computer vision · My version of DataCamp's "Intermediate Deep Learning with PyTorch"*

| | |
|---|---|
| Time | 9–11 hours of lessons and exercises, plus 4 hours for the course project |
| You need | Course 16 (tensors, layers, training loops, dropout, transfer learning) and Course 9 for the sequence chapter |
| You'll use | PyTorch, torchvision, TorchMetrics, NumPy, pandas, Pillow, matplotlib |
| You'll finish with | An image classifier and a sequence forecaster, in their own Git repo |

---

## How to use this course

Same structure as before. Course 16 built networks from `nn.Sequential` and linear layers. This course covers the architectures and habits used in real projects:

1. **Robust training** — custom `Dataset` and `nn.Module` classes, optimizers, initialization, batch normalization.
2. **Convolutional neural networks (CNNs)** for images, with data augmentation.
3. **Recurrent neural networks (RNN, LSTM, GRU)** for sequences.
4. **Multi-input and multi-output** models.

### Setup

```bash
pip install torch torchvision torchmetrics pandas pillow matplotlib scikit-learn seaborn
```

### Data

Everything is generated or built in, so the course runs offline:

- **Tabular:** scikit-learn's breast cancer data (Chapter 1).
- **Images:** a **shapes** dataset generated in Chapter 2 — 64×64 pictures of circles, squares and triangles with random size, position, color, rotation and noise — saved as PNG files in folders, just like real image datasets.
- **Sequences:** a simulated hourly electricity-demand series with daily and weekly cycles, a trend and weather effects (Chapter 3).
- **Multi-input/output:** scikit-learn's handwritten digits (Chapter 4).

The course project uses real images and real energy data.

### Learning goals

By the end of this course you can:

- Write custom **`Dataset`** and **`nn.Module`** classes, and choose and configure **optimizers**.
- Fight **unstable gradients** with initialization, better activations and **batch normalization**.
- Load image folders, apply **data augmentation**, and build, train and evaluate **CNNs** — including per-class metrics.
- Turn a time series into **sequence windows** and forecast with **RNN, LSTM and GRU** layers.
- Build models with **several inputs** or **several outputs**, and weight multiple losses.

---

# Chapter 1 — Training Robust Neural Networks

### 1.1 A custom Dataset

`TensorDataset` is fine when everything is already a tensor. Real data usually needs loading and preprocessing per item. A custom **`Dataset`** class needs three methods:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class TabularDataset(Dataset):
    def __init__(self, frame, target_col, scaler):
        self.X = torch.tensor(scaler.transform(frame.drop(columns=target_col)), dtype=torch.float32)
        self.y = torch.tensor(frame[target_col].to_numpy(), dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

data = load_breast_cancer(as_frame=True).frame
train_df, test_df = train_test_split(data, test_size=0.25, random_state=0, stratify=data["target"])
scaler = StandardScaler().fit(train_df.drop(columns="target"))

train_ds = TabularDataset(train_df, "target", scaler)
test_ds = TabularDataset(test_df, "target", scaler)
print(len(train_ds), train_ds[0][0].shape, train_ds[0][1])
```

- `__init__` prepares the data (here: scale and convert once).
- `__len__` returns the number of items.
- `__getitem__` returns one item — a features tensor and its target.

For images, `__getitem__` typically loads a file from disk on demand, so the whole dataset never has to fit in memory.

### 1.2 A custom model with nn.Module

`nn.Sequential` only handles straight chains of layers. Subclassing **`nn.Module`** gives full control — needed for anything with branches, multiple inputs or custom logic:

```python
class Net(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

torch.manual_seed(0)
net = Net(30)
print(net)
print(net(train_ds[:4][0]).shape)
```

- `__init__` creates the layers (always call `super().__init__()` first).
- `forward` describes how data flows. You call `net(x)`, never `net.forward(x)` — calling the module runs important extra machinery.

Training works exactly as in Course 16:

```python
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=128)

def train_model(model, optimizer, epochs=30, loader=train_loader, criterion=nn.BCEWithLogitsLoss()):
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        losses.append(total / len(loader.dataset))
    return losses

def test_accuracy(model, loader=test_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in loader:
            correct += ((model(xb) > 0).float() == yb).sum().item()
    return correct / len(loader.dataset)

torch.manual_seed(0)
net = Net(30)
train_model(net, optim.Adam(net.parameters(), lr=0.001))
print("Test accuracy:", round(test_accuracy(net), 3))
```

### 1.3 Optimizers

| Optimizer | Idea | Notes |
|---|---|---|
| `SGD` | step against the gradient | add `momentum=0.9`; needs a well-chosen learning rate |
| `Adagrad` | smaller steps for often-updated parameters | step sizes shrink over time and can stall |
| `RMSprop` | adapts each parameter's step to its recent gradient size | fixes Adagrad's shrinking |
| `Adam` | RMSprop + momentum | the usual default |
| `AdamW` | Adam with weight decay done properly | common default for large models |

```python
results = {}
for name, make_opt in [("SGD", lambda p: optim.SGD(p, lr=0.01)),
                       ("SGD+momentum", lambda p: optim.SGD(p, lr=0.01, momentum=0.9)),
                       ("Adagrad", lambda p: optim.Adagrad(p, lr=0.01)),
                       ("RMSprop", lambda p: optim.RMSprop(p, lr=0.001)),
                       ("Adam", lambda p: optim.Adam(p, lr=0.001))]:
    torch.manual_seed(0)
    m = Net(30)
    results[name] = train_model(m, make_opt(m.parameters()))
    plt.plot(results[name], label=name)
    print(f"{name:>13}: final train loss {results[name][-1]:.3f}, test accuracy {test_accuracy(m):.3f}")
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend(); plt.show()
```

Adaptive optimizers (RMSprop, Adam) usually make fast progress with default settings; plain SGD without momentum is slowest. On big problems, well-tuned SGD with momentum sometimes generalizes slightly better — which is why both remain in use.

### 1.4 Unstable gradients

Course 16 showed **vanishing** gradients (shrinking through many layers). The opposite problem, **exploding** gradients, makes updates enormous and training diverges (the loss becomes `nan`). Three standard remedies:

**1. Proper initialization.** He/Kaiming initialization for ReLU-family activations keeps signal sizes stable across layers:

```python
class DeepNet(nn.Module):
    def __init__(self, n_features, depth=8, hidden=64, activation=nn.ReLU, batchnorm=False, init=True):
        super().__init__()
        layers, size = [], n_features
        for _ in range(depth):
            lin = nn.Linear(size, hidden)
            if init:
                nn.init.kaiming_uniform_(lin.weight, nonlinearity="relu")
            layers.append(lin)
            if batchnorm:
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(activation())
            size = hidden
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.out(self.body(x))
```

**2. Better activations.** **ELU** (exponential linear unit) is like ReLU for positive inputs but smoothly negative for negative ones: its outputs average closer to zero and it never fully "dies".

```python
x = torch.linspace(-3, 3, 200)
plt.plot(x, nn.ReLU()(x), label="ReLU"); plt.plot(x, nn.ELU()(x), label="ELU")
plt.axhline(0, color="grey", linewidth=0.5); plt.legend(); plt.show()
```

**3. Batch normalization.** A `BatchNorm1d` layer standardizes each feature across the current mini-batch (mean 0, standard deviation 1), then applies a learned scale and shift. It keeps the inputs to every layer in a stable range, which usually lets you train faster, with higher learning rates, and makes deep networks much less sensitive to initialization.

### 1.5 Putting the remedies to the test

Train an 8-layer network four ways:

```python
configs = {
    "ReLU, default init": dict(activation=nn.ReLU, init=False),
    "ReLU, He init": dict(activation=nn.ReLU, init=True),
    "ELU, He init": dict(activation=nn.ELU, init=True),
    "ReLU, He init + BatchNorm": dict(activation=nn.ReLU, init=True, batchnorm=True),
}
for name, cfg in configs.items():
    torch.manual_seed(0)
    m = DeepNet(30, depth=8, **cfg)
    losses = train_model(m, optim.SGD(m.parameters(), lr=0.01, momentum=0.9), epochs=20)
    plt.plot(losses, label=name)
    print(f"{name:>27}: final train loss {losses[-1]:.3f}, test accuracy {test_accuracy(m):.3f}")
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend(); plt.show()
```

With PyTorch's default initialization, this 8-layer ReLU network barely learns at all (training loss stuck near 0.66, test accuracy about 63% — no better than always guessing the majority class): the signal shrinks layer after layer. He initialization alone fixes it; ELU and batch normalization train well too. Remedies like these are what make deep networks trainable.

`BatchNorm1d` behaves differently in training (uses the batch's statistics) and evaluation (uses running averages learned during training) — another reason to always call `model.train()` and `model.eval()`.

### Chapter 1 exercises

**Exercise 1.1 — Dataset from a CSV.** Save the breast-cancer DataFrame to `cancer.csv`. Write a `CsvDataset` class whose `__init__` takes a file path and a fitted scaler, reads the file with pandas, and whose `__getitem__` returns one row. Check that iterating a `DataLoader` over it gives batches of the right shape.

**Exercise 1.2 — A residual block.** Deep networks train better when each block **adds** its input to its output (a "skip connection"): `output = x + block(x)`. Write `ResidualNet` with an input layer (30 → 64), three residual blocks (each `Linear(64, 64) → ReLU → Linear(64, 64)`, added to the block's input, then ReLU), and an output layer. Compare its training loss with `DeepNet(depth=8)` using SGD.

```python
class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.fc1 = nn.Linear(size, size)
        self.fc2 = nn.Linear(size, size)

    def forward(self, x):
        out = self.fc2(torch.relu(self.fc1(x)))
        return ___   # TODO: add the skip connection and apply ReLU
```

**Exercise 1.3 — Exploding gradients and clipping.** Build an 8-layer ReLU network whose weights are initialized **too large**: `nn.init.normal_(layer.weight, mean=0, std=0.5)` for every linear layer (He initialization would use a standard deviation of about 0.18 here). Train it with SGD at `lr=0.01` for 8 epochs and print the loss each epoch — what happens? Then add **gradient clipping** between `loss.backward()` and `optimizer.step()`: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`. Does clipping fix the problem completely? Finally, train the same network with He initialization and no clipping.

### Chapter 1 quiz

1. Which three methods does a custom `Dataset` need?
2. Why subclass `nn.Module` instead of using `nn.Sequential`?
3. What's the difference between Adam and AdamW?
4. What does batch normalization do, and why must you call `model.eval()` when using it?
5. Name three remedies for unstable gradients.

### Chapter 1 solutions

**Exercise 1.1**

```python
data.to_csv("cancer.csv", index=False)

class CsvDataset(Dataset):
    def __init__(self, path, scaler, target_col="target"):
        frame = pd.read_csv(path)
        self.X = torch.tensor(scaler.transform(frame.drop(columns=target_col)), dtype=torch.float32)
        self.y = torch.tensor(frame[target_col].to_numpy(), dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

csv_ds = CsvDataset("cancer.csv", scaler)
xb, yb = next(iter(DataLoader(csv_ds, batch_size=16, shuffle=True)))
print(xb.shape, yb.shape)
```

*Why:* the scaler is fitted on the training split and passed in, so the dataset never refits it on other data. (Strictly, this reads all rows — including the test rows — so in a real project you'd save separate train and test files.)

**Exercise 1.2**

```python
class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.fc1 = nn.Linear(size, size)
        self.fc2 = nn.Linear(size, size)

    def forward(self, x):
        out = self.fc2(torch.relu(self.fc1(x)))
        return torch.relu(x + out)

class ResidualNet(nn.Module):
    def __init__(self, n_features, hidden=64, blocks=3):
        super().__init__()
        self.inp = nn.Linear(n_features, hidden)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden) for _ in range(blocks)])
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.out(self.blocks(torch.relu(self.inp(x))))

for name, model_fn in [("DeepNet (8 layers)", lambda: DeepNet(30, depth=8, init=False)),
                       ("ResidualNet (8 layers)", lambda: ResidualNet(30))]:
    torch.manual_seed(0)
    m = model_fn()
    losses = train_model(m, optim.SGD(m.parameters(), lr=0.01, momentum=0.9), epochs=20)
    print(f"{name}: final train loss {losses[-1]:.3f}, test accuracy {test_accuracy(m):.3f}")
```

*Why:* the skip connection gives gradients a direct path back through the network — the `x +` term passes gradients through unchanged — so deep stacks train as easily as shallow ones. This idea (ResNets, 2015) made networks with hundreds of layers trainable, and every transformer uses it.

**Exercise 1.3**

```python
def big_init_net(std=0.5, he=False, depth=8, hidden=64):
    layers, size = [], 30
    for _ in range(depth):
        lin = nn.Linear(size, hidden)
        if he:
            nn.init.kaiming_uniform_(lin.weight, nonlinearity="relu")
        else:
            nn.init.normal_(lin.weight, mean=0.0, std=std)
        layers += [lin, nn.ReLU()]
        size = hidden
    return nn.Sequential(*layers, nn.Linear(hidden, 1))

def train_clipped(model, lr=0.01, clip=None, epochs=8):
    opt = optim.SGD(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            opt.step()
            total += loss.item() * len(xb)
        losses.append(round(total / len(train_loader.dataset), 3))
    return losses

for name, kwargs, clip in [("std 0.5, no clipping", {}, None),
                           ("std 0.5, clipping", {}, 1.0),
                           ("He init, no clipping", {"he": True}, None)]:
    torch.manual_seed(0)
    print(f"{name:>21}: {train_clipped(big_init_net(**kwargs), clip=clip)}")
```

*Why:* with weights that large, each layer multiplies the signal by roughly 2.8, so after 8 layers outputs and gradients are thousands of times too big. The very first updates throw the weights to absurd values and the loss becomes `nan` (not a number). Clipping caps every update, so training stays finite and the loss falls — but it starts so high (around 100) that the network is still far from useful after 8 epochs. Clipping is a **safety net**, not a cure: the real fix is proper initialization, and with He initialization the same network trains normally without any clipping. Clipping is standard practice for RNNs (Chapter 3) and transformers, where occasional gradient spikes happen even with good initialization.

**Quiz answers**

1. `__init__`, `__len__` and `__getitem__`.
2. For full control over how data flows: branches, multiple inputs or outputs, skip connections, custom logic.
3. AdamW applies weight decay directly to the weights, separately from the adaptive gradient steps; Adam mixes it into the gradients, which weakens it.
4. It standardizes each feature across the mini-batch, then applies a learned scale and shift. In evaluation it must use running averages instead of the current batch's statistics, which `model.eval()` switches on.
5. Any three of: good initialization (He/Kaiming), better activations (ReLU, ELU), batch normalization, gradient clipping, skip connections.

---

# Chapter 2 — Images and Convolutional Neural Networks

### 2.1 Building an image dataset

Real image datasets usually come as one folder per class. Let's generate one: 64×64 color images of circles, squares and triangles, with random size, position, color, rotation and background noise.

```python
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageDraw

def make_shape_image(shape, rng, size=64):
    background = tuple(int(v) for v in rng.integers(0, 80, 3))
    img = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(img)
    color = tuple(int(v) for v in rng.integers(120, 256, 3))
    r = int(rng.integers(10, 22))
    cx, cy = (int(v) for v in rng.integers(r + 2, size - r - 2, 2))
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    else:
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
    img = img.rotate(float(rng.uniform(-30, 30)), center=(cx, cy), fillcolor=background)
    arr = np.array(img).astype(np.int16) + rng.normal(0, 18, (size, size, 3)).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

rng = np.random.default_rng(0)
classes = ["circle", "square", "triangle"]
for split, n in [("train", 300), ("test", 100)]:
    for c in classes:
        os.makedirs(f"shapes/{split}/{c}", exist_ok=True)
        for i in range(n):
            make_shape_image(c, rng).save(f"shapes/{split}/{c}/{i:04d}.png")
print("Images written:", sum(len(files) for _, _, files in os.walk("shapes")))
```

This writes 900 training and 300 test images to `shapes/train/<class>/` and `shapes/test/<class>/`.

### 2.2 Loading images with torchvision

`torchvision.datasets.ImageFolder` reads exactly this layout: each subfolder becomes a class. **Transforms** convert each image to a tensor:

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

basic = transforms.Compose([transforms.ToTensor()])
train_plain = datasets.ImageFolder("shapes/train", transform=basic)
print(train_plain.classes, len(train_plain))

img, label = train_plain[0]
print(img.shape, img.min().item(), img.max().item(), "label:", train_plain.classes[label])

fig, axes = plt.subplots(1, 8, figsize=(14, 2))
for ax, i in zip(axes, np.random.default_rng(1).choice(len(train_plain), 8, replace=False)):
    im, lab = train_plain[int(i)]
    ax.imshow(im.permute(1, 2, 0)); ax.set_title(train_plain.classes[lab], fontsize=9); ax.axis("off")
plt.show()
```

- `ToTensor()` converts a picture to a tensor of shape **(channels, height, width)** — here (3, 64, 64) — with values from 0 to 1.
- matplotlib expects (height, width, channels), hence `permute(1, 2, 0)` for display.

### 2.3 Data augmentation

**Augmentation** applies random changes to training images each time they're loaded — flips, rotations, crops, brightness changes — so the model sees a slightly different version every epoch. It's one of the most effective ways to fight overfitting with images: the model learns that a rotated circle is still a circle.

```python
augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
])
train_aug = datasets.ImageFolder("shapes/train", transform=augment)
test_ds = datasets.ImageFolder("shapes/test", transform=basic)

fig, axes = plt.subplots(1, 6, figsize=(11, 2))
for ax in axes:
    ax.imshow(train_aug[0][0].permute(1, 2, 0)); ax.axis("off")
plt.suptitle("The same training image, augmented six times"); plt.show()
```

Only augment **training** data; test images must stay unchanged. And only use changes that keep the label correct: flipping a "6" vertically makes a "9"; flipping an X-ray left-to-right might matter medically.

### 2.4 Convolutional layers

A linear layer connects every pixel to every unit: a 64×64×3 image would need 12,288 weights per unit, and it would have to learn "circle at the top left" and "circle at the bottom right" separately.

A **convolutional layer** instead slides small **filters** (say 3×3) across the image. Each filter computes a weighted sum of a small patch, producing a **feature map** that's high wherever the filter's pattern (an edge, a corner, a curve) appears. The same filter is used at every position, so:

- far fewer parameters (a 3×3 filter over 3 channels has 27 weights + 1 bias),
- a pattern is detected wherever it appears.

**Pooling** layers shrink feature maps — `MaxPool2d(2)` keeps the maximum of each 2×2 patch, halving width and height — so later layers see bigger areas and computation shrinks.

```python
conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
x = test_ds[0][0].unsqueeze(0)                  # add a batch dimension: (1, 3, 64, 64)
print("conv:", conv(x).shape)
print("conv + pool:", nn.MaxPool2d(2)(conv(x)).shape)
print("conv parameters:", sum(p.numel() for p in conv.parameters()))
```

`padding=1` adds a one-pixel border so a 3×3 filter keeps the output the same size. `unsqueeze(0)` adds the batch dimension that layers expect.

### 2.5 A CNN

A typical small CNN: blocks of convolution → activation → pooling that extract features, then **flatten** into a vector and classify with linear layers.

```python
class ShapeCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),   # 64 -> 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = ShapeCNN()
print("Parameters:", sum(p.numel() for p in model.parameters()))
print(model(x).shape)
```

The number of filters usually grows (16 → 32 → 64) while the image shrinks (64 → 32 → 16 → 8): later layers detect more complex combinations of patterns over larger areas. `64 * 8 * 8` is the size of the flattened feature maps — if you change the architecture, recompute it (or print the shape).

### 2.6 Training and evaluating

```python
import torchmetrics

def train_cnn(model, train_data, epochs=8, lr=0.001):
    loader = DataLoader(train_data, batch_size=32, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"epoch {epoch}: loss {total / len(loader.dataset):.3f}")

def evaluate_cnn(model, data):
    loader = DataLoader(data, batch_size=100)
    acc = torchmetrics.classification.MulticlassAccuracy(num_classes=3, average="micro")
    prec = torchmetrics.classification.MulticlassPrecision(num_classes=3, average=None)
    rec = torchmetrics.classification.MulticlassRecall(num_classes=3, average=None)
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb).argmax(dim=1)
            for metric in (acc, prec, rec):
                metric.update(preds, yb)
    return acc.compute().item(), prec.compute(), rec.compute()

torch.manual_seed(0)
cnn = ShapeCNN()
train_cnn(cnn, train_aug)
accuracy, precision, recall = evaluate_cnn(cnn, test_ds)
print(f"Test accuracy: {accuracy:.3f}")
for c, p, r in zip(test_ds.classes, precision, recall):
    print(f"   {c:>9}: precision {p:.3f}  recall {r:.3f}")
```

- `average=None` returns one value **per class** — the class-level view from Course 1, Chapter 3. `average="micro"` pools all predictions (plain accuracy); `"macro"` averages the per-class scores equally.
- Training takes a minute or two on a laptop CPU; a GPU makes CNNs dramatically faster.

Per-class results show *which* shapes get confused — usually squares and circles when they're small, blurry or rotated.

### Chapter 2 exercises

**Exercise 2.1 — Does augmentation help?** Train the same CNN for 8 epochs without augmentation (`train_plain`), and compare test accuracy and per-class recall with the augmented version. Then make the task harder: regenerate the **test** set with rotations up to ±90° and compare both models again.

> Hint: copy `make_shape_image`, change the rotation range, and write the images to a new folder such as `shapes/test_rotated/`.

**Exercise 2.2 — Confusion matrix.** Compute and plot the 3×3 confusion matrix for the augmented model with `torchmetrics.classification.MulticlassConfusionMatrix`. Show four misclassified test images with their true and predicted labels.

**Exercise 2.3 — Transfer learning with a pretrained CNN.** torchvision provides networks pretrained on ImageNet (1.2 million photos, 1,000 classes). Load `models.resnet18(weights="DEFAULT")`, freeze all its layers, replace its final layer (`model.fc`) with `nn.Linear(512, 3)`, and train only that layer on the shapes for 3 epochs. Resize images to 224×224 and normalize them with ImageNet's means and standard deviations. Compare accuracy and training time with your CNN.

```python
from torchvision import models

resnet_tf = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
# TODO: datasets with resnet_tf; load resnet18; freeze; replace fc; train fc only
```

> The weights download the first time (about 45 MB). Training is slower on a CPU because of the larger images — use 3 epochs.

### Chapter 2 quiz

1. What shape does `ToTensor()` produce for a 64×64 RGB image?
2. Why must augmentation be applied to training data only?
3. Give two advantages of convolutional layers over linear layers for images.
4. What does `MaxPool2d(2)` do?
5. What does `average=None` return in a TorchMetrics classification metric?

### Chapter 2 solutions

**Exercise 2.1**

```python
torch.manual_seed(0)
cnn_plain = ShapeCNN()
train_cnn(cnn_plain, train_plain)

rng_rot = np.random.default_rng(99)
def make_rotated(shape, rng, size=64):
    img = make_shape_image(shape, rng, size)
    return img.rotate(float(rng.uniform(-90, 90)))

for c in classes:
    os.makedirs(f"shapes/test_rotated/{c}", exist_ok=True)
    for i in range(100):
        make_rotated(c, rng_rot).save(f"shapes/test_rotated/{c}/{i:04d}.png")
test_rot = datasets.ImageFolder("shapes/test_rotated", transform=basic)

for name, m in [("no augmentation", cnn_plain), ("augmented", cnn)]:
    a1, _, r1 = evaluate_cnn(m, test_ds)
    a2, _, r2 = evaluate_cnn(m, test_rot)
    print(f"{name:>16}: test {a1:.3f}  rotated test {a2:.3f}  rotated recall {r2.numpy().round(2)}")
```

*Why:* on the ordinary test set, the plain model may even score higher (0.90 vs. 0.85 in testing) — the training and test images come from the same generator, and augmented images are harder to learn in only 8 epochs. On the heavily rotated test set, the augmented model holds up better because it has seen rotated shapes in training. Augmentation pays off most when real-world images vary in ways your training set doesn't fully cover. (Rotating the whole image also rotates the noise pattern and leaves black corners — another kind of variation the models must cope with.)

**Exercise 2.2**

```python
cm_metric = torchmetrics.classification.MulticlassConfusionMatrix(num_classes=3)
cnn.eval()
wrong = []
with torch.no_grad():
    for xb, yb in DataLoader(test_ds, batch_size=100):
        preds = cnn(xb).argmax(1)
        cm_metric.update(preds, yb)
        for img, t, p in zip(xb, yb, preds):
            if t != p:
                wrong.append((img, t.item(), p.item()))
cm = cm_metric.compute().numpy()
plt.imshow(cm, cmap="Blues")
plt.xticks(range(3), classes); plt.yticks(range(3), classes); plt.xlabel("predicted"); plt.ylabel("true")
for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.show()

fig, axes = plt.subplots(1, min(4, len(wrong)), figsize=(9, 2.5), squeeze=False)
for ax, (img, t, p) in zip(axes[0], wrong[:4]):
    ax.imshow(img.permute(1, 2, 0)); ax.set_title(f"true {classes[t]}\npred {classes[p]}", fontsize=8); ax.axis("off")
plt.show()
```

*Why:* rows are true classes and columns predictions, so off-diagonal cells show exactly which confusions happen. Looking at the misclassified images usually explains them: tiny shapes, low contrast against the background, or heavy noise. Error analysis like this tells you what data or augmentation to add next.

**Exercise 2.3**

```python
import time
from torchvision import models

resnet_tf = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
train_rn = datasets.ImageFolder("shapes/train", transform=resnet_tf)
test_rn = datasets.ImageFolder("shapes/test", transform=resnet_tf)

resnet = models.resnet18(weights="DEFAULT")
for p in resnet.parameters():
    p.requires_grad = False
resnet.fc = nn.Linear(512, 3)                     # new layers are trainable by default

opt = optim.Adam(resnet.fc.parameters(), lr=0.001)
t0 = time.perf_counter()
for epoch in range(3):
    resnet.train()
    for xb, yb in DataLoader(train_rn, batch_size=32, shuffle=True):
        opt.zero_grad(); nn.CrossEntropyLoss()(resnet(xb), yb).backward(); opt.step()
print(f"Training time: {time.perf_counter() - t0:.0f}s")
print("ResNet-18 (frozen) test accuracy:", round(evaluate_cnn(resnet, test_rn)[0], 3))
```

*Why:* the pretrained features — learned from millions of photos — already capture edges, corners and curves, so a single new layer learns the shapes quickly. Training takes longer per epoch on a CPU because ResNet-18 is much bigger and works on 224×224 images. On real photos with limited labels (the course project), starting from a pretrained network almost always beats training from scratch.

**Quiz answers**

1. (3, 64, 64) — channels, height, width — with values from 0 to 1.
2. Test data must represent real, unaltered inputs; augmenting it would change what you're measuring.
3. Far fewer parameters (filters are shared across positions), and patterns are detected wherever they appear.
4. Keeps the largest value in each 2×2 patch, halving the width and height.
5. One value per class.

---

# Chapter 3 — Sequences and Recurrent Neural Networks

### 3.1 Sequential data

In sequences, **order matters** and each value depends on what came before: sensor readings, stock prices, words in a sentence. Course 9 handled time series with hand-made lag features. **Recurrent neural networks** learn from the raw sequence directly.

Generate two years of hourly electricity demand with a daily cycle, a weekly cycle, a slow trend and weather effects:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

rng = np.random.default_rng(0)
hours = pd.date_range("2023-01-01", periods=24 * 730, freq="h")
hod, dow, doy = hours.hour.to_numpy(), hours.dayofweek.to_numpy(), hours.dayofyear.to_numpy()

daily = 18 * np.exp(-((hod - 19) ** 2) / 10) + 10 * np.exp(-((hod - 8) ** 2) / 6)        # evening and morning peaks
weekly = np.where(dow >= 5, -12, 0)                                                     # quieter weekends
seasonal = 15 * np.cos(2 * np.pi * (doy - 15) / 365)                                    # winter heating
weather = np.convolve(rng.normal(0, 3, len(hours)), np.ones(48) / 48 * 6, mode="same")  # slow weather swings
demand = 100 + daily + weekly + seasonal + weather + 0.002 * np.arange(len(hours)) + rng.normal(0, 2, len(hours))

series = pd.Series(demand, index=hours, name="demand_mw")
series["2023-01-02":"2023-01-15"].plot(figsize=(11, 3), title="Two weeks of simulated hourly demand")
plt.show()
```

`np.convolve` with a flat window smooths random noise into slow swings lasting days — like real weather.

### 3.2 Sequence datasets

To forecast, slice the series into **windows**: the last 24 × 7 = 168 hours as input, the next hour as the target.

```python
train_s, test_s = series[:"2024-06-30"], series["2024-07-01":]
mean, std = train_s.mean(), train_s.std()

class WindowDataset(Dataset):
    def __init__(self, values, window=168, mean=0.0, std=1.0):
        self.values = torch.tensor((values - mean) / std, dtype=torch.float32)
        self.window = window

    def __len__(self):
        return len(self.values) - self.window

    def __getitem__(self, i):
        x = self.values[i:i + self.window].unsqueeze(-1)          # (window, 1 feature)
        y = self.values[i + self.window]                          # the next value
        return x, y

train_ds = WindowDataset(train_s.to_numpy(), mean=mean, std=std)
test_ds = WindowDataset(test_s.to_numpy(), mean=mean, std=std)
x0, y0 = train_ds[0]
print(len(train_ds), "training windows; x shape", tuple(x0.shape), "y", y0.item())
```

- Values are standardized with the **training** mean and standard deviation.
- Recurrent layers expect input shaped **(batch, sequence length, features)** — `unsqueeze(-1)` adds the feature dimension (one feature: demand).
- The split is **by time** (Course 9): train on the past, test on the future. Shuffling *windows* in the training loader is fine — each window is a complete example — but test windows must all come after the training period.

### 3.3 Recurrent neural networks

A **recurrent layer** reads a sequence one step at a time, keeping a **hidden state** — a vector that summarizes what it has seen so far. At each step it combines the new input with the previous hidden state. After the last step, the hidden state summarizes the whole sequence, and a linear layer turns it into the prediction.

```python
class RNNForecaster(nn.Module):
    def __init__(self, hidden=32, cell=nn.RNN):
        super().__init__()
        self.rnn = cell(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        outputs, _ = self.rnn(x)               # outputs: (batch, seq_len, hidden) — one per time step
        last = outputs[:, -1, :]               # the hidden state after the final step
        return self.out(last).squeeze(-1)

model = RNNForecaster()
print(model(x0.unsqueeze(0)).shape)
```

- `batch_first=True` matches the (batch, sequence, features) layout.
- The layer returns the output at **every** step; for a one-step forecast we keep only the last one.

### 3.4 LSTM and GRU

Plain RNNs struggle with long sequences: gradients pass back through every time step, so they vanish or explode (Chapter 1) and the network forgets early inputs. Two improved cells fix this with **gates** — small learned switches that decide what to keep, forget and output:

- **LSTM** (long short-term memory) keeps a separate long-term "cell state" plus three gates (forget, input, output).
- **GRU** (gated recurrent unit) is a simpler version with two gates; it's faster and often just as good.

In PyTorch they're drop-in replacements — `nn.LSTM` and `nn.GRU` take the same arguments. (`nn.LSTM` returns its states as a pair, which the `_` absorbs.)

### 3.5 Training and comparing

```python
def train_seq(model, epochs=4, lr=0.003):
    loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

def predict_seq(model, data):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in DataLoader(data, batch_size=512):
            preds.append(model(xb))
    return torch.cat(preds).numpy() * std + mean

actual = test_s.to_numpy()[168:]
results = {}
for name, cell in [("RNN", nn.RNN), ("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
    torch.manual_seed(0)
    m = RNNForecaster(cell=cell)
    train_seq(m)
    results[name] = predict_seq(m, test_ds)
    print(f"{name:>4}: test MAE {np.mean(np.abs(results[name] - actual)):.2f} MW")

naive_hour = test_s.to_numpy()[167:-1]              # "next hour = this hour"
naive_week = test_s.to_numpy()[:-168]               # "next hour = same hour last week"
print(f"Naive (last hour): MAE {np.mean(np.abs(naive_hour - actual)):.2f} MW")
print(f"Naive (last week): MAE {np.mean(np.abs(naive_week - actual)):.2f} MW")
```

- Gradient clipping (`clip_grad_norm_`) is standard for recurrent networks.
- Always compare with **naive forecasts** (Course 9). Here, "same as last hour" is strong because demand changes smoothly.

```python
window = slice(0, 24 * 7)
plt.figure(figsize=(11, 3.5))
plt.plot(actual[window], label="actual", linewidth=2)
for name, p in results.items():
    plt.plot(p[window], label=name, alpha=0.8)
plt.legend(); plt.title("One week of next-hour forecasts"); plt.show()
```

Each model trains in about a minute on a laptop CPU here — but recurrent layers process the 168 steps of every window one after another, so training time grows directly with window length (Exercise 3.1 measures it). That sequential processing is exactly what transformers (Course 13) avoid — they look at all steps at once — which is a big reason they've replaced RNNs for most language tasks. For time series, RNNs, tree models with lag features (Course 9) and transformers all remain in use.

### Chapter 3 exercises

**Exercise 3.1 — Window length.** Train a GRU with windows of 24, 72 and 168 hours (3 epochs each). Compare test MAE and training time. Why might a window shorter than one week miss something?

**Exercise 3.2 — Add calendar features.** Give the GRU four input features per time step: demand, `sin(2π·hour/24)`, `cos(2π·hour/24)` and a weekend flag. Modify `WindowDataset` to return `(window, 4)` inputs, and the model to use `input_size=4`. Does it improve MAE?

```python
class MultiFeatureWindows(Dataset):
    def __init__(self, frame, window=168, mean=0.0, std=1.0):
        frame = frame.copy()
        frame["demand"] = (frame["demand"] - mean) / std
        self.X = torch.tensor(frame.to_numpy(), dtype=torch.float32)   # (time, 4)
        self.window = window

    def __len__(self):
        return len(self.X) - self.window

    def __getitem__(self, i):
        # TODO: return the window of all features, and the next demand value
        pass
```

**Exercise 3.3 — Forecasting further ahead.** Change the target to the demand **24 hours** after the window ends. Retrain the GRU and compare with the naive "same hour yesterday" forecast (which uses the value 24 hours before the target). Which wins now?

### Chapter 3 quiz

1. What is an RNN's hidden state?
2. What shape do PyTorch recurrent layers expect with `batch_first=True`?
3. Why do plain RNNs struggle with long sequences, and how do LSTMs and GRUs help?
4. Why is shuffling training windows acceptable while shuffling a time series for a test split isn't?
5. Why are RNNs slow on long sequences compared with transformers?

### Chapter 3 solutions

**Exercise 3.1**

```python
import time
for window in [24, 72, 168]:
    tr = WindowDataset(train_s.to_numpy(), window=window, mean=mean, std=std)
    te = WindowDataset(test_s.to_numpy(), window=window, mean=mean, std=std)
    torch.manual_seed(0)
    m = RNNForecaster(cell=nn.GRU)
    opt = optim.Adam(m.parameters(), lr=0.003)
    t0 = time.perf_counter()
    for _ in range(3):
        m.train()
        for xb, yb in DataLoader(tr, batch_size=64, shuffle=True):
            opt.zero_grad(); nn.MSELoss()(m(xb), yb).backward(); opt.step()
    elapsed = time.perf_counter() - t0
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(xb) for xb, _ in DataLoader(te, batch_size=512)]).numpy() * std + mean
    act = test_s.to_numpy()[window:]
    print(f"window {window:>3}: MAE {np.mean(np.abs(p - act)):.2f} MW, training {elapsed:.0f}s")
```

*Why:* longer windows take proportionally longer to train. For a **next-hour** forecast, the last few hours carry most of the information, so even a 24-hour window does well. A window shorter than a week can't see the weekly cycle directly, which matters more for longer horizons — such as Monday morning after a quiet weekend.

**Exercise 3.2**

```python
class MultiFeatureWindows(Dataset):
    def __init__(self, frame, window=168, mean=0.0, std=1.0):
        frame = frame.copy()
        frame["demand"] = (frame["demand"] - mean) / std
        self.X = torch.tensor(frame.to_numpy(), dtype=torch.float32)
        self.window = window

    def __len__(self):
        return len(self.X) - self.window

    def __getitem__(self, i):
        return self.X[i:i + self.window], self.X[i + self.window, 0]

def calendar_frame(s):
    h = s.index.hour
    return pd.DataFrame({"demand": s.to_numpy(), "hour_sin": np.sin(2 * np.pi * h / 24),
                         "hour_cos": np.cos(2 * np.pi * h / 24),
                         "weekend": (s.index.dayofweek >= 5).astype(float)}, index=s.index)

tr4 = MultiFeatureWindows(calendar_frame(train_s), mean=mean, std=std)
te4 = MultiFeatureWindows(calendar_frame(test_s), mean=mean, std=std)

class GRU4(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.rnn = nn.GRU(input_size=4, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.out(out[:, -1, :]).squeeze(-1)

torch.manual_seed(0)
g4 = GRU4()
opt = optim.Adam(g4.parameters(), lr=0.003)
for _ in range(4):
    g4.train()
    for xb, yb in DataLoader(tr4, batch_size=64, shuffle=True):
        opt.zero_grad(); nn.MSELoss()(g4(xb), yb).backward(); nn.utils.clip_grad_norm_(g4.parameters(), 1.0); opt.step()
g4.eval()
with torch.no_grad():
    p4 = torch.cat([g4(xb) for xb, _ in DataLoader(te4, batch_size=512)]).numpy() * std + mean
print(f"GRU with calendar features: MAE {np.mean(np.abs(p4 - actual)):.2f} MW (plain GRU {np.mean(np.abs(results['GRU'] - actual)):.2f})")
```

*Why:* the network could in principle infer the hour from the shape of the last 168 values, but giving it the clock directly makes that much easier. Calendar features are cheap, safe (always known in advance), and usually help — the same lesson as Course 9.

**Exercise 3.3**

```python
class AheadWindows(WindowDataset):
    def __init__(self, values, window=168, ahead=24, **kw):
        super().__init__(values, window, **kw)
        self.ahead = ahead

    def __len__(self):
        return len(self.values) - self.window - self.ahead + 1

    def __getitem__(self, i):
        x = self.values[i:i + self.window].unsqueeze(-1)
        y = self.values[i + self.window + self.ahead - 1]
        return x, y

tr24 = AheadWindows(train_s.to_numpy(), mean=mean, std=std)
te24 = AheadWindows(test_s.to_numpy(), mean=mean, std=std)
torch.manual_seed(0)
g24 = RNNForecaster(cell=nn.GRU)
opt = optim.Adam(g24.parameters(), lr=0.003)
for _ in range(4):
    g24.train()
    for xb, yb in DataLoader(tr24, batch_size=64, shuffle=True):
        opt.zero_grad(); nn.MSELoss()(g24(xb), yb).backward(); nn.utils.clip_grad_norm_(g24.parameters(), 1.0); opt.step()
g24.eval()
with torch.no_grad():
    p24 = torch.cat([g24(xb) for xb, _ in DataLoader(te24, batch_size=512)]).numpy() * std + mean

vals = test_s.to_numpy()
target24 = vals[168 + 23:]
naive_yesterday = vals[168 + 23 - 24:-24]
print(f"GRU 24h ahead: MAE {np.mean(np.abs(p24 - target24)):.2f}   naive (same hour yesterday): "
      f"{np.mean(np.abs(naive_yesterday - target24)):.2f}")
```

*Why:* 24 hours ahead, "same as last hour" no longer works, so "same hour yesterday" is the baseline to beat. Here the plain GRU **doesn't** beat it (about 6.0 vs. 5.8 MW). The simulated weather drifts over several days, so tomorrow is genuinely hard to predict, and yesterday's values already capture the daily shape. A one-feature GRU trained for four epochs doesn't learn enough to do better. The usual next steps: add calendar features (Exercise 3.2 — they help a lot here because yesterday-based forecasts fail on every weekday/weekend switch), predict the **change** from yesterday rather than the level (Course 9), and train longer. Always check a deep model against the simple baseline before trusting it — sometimes the baseline wins.

**Quiz answers**

1. A vector that summarizes everything the network has read so far in the sequence; it's updated at each step.
2. (batch, sequence length, features).
3. Gradients pass back through every step, so they vanish or explode and early inputs are forgotten. Gates let LSTMs and GRUs learn what to keep and what to forget, carrying information across many steps.
4. Each training window is a complete example, and windows only need to come from the training period; the test period must still come after training, so the model never sees the future.
5. They process steps one after another; transformers process all steps at once in parallel.

---

# Chapter 4 — Multi-Input and Multi-Output Architectures

### 4.1 Why several inputs or outputs?

Real problems often don't fit "one input → one output":

- **Multiple inputs:** a product listing has a photo **and** a description **and** a price; a medical case has a scan **and** patient records. Each input type gets its own processing branch, and the branches are combined.
- **Multiple outputs:** from one photo of a car, predict make **and** model **and** year. One shared body feeds several **heads**. Sharing is efficient, and related tasks often help each other learn.

`nn.Module`'s `forward` method can take and return anything, which makes both easy.

### 4.2 A multi-input model: are these two digits the same?

Input: **two** digit images. Output: are they the same digit? Both images go through the **same** encoder (shared weights), and the two encodings are combined:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
y = torch.tensor(digits.target)
idx_train, idx_test = train_test_split(np.arange(len(X)), test_size=0.3, random_state=0, stratify=digits.target)

class PairDataset(Dataset):
    def __init__(self, indices, n_pairs, seed):
        rng = np.random.default_rng(seed)
        by_class = {c: indices[digits.target[indices] == c] for c in range(10)}
        self.pairs = []
        for k in range(n_pairs):
            if k % 2 == 0:                                         # half the pairs: same digit
                c = rng.integers(10)
                a, b = rng.choice(by_class[c], 2, replace=False)
            else:                                                  # half: different digits
                c1, c2 = rng.choice(10, 2, replace=False)
                a, b = rng.choice(by_class[c1]), rng.choice(by_class[c2])
            self.pairs.append((int(a), int(b)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b = self.pairs[i]
        return X[a], X[b], float(digits.target[a] == digits.target[b])

pair_train = PairDataset(idx_train, 6000, seed=0)
pair_test = PairDataset(idx_test, 2000, seed=1)
```

The test pairs use only test images, so the model is judged on digits it has never seen.

```python
class SameDigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32 * 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, img_a, img_b):
        ea, eb = self.encoder(img_a), self.encoder(img_b)          # the same weights encode both images
        combined = torch.cat([torch.abs(ea - eb), ea * eb], dim=1)  # symmetric ways to compare them
        return self.head(combined).squeeze(-1)

def train_pairs(model, epochs=15):
    opt = optim.Adam(model.parameters(), lr=0.002)
    for _ in range(epochs):
        model.train()
        for a, b, target in DataLoader(pair_train, batch_size=64, shuffle=True):
            opt.zero_grad()
            nn.BCEWithLogitsLoss()(model(a, b), target.float()).backward()
            opt.step()

def pair_accuracy(model):
    model.eval()
    correct = 0
    with torch.no_grad():
        for a, b, target in DataLoader(pair_test, batch_size=500):
            correct += ((model(a, b) > 0).float() == target.float()).sum().item()
    return correct / len(pair_test)

torch.manual_seed(0)
siamese = SameDigitNet()
train_pairs(siamese)
print("Same-digit accuracy on unseen images:", round(pair_accuracy(siamese), 3))
```

- `forward` takes **two** arguments, and the training loop unpacks three items from each batch.
- `torch.cat(..., dim=1)` joins the two comparison vectors side by side.
- `|a − b|` and `a × b` don't change if you swap the images, so the prediction is the same either way round.

This shared-encoder design is called a **Siamese network**. It's the basis of face verification ("is this the same person?"), signature checking and duplicate detection — and of the embedding-similarity ideas behind semantic search.

### 4.3 A multi-output model: digit and ink

One image in, **two** outputs: the digit (10-class classification) and the amount of **ink** (total brightness — a regression target):

```python
ink = X.sum(dim=1)
ink_mean, ink_std = ink[idx_train].mean(), ink[idx_train].std()
ink_z = (ink - ink_mean) / ink_std

class TwoHeadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.digit_head = nn.Linear(64, 10)
        self.ink_head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.body(x)
        return self.digit_head(h), self.ink_head(h).squeeze(-1)

def train_two_heads(model, w_digit=1.0, w_ink=1.0, epochs=40):
    loader = DataLoader(list(zip(X[idx_train], y[idx_train], ink_z[idx_train])), batch_size=32, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=0.002)
    for _ in range(epochs):
        model.train()
        for xb, yb, inkb in loader:
            opt.zero_grad()
            digit_logits, ink_pred = model(xb)
            loss = w_digit * nn.CrossEntropyLoss()(digit_logits, yb) + w_ink * nn.MSELoss()(ink_pred, inkb)
            loss.backward()
            opt.step()

def evaluate_two_heads(model):
    model.eval()
    with torch.no_grad():
        logits, ink_pred = model(X[idx_test])
    acc = (logits.argmax(1) == y[idx_test]).float().mean().item()
    ink_mae = ((ink_pred * ink_std + ink_mean) - ink[idx_test]).abs().mean().item()
    return acc, ink_mae

torch.manual_seed(0)
two = TwoHeadNet()
train_two_heads(two)
acc, mae = evaluate_two_heads(two)
print(f"Digit accuracy {acc:.3f}, ink MAE {mae:.2f} (typical ink {ink[idx_test].mean():.1f})")
```

- A plain Python list of tuples works as a dataset — `DataLoader` batches each part separately.
- The two losses are **added** into one number, so one `backward()` trains both heads and the shared body.

### 4.4 Weighting the losses

The total loss is a weighted sum, and the weights matter: losses on different scales (cross-entropy vs. squared error in other units) can let one task dominate. Here the ink target was standardized so both losses start on similar scales. Explore the trade-off:

```python
rows = []
for w_ink in [0.0, 0.1, 1.0, 10.0]:
    torch.manual_seed(0)
    m = TwoHeadNet()
    train_two_heads(m, w_ink=w_ink)
    acc, mae = evaluate_two_heads(m)
    rows.append({"ink weight": w_ink, "digit accuracy": acc, "ink MAE": mae})
print(pd.DataFrame(rows).round(3))
```

- With weight 0, the ink head is never trained (its MAE is poor).
- As the ink weight grows, ink predictions improve; digit accuracy may slip if the shared body devotes itself to the easier ink task.

Choose weights to match what matters to the business, or tune them on validation data. Normalizing targets — as done here — removes most of the scale problem before you even start.

### Chapter 4 exercises

**Exercise 4.1 — A second input type.** Extend the multi-output idea into a **multi-input** model: predict the digit from (a) the image and (b) a noisy hint — the true digit's parity (0/1), randomly flipped 30% of the time. Build an image branch and a hint branch (`Linear(1, 8)`), concatenate them, and classify. Does the hint help, compared with the image alone?

**Exercise 4.2 — Evaluate both heads with TorchMetrics.** For `two`, compute per-class recall for the digit head (`MulticlassRecall(num_classes=10, average=None)`) and the mean absolute error for the ink head (`torchmetrics.regression.MeanAbsoluteError`). Which digits are hardest?

**Exercise 4.3 — Embeddings from the Siamese network.** Use `siamese.encoder` to embed all test digits, project the 32-dimensional embeddings to 2D with PCA, and plot them colored by digit. Then compare with PCA on the raw pixels. What did the encoder learn?

```python
from sklearn.decomposition import PCA

siamese.eval()
with torch.no_grad():
    emb = siamese.encoder(X[idx_test]).numpy()
# TODO: PCA to 2D for emb and for X[idx_test].numpy(); scatter both, colored by digits.target[idx_test]
```

### Chapter 4 quiz

1. Give a real example of a multi-input problem and one of a multi-output problem.
2. In a Siamese network, why do both inputs go through the same encoder?
3. How do you train a model with two outputs using one optimizer?
4. Why can loss weights matter so much?
5. What happens to a head whose loss weight is zero?

### Chapter 4 solutions

**Exercise 4.1**

```python
rng = np.random.default_rng(0)
parity = (y % 2).float()
noisy_hint = torch.where(torch.tensor(rng.random(len(y)) < 0.3), 1 - parity, parity).unsqueeze(1)

class ImageHintNet(nn.Module):
    def __init__(self, use_hint=True):
        super().__init__()
        self.use_hint = use_hint
        self.img = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.hint = nn.Sequential(nn.Linear(1, 8), nn.ReLU())
        self.head = nn.Linear(64 + (8 if use_hint else 0), 10)

    def forward(self, img, hint):
        h = self.img(img)
        if self.use_hint:
            h = torch.cat([h, self.hint(hint)], dim=1)
        return self.head(h)

for use_hint in [False, True]:
    torch.manual_seed(0)
    m = ImageHintNet(use_hint)
    opt = optim.Adam(m.parameters(), lr=0.002)
    loader = DataLoader(list(zip(X[idx_train], noisy_hint[idx_train], y[idx_train])), batch_size=32, shuffle=True)
    for _ in range(20):
        m.train()
        for xb, hb, yb in loader:
            opt.zero_grad(); nn.CrossEntropyLoss()(m(xb, hb), yb).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        acc = (m(X[idx_test], noisy_hint[idx_test]).argmax(1) == y[idx_test]).float().mean().item()
    print(f"use_hint={use_hint}: test accuracy {acc:.3f}")
```

*Why:* each input type gets its own branch, sized to its information, and the branches meet at `torch.cat`. Here the image alone is already very accurate, so a 70%-reliable hint adds little — and could even mislead slightly. Extra inputs help when they carry information the main input lacks (a product's price alongside its photo, say), not when they repeat it less reliably.

**Exercise 4.2**

```python
import torchmetrics
two.eval()
with torch.no_grad():
    logits, ink_pred = two(X[idx_test])
recall = torchmetrics.classification.MulticlassRecall(num_classes=10, average=None)(logits.argmax(1), y[idx_test])
mae = torchmetrics.regression.MeanAbsoluteError()(ink_pred * ink_std + ink_mean, ink[idx_test])
print("Recall per digit:", recall.numpy().round(3))
print("Ink MAE:", round(mae.item(), 2))
```

*Why:* each head gets the metric that suits its task. In testing, 8, 9 and 1 had the lowest recall (8 at about 0.94) — at 8×8 pixels, an 8 is easily mistaken for a 1, 3 or 9. One model, two metrics — always report each output separately.

**Exercise 4.3**

```python
from sklearn.decomposition import PCA

siamese.eval()
with torch.no_grad():
    emb = siamese.encoder(X[idx_test]).numpy()
labels_test = digits.target[idx_test]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, data) in zip(axes, [("raw pixels", X[idx_test].numpy()), ("Siamese embeddings", emb)]):
    pts = PCA(n_components=2).fit_transform(data)
    sc_ = ax.scatter(pts[:, 0], pts[:, 1], c=labels_test, cmap="tab10", s=8)
    ax.set_title(name)
fig.colorbar(sc_, ax=axes, ticks=range(10))
plt.show()
```

*Why:* the network was never told which digit an image shows — only whether two images match — yet its embeddings tend to group images of the same digit together, more clearly than raw pixels do. That's **metric learning**: learning a space where distance means similarity. It's the same principle as the sentence embeddings used for semantic search in Capstone 2.

**Quiz answers**

1. Multi-input: a product's photo plus description and price; multi-output: a car's make, model and year from one photo (other sensible examples are fine).
2. So both are mapped into the same embedding space and compared fairly; it also halves the parameters.
3. Combine the losses (a weighted sum) into one number and call `backward()` once.
4. Losses on different scales let one task dominate training, and the weights set how much the shared layers serve each task.
5. It receives no gradients, so it never learns.

---

# Course project — Image Classifier + Forecaster

### The brief

Two small, realistic projects in one repo, using the two main architectures of this course:

1. **Scene classifier.** A travel app wants to tag user photos by scene type.
2. **Energy forecaster.** Return to your Course 9 electricity-load project and add a recurrent model.

### Data

- **Intel Image Classification** (Kaggle) — about 25,000 photos of 150×150 pixels in six classes: buildings, forest, glacier, mountain, sea, street. Already split into folders.
- **PJM Hourly Energy Consumption** (Kaggle) — your Course 9 project data.

### Steps — scene classifier

1. **Repo and README** (`cnn-and-rnn-projects`), both problem statements first.
2. **Load** with `ImageFolder`; check class balance and look at 20 sample photos.
3. **Baseline CNN** from Chapter 2, resized to 64×64 for speed, with augmentation. Train on a sample if your machine is slow.
4. **Transfer learning:** ResNet-18 (or a newer model like EfficientNet-B0) pretrained on ImageNet — first frozen, then fine-tuned with a small learning rate.
5. **Evaluate:** accuracy, per-class precision and recall, and the confusion matrix. Which scenes get confused (glacier vs. mountain?) — and look at examples.
6. **Speed:** training time per epoch on CPU and (optionally) a free GPU such as Google Colab.

### Steps — energy forecaster

7. **Windows:** 168-hour input windows with calendar features (Exercise 3.2); target = the next 24 hours (one output per hour — a 24-unit output layer).
8. **Models:** GRU and LSTM, compared with your Course 9 tree model and with naive forecasts, using the same time-ordered test year.
9. **Error analysis** by hour of day and month, as in Course 9.
10. **README:** for each project, what worked, what didn't, and what you'd try with more time.

### What "done" looks like

| Area | Done when… |
|---|---|
| CNN | Baseline CNN trained with augmentation; per-class metrics reported |
| Transfer learning | Frozen and fine-tuned pretrained models compared with the baseline |
| Errors | Confusion matrix and examples of mistakes discussed |
| RNN | GRU and LSTM 24-hour forecasts vs. tree model and naive baselines |
| Fairness | Same test year and metrics as Course 9 |
| README | Both projects summarized with results and next steps |

### Stretch goals

- **Grad-CAM** heatmaps showing which parts of a photo the CNN used (the `pytorch-grad-cam` package).
- A **multi-output** scene model that also predicts "indoor/outdoor" or "has people".
- Export the scene classifier with `torch.export` or ONNX and serve it from a FastAPI endpoint.

---

# Cheat sheet

```python
class MyData(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

class MyNet(nn.Module):
    def __init__(self): super().__init__(); self.layer = nn.Linear(...)
    def forward(self, x): return self.layer(x)

nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu"); nn.BatchNorm1d(n); nn.ELU()
nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optim.SGD(p, lr, momentum=0.9) | optim.RMSprop | optim.Adam | optim.AdamW

# Images
datasets.ImageFolder("dir", transform=transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()]))
nn.Conv2d(in_c, out_c, kernel_size=3, padding=1); nn.MaxPool2d(2); nn.BatchNorm2d(c); nn.Flatten()
models.resnet18(weights="DEFAULT"); model.fc = nn.Linear(512, n_classes)

# Sequences — input (batch, seq_len, features)
nn.RNN / nn.LSTM / nn.GRU(input_size, hidden_size, batch_first=True)
out, _ = rnn(x); last = out[:, -1, :]

# Several inputs / outputs
def forward(self, a, b): ...; torch.cat([ea, eb], dim=1)
loss = w1 * loss1 + w2 * loss2; loss.backward()

torchmetrics.classification.MulticlassRecall(num_classes=k, average=None)
```

| Situation | Reach for |
|---|---|
| Custom data loading | `Dataset` subclass |
| Branches, several inputs/outputs | `nn.Module` subclass |
| Deep net trains badly | He init, BatchNorm, ELU/ReLU, skip connections, gradient clipping |
| Images | CNN + augmentation; pretrained CNN if labels are few |
| Sequences | GRU/LSTM (with clipping); compare with lag-feature models |
| Related tasks | Shared body + several heads, weighted losses |
| "Are these the same?" | Siamese network |

# Glossary

- **`Dataset` / `nn.Module`:** classes defining how to load items / how data flows through a model.
- **Optimizer (SGD, Adagrad, RMSprop, Adam, AdamW):** rules for updating weights from gradients.
- **Exploding gradients / gradient clipping:** updates growing out of control / capping the gradient's size.
- **ELU:** an activation like ReLU but smoothly negative for negative inputs.
- **Batch normalization:** standardizing layer inputs per mini-batch, with a learned scale and shift.
- **Skip (residual) connection:** adding a block's input to its output.
- **Data augmentation:** random label-preserving changes to training inputs.
- **Convolution / filter / feature map:** sliding a small weighted window across an image / the window / its output.
- **Pooling:** shrinking feature maps (e.g. max of each 2×2 patch).
- **CNN:** a network built from convolutional and pooling layers.
- **RNN / hidden state:** a network that reads sequences step by step / its running summary.
- **LSTM / GRU:** recurrent cells with gates that control memory.
- **Siamese network:** two inputs encoded by the same network and compared.
- **Multi-output head / loss weighting:** a separate output layer per task / combining task losses with weights.
- **Metric learning:** learning an embedding space where distance reflects similarity.

**Next:** Course 18 — Image Processing in Python.
