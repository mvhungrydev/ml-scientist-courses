# Course 4 — Machine Learning with Tree-Based Models in Python

*Part 1: Core supervised and unsupervised learning · My version of DataCamp's "Machine Learning with Tree-Based Models in Python"*

| | |
|---|---|
| Time | 8–10 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1 (cross-validation, metrics, pipelines, grid search) |
| You'll use | scikit-learn, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | A bike-share demand forecast in its own Git repo |

---

## How to use this course

Same structure as before. This course has five chapters instead of four: trees, the bias-variance tradeoff, bagging and random forests, boosting, and tuning.

Tree-based models are the workhorses of tabular data. In industry, a well-tuned random forest or gradient-boosted model is often the model to beat on spreadsheet-style data. Course 5 (XGBoost) builds directly on Chapter 4 of this course.

### Datasets

- **Breast cancer** (scikit-learn built-in) — classification.
- **Auto MPG** (`seaborn.load_dataset("mpg")`) — 398 cars from 1970–82; predict fuel economy in miles per gallon from cylinders, engine size, horsepower, weight, acceleration, model year and origin. Regression.

### Learning goals

By the end of this course you can:

- Explain how a **decision tree** makes predictions and how it chooses its splits (**Gini**, **entropy**, **squared error**).
- Diagnose problems using the **bias-variance tradeoff** and cross-validation.
- Combine models with **voting**, **bagging** and **random forests**, and evaluate them with **out-of-bag** scores.
- Explain and use **AdaBoost**, **gradient boosting** and **stochastic gradient boosting**.
- Measure **feature importance** — and know when the default measure misleads.
- **Tune** tree models' hyperparameters efficiently.

---

# Chapter 1 — Classification and Regression Trees

### 1.1 What a decision tree is

A decision tree predicts by asking a series of yes/no questions about the features:

```
Is worst radius ≤ 16.8?
├── yes → Is worst concave points ≤ 0.136?
│         ├── yes → benign
│         └── no  → malignant
└── no  → malignant
```

- Each question is a **node**; the first is the **root**.
- The final boxes are **leaves**, which hold the prediction: for classification, the majority class of the training rows that ended there; for regression, their average.
- The number of questions from root to the deepest leaf is the tree's **depth**.

Trees are built by the **CART** algorithm (Classification And Regression Trees), which scikit-learn uses.

Why trees are popular:

- **Easy to explain** — you can literally draw the rules.
- **No scaling needed** — each question looks at one feature at a time, so units don't matter.
- **Capture non-linear patterns and interactions** automatically ("high weight matters, but only for cars with 8 cylinders").

Their big weakness: a single tree overfits easily and changes a lot if the training data changes slightly. Chapters 3 and 4 fix that by combining many trees.

### 1.2 A classification tree

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)

tree = DecisionTreeClassifier(max_depth=2, random_state=1)
tree.fit(X_train, y_train)
print("Test accuracy:", tree.score(X_test, y_test))

plt.figure(figsize=(12, 6))
plot_tree(tree, feature_names=X.columns, class_names=data.target_names, filled=True, rounded=True)
plt.show()
```

Each box shows the question, the impurity (next section), how many training samples reached it, how many of each class (`value`), and the majority class. With only depth 2 — three questions — the tree already scores around 0.9.

You can also print the rules as text, which is handy for documentation:

```python
from sklearn.tree import export_text
print(export_text(tree, feature_names=list(X.columns)))
```

### 1.3 How a tree chooses its questions

At each node, CART tries **every feature** and **every possible split point**, and picks the one that makes the two resulting groups as **pure** as possible — each group as close to a single class as it can get.

Purity is measured with an **impurity** score:

- **Gini impurity** (the default): the chance that two samples drawn at random from the node are of different classes. 0 means the node is pure; for two classes the maximum is 0.5 (a 50/50 mix).
- **Entropy**: from information theory; 0 when pure, 1 for a 50/50 two-class mix. Splitting to reduce entropy is called maximizing **information gain**.

A split's quality is the **impurity decrease**: the parent's impurity minus the weighted average impurity of the two children. CART takes the split with the biggest decrease, then repeats inside each child, until it hits a stopping rule (like `max_depth`) or the nodes are pure.

Compute Gini by hand to make it concrete:

```python
def gini(counts):
    p = np.array(counts) / sum(counts)
    return 1 - np.sum(p ** 2)

print("Pure node [50, 0]:", gini([50, 0]))
print("Even mix [25, 25]:", gini([25, 25]))
print("Root of our tree:", gini(np.bincount(y_train)).round(3))
```

Gini and entropy almost always produce very similar trees. Gini is slightly faster to compute, which is why it's the default.

```python
for criterion in ["gini", "entropy"]:
    m = DecisionTreeClassifier(max_depth=4, criterion=criterion, random_state=1).fit(X_train, y_train)
    print(f"{criterion:>7}: test accuracy {m.score(X_test, y_test):.3f}")
```

### 1.4 Regression trees

For regression, a tree predicts the **average** target of the training rows in each leaf, and chooses splits that most reduce the **squared error** (the variance within each child).

```python
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

mpg = sns.load_dataset("mpg").dropna()
X_mpg = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True)
y_mpg = mpg["mpg"]
Xm_train, Xm_test, ym_train, ym_test = train_test_split(X_mpg, y_mpg, test_size=0.2, random_state=3)

reg_tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=3).fit(Xm_train, ym_train)
lin = LinearRegression().fit(Xm_train, ym_train)

print("Tree RMSE:  ", round(root_mean_squared_error(ym_test, reg_tree.predict(Xm_test)), 2))
print("Linear RMSE:", round(root_mean_squared_error(ym_test, lin.predict(Xm_test)), 2))
```

- `dropna()` removes six cars with missing horsepower. For a quick start that's fine; Chapter 4 of Course 1 showed how to impute instead.
- `min_samples_leaf=5` stops the tree from making leaves with fewer than 5 cars, so no leaf's prediction rests on one or two oddballs.

### 1.5 What a tree's predictions look like

Plot the predictions of a one-feature tree to see their shape:

```python
weight = Xm_train[["weight"]]
order = np.argsort(weight.values.ravel())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, depth in zip(axes, [2, 6]):
    t = DecisionTreeRegressor(max_depth=depth, random_state=3).fit(weight, ym_train)
    ax.scatter(weight, ym_train, alpha=0.4, s=12)
    ax.step(weight.values.ravel()[order], t.predict(weight)[order], where="post", color="red")
    ax.set_title(f"Regression tree, max_depth={depth}")
    ax.set_xlabel("weight (lbs)"); ax.set_ylabel("mpg")
plt.show()
```

Tree predictions are **step functions**: flat within each leaf, jumping between leaves. A shallow tree makes a few big steps (too crude); a deep tree makes many tiny steps that chase individual cars (overfitting). Also note a tree can never predict outside the range of targets it saw in training — it can't **extrapolate** a trend the way a linear model can.

### Chapter 1 exercises

**Exercise 1.1 — Depth vs. accuracy.** For `max_depth` from 1 to 15, fit a classification tree on the breast cancer training data and record training and test accuracy. Plot both. At what depth does the tree start to overfit?

**Exercise 1.2 — One split by hand.** Using only the training data, find the best single split on `worst radius`: try every midpoint between consecutive sorted unique values, compute the weighted Gini of the two sides, and pick the lowest. Compare your threshold with the root node of `DecisionTreeClassifier(max_depth=1)` trained on `X_train[["worst radius"]]`.

```python
values = np.sort(X_train["worst radius"].unique())
thresholds = (values[:-1] + values[1:]) / 2

best = (None, 1.0)
for t in thresholds:
    left = y_train[X_train["worst radius"] <= t]
    right = y_train[X_train["worst radius"] > t]
    # TODO: weighted Gini = (len(left) * gini(left counts) + len(right) * gini(right counts)) / total
    # TODO: keep the threshold with the lowest weighted Gini
```

> Hint: `np.bincount(left, minlength=2)` gives the class counts for one side.

**Exercise 1.3 — Tree vs. linear on MPG with cross-validation.** Compare `DecisionTreeRegressor` (try `max_depth` 3, 5 and 8, all with `min_samples_leaf=5`) and `LinearRegression` on the MPG data using 10-fold CV RMSE. Which wins? Why might the linear model do well here?

### Chapter 1 quiz

1. What does a classification tree's leaf predict? A regression tree's leaf?
2. A node has 40 samples of class A and 0 of class B. What's its Gini impurity?
3. Why don't decision trees need feature scaling?
4. What does `min_samples_leaf` protect against?
5. A tree trained on cars weighing 1,600–5,100 lbs is asked about a 7,000-lb truck. What's special about its prediction?

### Chapter 1 solutions

**Exercise 1.1**

```python
depths = range(1, 16)
train_acc, test_acc = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=1).fit(X_train, y_train)
    train_acc.append(m.score(X_train, y_train))
    test_acc.append(m.score(X_test, y_test))

plt.plot(depths, train_acc, "o-", label="Train")
plt.plot(depths, test_acc, "o-", label="Test")
plt.xlabel("max_depth"); plt.ylabel("Accuracy"); plt.legend()
plt.show()
```

*Why:* training accuracy climbs to 1.0 by about depth 7 — the tree has memorized every training row. Test accuracy peaks early (around depth 3–5) and then stays flat or dips. Past that point extra depth only memorizes noise.

**Exercise 1.2**

```python
def weighted_gini(left, right):
    n = len(left) + len(right)
    return (len(left) * gini(np.bincount(left, minlength=2)) +
            len(right) * gini(np.bincount(right, minlength=2))) / n

values = np.sort(X_train["worst radius"].unique())
thresholds = (values[:-1] + values[1:]) / 2
best_t, best_g = None, 1.0
for t in thresholds:
    left = y_train[X_train["worst radius"] <= t].values
    right = y_train[X_train["worst radius"] > t].values
    g = weighted_gini(left, right)
    if g < best_g:
        best_t, best_g = t, g
print(f"My best threshold: {best_t:.3f} (weighted Gini {best_g:.3f})")

stump = DecisionTreeClassifier(max_depth=1).fit(X_train[["worst radius"]], y_train)
print(f"scikit-learn's threshold: {stump.tree_.threshold[0]:.3f}")
```

*Why:* the two thresholds match. That's all CART does at each node — try every split, keep the purest. It repeats this for every feature and picks the best feature-and-threshold pair overall. A depth-1 tree is called a **stump**; you'll meet stumps again in boosting.

**Exercise 1.3**

```python
from sklearn.model_selection import cross_val_score, KFold

kf = KFold(n_splits=10, shuffle=True, random_state=3)
models = {f"Tree depth {d}": DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=3)
          for d in [3, 5, 8]}
models["Linear"] = LinearRegression()
for name, m in models.items():
    rmse = -cross_val_score(m, X_mpg, y_mpg, cv=kf, scoring="neg_root_mean_squared_error")
    print(f"{name:>13}: {rmse.mean():.2f} ± {rmse.std():.2f}")
```

*Why:* the depth-5 tree and linear regression come out essentially tied (the linear model has a smaller spread across folds). Linear regression does well here because mpg falls fairly smoothly as weight and engine size rise; the tree's advantage is that it can capture curves (mpg drops fast at first, then levels off) without you adding features by hand.

**Quiz answers**

1. Classification: the majority class of the training rows in that leaf. Regression: their mean target.
2. 0 — the node is pure.
3. Each split compares one feature with a threshold, so the feature's units don't affect which split is best.
4. Leaves based on very few training rows, which make noisy, overfitted predictions.
5. It can't go beyond what it saw in training: it predicts the same value as the heaviest cars' leaf. Trees don't extrapolate.

---

# Chapter 2 — The Bias-Variance Tradeoff

### 2.1 Where prediction error comes from

A model's error on new data (its **generalization error**) has three parts:

```
generalization error = bias² + variance + irreducible error
```

- **Bias:** error from the model being **too simple** to capture the true pattern. A straight line fitted to a curve has high bias. High bias = **underfitting**.
- **Variance:** error from the model being **too sensitive to the particular training data**. Train it on a slightly different sample and you get quite different predictions. High variance = **overfitting**.
- **Irreducible error:** noise in the data itself — things the features can't explain. No model can remove it.

As a model gets more complex (a deeper tree, a smaller k in KNN, a larger C), bias goes down and variance goes up. The best model sits at the point where their total is smallest. That's the **bias-variance tradeoff**.

### 2.2 Seeing bias and variance directly

You can't measure bias and variance from one model, but you can by training the same kind of tree **200 times on different random samples** of 100 cars, and predicting every car each time:

- **Bias:** how far the *average* of the 200 predictions is from the true mpg.
- **Variance:** how much the 200 predictions for the same car *spread out*.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True)
y = mpg["mpg"]

rng = np.random.default_rng(0)
for depth in [1, 3, None]:
    preds = []
    for _ in range(200):
        idx = rng.choice(len(X), size=100, replace=False)
        m = DecisionTreeRegressor(max_depth=depth).fit(X.iloc[idx], y.iloc[idx])
        preds.append(m.predict(X))
    preds = np.array(preds)                          # 200 rows (one per tree) x 392 cars
    bias = np.abs(preds.mean(axis=0) - y.values).mean()
    spread = preds.std(axis=0).mean()
    print(f"max_depth={str(depth):>4}: average bias {bias:.2f} mpg   average spread {spread:.2f} mpg")
```

`max_depth=None` means "grow until every leaf is pure". As depth grows, bias falls (the average prediction gets closer to the truth) and spread rises (any single tree depends more on which 100 cars it happened to see). That's the tradeoff in numbers.

### 2.3 Diagnosing with cross-validation

In practice you can't measure bias and variance separately, but you can **diagnose** which one is your problem by comparing training error with cross-validated error:

| Training error | CV error | Diagnosis | What to do |
|---|---|---|---|
| High | High (similar) | High bias — underfitting | More complex model, better features, less regularization |
| Low | Much higher | High variance — overfitting | Simpler model (shallower tree, bigger leaves), more data, regularization, ensembles |
| Low | Low (similar) | Good | Ship it (after a final test-set check) |

```python
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import root_mean_squared_error

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)
kf = KFold(n_splits=10, shuffle=True, random_state=3)

for depth in [1, 4, None]:
    m = DecisionTreeRegressor(max_depth=depth, random_state=3)
    cv_rmse = -cross_val_score(m, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error").mean()
    m.fit(X_train, y_train)
    train_rmse = root_mean_squared_error(y_train, m.predict(X_train))
    print(f"max_depth={str(depth):>4}: train RMSE {train_rmse:.2f}   CV RMSE {cv_rmse:.2f}")
```

- Depth 1: both errors high and similar → high bias.
- No depth limit: training error zero, CV error much higher → high variance.
- Depth 4: the lowest CV error of the three, with a much smaller train–CV gap than the unlimited tree → the sweet spot of these three (some overfitting remains; Exercise 2.1 searches more depths).

### 2.4 Ensembles: combining models

An **ensemble** combines several models' predictions. The simplest is **voting**: train a few *different* models, and for classification take the majority vote (**hard voting**) or average their predicted probabilities (**soft voting**).

Why it helps: if the models make *different* mistakes, those mistakes tend to cancel out in the vote. Ensembles mostly reduce **variance**.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3, random_state=1, stratify=yc)

members = [
    ("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=27))),
    ("tree", DecisionTreeClassifier(min_samples_leaf=0.13, random_state=1)),
]
for name, model in members:
    model.fit(Xc_tr, yc_tr)
    print(f"{name:>7}: {model.score(Xc_te, yc_te):.3f}")

vote = VotingClassifier(estimators=members, voting="hard").fit(Xc_tr, yc_tr)
print(f"{'voting':>7}: {vote.score(Xc_te, yc_te):.3f}")
```

`min_samples_leaf=0.13` — a decimal — means "each leaf must hold at least 13% of the training rows", which keeps the tree very simple.

Voting often matches or beats the best single member, and rarely does much worse. It works best when members are **individually decent** and **make different mistakes** — three nearly identical models gain nothing by voting.

### Chapter 2 exercises

**Exercise 2.1 — Bias-variance curve.** For `max_depth` from 1 to 15 on the MPG training data, compute training RMSE and 10-fold CV RMSE. Plot both. Mark the depth with the lowest CV RMSE, and label the underfitting and overfitting regions on the plot (`plt.text`).

**Exercise 2.2 — Soft voting.** Change the voting ensemble from 2.4 to `voting="soft"`. Compare its test accuracy and ROC AUC with the hard-voting version. Why can't hard voting give a ROC AUC?

> Hint: `roc_auc_score(yc_te, vote_soft.predict_proba(Xc_te)[:, 1])`.

**Exercise 2.3 — Does diversity matter?** Build a voting ensemble of three decision trees that differ only in `random_state` (all with `max_depth=None`). Compare its test accuracy with a single tree's. Then explain in two sentences why it barely helps — and what you'd change to make the trees more different. (Chapter 3 answers this properly.)

### Chapter 2 quiz

1. Which part of the error can no model remove?
2. Training RMSE 0.0, CV RMSE 4.5. Bias problem or variance problem?
3. Training RMSE 6.1, CV RMSE 6.3, and other models get 3.0. What's the problem and one fix?
4. What's the difference between hard and soft voting?
5. Why does voting help more when the models are different from each other?

### Chapter 2 solutions

**Exercise 2.1**

```python
depths = range(1, 16)
train_rmse, cv_rmse = [], []
for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=3)
    cv_rmse.append(-cross_val_score(m, X_train, y_train, cv=kf,
                                    scoring="neg_root_mean_squared_error").mean())
    m.fit(X_train, y_train)
    train_rmse.append(root_mean_squared_error(y_train, m.predict(X_train)))

best = list(depths)[int(np.argmin(cv_rmse))]
plt.plot(depths, train_rmse, "o-", label="Training RMSE")
plt.plot(depths, cv_rmse, "o-", label="CV RMSE")
plt.axvline(best, color="grey", linestyle="--")
plt.text(1.2, max(cv_rmse) * 0.95, "underfitting\n(high bias)")
plt.text(10, max(cv_rmse) * 0.95, "overfitting\n(high variance)")
plt.xlabel("max_depth"); plt.ylabel("RMSE (mpg)"); plt.legend()
plt.show()
print("Best depth:", best)
```

*Why:* the CV curve is U-shaped (or drops and then flattens out higher): too shallow underfits, too deep overfits. The training curve keeps falling to zero, which is why you must never choose depth by training error.

**Exercise 2.2**

```python
from sklearn.metrics import roc_auc_score

vote_soft = VotingClassifier(estimators=members, voting="soft").fit(Xc_tr, yc_tr)
print("Soft voting accuracy:", round(vote_soft.score(Xc_te, yc_te), 3))
print("Soft voting ROC AUC: ", round(roc_auc_score(yc_te, vote_soft.predict_proba(Xc_te)[:, 1]), 3))
```

*Why:* soft voting averages probabilities, so a very confident member can outvote two unsure ones — often a little better than hard voting. Hard voting only outputs class labels (no probabilities), so there's nothing to rank cases by, and ROC AUC needs a ranking.

**Exercise 2.3**

```python
trees = [(f"tree{i}", DecisionTreeClassifier(random_state=i)) for i in range(3)]
same_vote = VotingClassifier(estimators=trees, voting="hard").fit(Xc_tr, yc_tr)
single = DecisionTreeClassifier(random_state=0).fit(Xc_tr, yc_tr)
print("Single tree:", round(single.score(Xc_te, yc_te), 3))
print("Vote of 3 near-identical trees:", round(same_vote.score(Xc_te, yc_te), 3))
```

*Why:* the three trees see the same data and differ only in how ties are broken, so they make almost the same mistakes and the vote changes little. To make them differ, train each on a different random sample of the rows and let each split consider only a random subset of features — that's exactly bagging and random forests.

**Quiz answers**

1. The irreducible error (noise in the data).
2. Variance (overfitting).
3. Bias (underfitting): a more flexible model, better features or less regularization.
4. Hard voting takes the majority class; soft voting averages predicted probabilities.
5. Different models make different mistakes, which cancel out in the vote; identical models make the same mistakes, so nothing cancels.

---

# Chapter 3 — Bagging and Random Forests

### 3.1 Bagging

**Bagging** (short for **b**ootstrap **agg**regat**ing**) makes many versions of *one* model type different by giving each a different training set:

1. Draw a **bootstrap sample**: pick N rows from the N training rows **at random, with replacement** — so some rows appear twice or more and others not at all.
2. Train a model on that sample.
3. Repeat many times (say 100–500).
4. Predict by majority vote (classification) or average (regression).

Deep trees are ideal for bagging: each is low-bias but high-variance, and averaging many of them cancels much of the variance while keeping the low bias.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3, random_state=1, stratify=yc)

single = DecisionTreeClassifier(random_state=1).fit(Xc_tr, yc_tr)
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, n_jobs=-1, random_state=1)
bag.fit(Xc_tr, yc_tr)

print("Single tree:", round(single.score(Xc_te, yc_te), 3))
print("Bagged trees:", round(bag.score(Xc_te, yc_te), 3))
```

`n_jobs=-1` trains trees in parallel on all your CPU cores — bagging is easy to parallelize because every tree is independent.

### 3.2 Out-of-bag (OOB) evaluation

Each bootstrap sample leaves out about **37%** of the rows (the chance a given row is never picked in N draws is about 1/e ≈ 0.37). Those left-out rows are **out-of-bag** for that tree. You can score each row using only the trees that never saw it — a free validation estimate, without a separate split or cross-validation:

```python
bag_oob = BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, oob_score=True,
                            n_jobs=-1, random_state=1).fit(Xc_tr, yc_tr)
print("OOB accuracy: ", round(bag_oob.oob_score_, 3))
print("Test accuracy:", round(bag_oob.score(Xc_te, yc_te), 3))
```

The two numbers should be close. OOB scores are especially handy on big datasets, where cross-validation would mean training the whole ensemble five or ten times.

### 3.3 Random forests

Bagged trees still tend to look alike: if one feature is very strong, almost every tree uses it for the first split, so their mistakes are correlated.

A **random forest** adds a second kind of randomness: at **each split**, a tree may only consider a **random subset of the features**. This forces trees to find other routes, makes them more different from one another, and makes the average more reliable.

- `max_features` sets the subset size. scikit-learn's defaults: `"sqrt"` (√ of the number of features) for classification, and all features (`1.0`) for regression. A common choice for regression is a fraction like `0.33`.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True)
y = mpg["mpg"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

rf = RandomForestRegressor(n_estimators=400, max_features=0.33, min_samples_leaf=2,
                           oob_score=True, n_jobs=-1, random_state=3)
rf.fit(X_train, y_train)

tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=3).fit(X_train, y_train)
print("Single tree test RMSE:", round(root_mean_squared_error(y_test, tree.predict(X_test)), 2))
print("Random forest test RMSE:", round(root_mean_squared_error(y_test, rf.predict(X_test)), 2))
print("Random forest OOB R²:", round(rf.oob_score_, 3))
```

Random forests are a superb default: they rarely need much tuning, handle mixed feature types, aren't fussy about scaling, and don't overfit badly as you add trees — more trees only cost time.

### 3.4 Feature importance

A forest records how much each feature reduced impurity across all its splits and trees. That's `feature_importances_` (sometimes called **mean decrease in impurity**):

```python
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
importances.plot(kind="barh")
plt.title("Random forest feature importances (impurity-based)")
plt.show()
```

Displacement, weight and horsepower — all measures of engine and car size — dominate, along with model year (newer cars were more efficient).

**Two cautions** about impurity-based importance:

- It's computed on **training** data, so it can credit features the model merely used to overfit.
- It **favors features with many unique values** (continuous numbers, IDs) over features with few (yes/no flags), because they offer more possible split points.

**Permutation importance** avoids both: shuffle one feature's values in the **test** set and measure how much the score drops. If shuffling a feature hurts a lot, the model genuinely relies on it.

```python
from sklearn.inspection import permutation_importance

perm = permutation_importance(rf, X_test, y_test, n_repeats=20, random_state=3,
                              scoring="neg_root_mean_squared_error")
perm_imp = pd.Series(perm.importances_mean, index=X.columns).sort_values()
perm_imp.plot(kind="barh")
plt.title("Permutation importance (increase in test RMSE when shuffled)")
plt.show()
```

The two rankings broadly agree here. When they don't, trust permutation importance more. And remember that **correlated features share credit**: weight, displacement and horsepower carry overlapping information, so shuffling one alone may hurt less than you'd expect, because the model can lean on the others.

### Chapter 3 exercises

**Exercise 3.1 — More trees.** For a random forest on the MPG data, plot OOB R² against `n_estimators` from 10 to 500. When does adding trees stop helping?

```python
scores = []
n_list = [10, 25, 50, 100, 200, 300, 500]
for n in n_list:
    m = RandomForestRegressor(n_estimators=n, max_features=0.33, oob_score=True,
                              n_jobs=-1, random_state=3)
    # TODO: fit on the training data and append the OOB score
# TODO: plot n_list against scores
```

**Exercise 3.2 — The effect of max_features.** Compare 10-fold CV RMSE on the MPG training data for random forests with `max_features` of 1, 0.33, 0.66 and 1.0. Which works best? What does `max_features=1.0` turn the forest into?

**Exercise 3.3 — Spot the misleading importance.** Add a column of pure random numbers (`rng.normal(size=len(X))`) and a random 0/1 column to the MPG features. Fit a random forest and compare impurity-based importance with permutation importance (on the test set). Which method is fooled by the random continuous column?

### Chapter 3 quiz

1. What is a bootstrap sample?
2. About what share of rows are out-of-bag for each tree?
3. What extra randomness does a random forest add on top of bagging, and why?
4. Can adding more trees make a random forest overfit badly?
5. Name two weaknesses of impurity-based feature importance.

### Chapter 3 solutions

**Exercise 3.1**

```python
scores = []
n_list = [10, 25, 50, 100, 200, 300, 500]
for n in n_list:
    m = RandomForestRegressor(n_estimators=n, max_features=0.33, oob_score=True,
                              n_jobs=-1, random_state=3).fit(X_train, y_train)
    scores.append(m.oob_score_)

plt.plot(n_list, scores, "o-")
plt.xlabel("n_estimators"); plt.ylabel("OOB R²")
plt.show()
```

*Why:* the score rises quickly and then flattens out after roughly 100–200 trees. With very few trees, scikit-learn may warn that some rows were never out-of-bag; that warning goes away as trees are added. Beyond the flat point, extra trees just cost time.

**Exercise 3.2**

```python
from sklearn.model_selection import cross_val_score, KFold

kf = KFold(n_splits=10, shuffle=True, random_state=3)
for mf in [1, 0.33, 0.66, 1.0]:
    m = RandomForestRegressor(n_estimators=300, max_features=mf, n_jobs=-1, random_state=3)
    rmse = -cross_val_score(m, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error").mean()
    print(f"max_features={mf}: CV RMSE {rmse:.2f}")
```

*Why:* careful with types: the integer `1` means "exactly one feature per split" (very random), while the float `1.0` means "100% of features" — which is plain bagging, with no feature randomness. A middle value usually wins, because it balances strong individual trees against diversity between trees.

**Exercise 3.3**

```python
from sklearn.inspection import permutation_importance

rng = np.random.default_rng(0)
X_noise = X.copy()
X_noise["random_number"] = rng.normal(size=len(X))
X_noise["random_flag"] = rng.integers(0, 2, size=len(X))
Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(X_noise, y, test_size=0.2, random_state=3)

rf_n = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=3).fit(Xn_tr, yn_tr)
impurity = pd.Series(rf_n.feature_importances_, index=X_noise.columns)
perm = pd.Series(permutation_importance(rf_n, Xn_te, yn_te, n_repeats=20,
                                        random_state=3).importances_mean, index=X_noise.columns)
print(pd.DataFrame({"impurity": impurity, "permutation": perm}).round(3).sort_values("impurity"))
```

*Why:* impurity-based importance gives `random_number` a clearly non-zero share — sometimes more than real features — because a continuous column offers many split points for deep trees to memorize noise with. Permutation importance on the test set scores it near zero (or slightly negative), because shuffling noise doesn't hurt predictions on new data. `random_flag` looks unimportant in both, because a 0/1 column offers only one split point.

**Quiz answers**

1. N rows drawn at random, with replacement, from N training rows.
2. About 37% (1/e).
3. Each split considers only a random subset of features, which makes trees more different, so their errors cancel better.
4. No — more trees only stabilize the average. (Individual trees can still be too deep, which is controlled separately.)
5. It's computed on training data, and it favors features with many unique values. (Also: correlated features share or steal credit.)

---

# Chapter 4 — Boosting

### 4.1 The boosting idea

Bagging trains many models **independently and in parallel** and averages them, which mainly reduces variance.

**Boosting** trains models **one after another**, each focusing on the mistakes of the ensemble so far. It typically uses **weak learners** — very simple models such as shallow trees or stumps — and turns them into a strong one. Boosting mainly reduces **bias**, but can overfit if you let it run too long.

### 4.2 AdaBoost

**AdaBoost** (adaptive boosting) works by reweighting rows:

1. Give every training row equal weight; train a weak learner.
2. Increase the weight of rows it got wrong, decrease the weight of rows it got right.
3. Train the next weak learner on the reweighted data — it now concentrates on the hard rows.
4. Repeat. Each learner gets a say in the final vote based on how accurate it was.

A **learning rate** shrinks each learner's say: smaller learning rates need more learners but usually generalize better.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import roc_auc_score

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3, random_state=1, stratify=yc)

stump = DecisionTreeClassifier(max_depth=1, random_state=1)
ada = AdaBoostClassifier(estimator=stump, n_estimators=200, learning_rate=0.5, random_state=1)
ada.fit(Xc_tr, yc_tr)

print("Single stump AUC:", round(roc_auc_score(yc_te, stump.fit(Xc_tr, yc_tr).predict_proba(Xc_te)[:, 1]), 3))
print("AdaBoost AUC:    ", round(roc_auc_score(yc_te, ada.predict_proba(Xc_te)[:, 1]), 3))
```

A single stump — one question — is weak. Two hundred of them, each fixing the previous ones' mistakes, are excellent.

### 4.3 Gradient boosting

**Gradient boosting** is the more general and more widely used form. Instead of reweighting rows, each new tree is trained to predict the **residual errors** of the ensemble so far:

1. Start with a simple prediction (for regression, the mean of `y`).
2. Compute the residuals: actual − predicted.
3. Fit a small tree to predict those residuals.
4. Add that tree's predictions, scaled by the **learning rate**, to the ensemble.
5. Repeat for `n_estimators` rounds.

Each tree is a small correction. ("Gradient" comes from the fact that, for squared error, the residuals are exactly the direction that most reduces the loss — the same "minimize a loss" idea as Course 3, Chapter 2.)

Build two rounds by hand to see it:

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True)
y = mpg["mpg"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

lr = 0.1
pred_train = np.full(len(y_train), y_train.mean())
pred_test = np.full(len(y_test), y_train.mean())
print(f"Round 0: test RMSE {root_mean_squared_error(y_test, pred_test):.2f}")

for round_ in range(1, 101):
    residuals = y_train - pred_train
    t = DecisionTreeRegressor(max_depth=3).fit(X_train, residuals)
    pred_train += lr * t.predict(X_train)
    pred_test += lr * t.predict(X_test)
    if round_ in (1, 2, 10, 50, 100):
        print(f"Round {round_}: test RMSE {root_mean_squared_error(y_test, pred_test):.2f}")
```

Error falls steadily as corrections pile up. scikit-learn's version does the same, with more options:

```python
from sklearn.ensemble import GradientBoostingRegressor

gb = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=3)
gb.fit(X_train, y_train)
print("GradientBoostingRegressor test RMSE:", round(root_mean_squared_error(y_test, gb.predict(X_test)), 2))
```

### 4.4 Learning rate and number of trees

`learning_rate` and `n_estimators` work together: a smaller learning rate needs more trees but usually ends up slightly better and more stable. Unlike random forests, **boosting can overfit if it runs too long**, so watch test (or validation) error by round:

```python
staged_rmse = [root_mean_squared_error(y_test, p) for p in gb.staged_predict(X_test)]
train_rmse = [root_mean_squared_error(y_train, p) for p in gb.staged_predict(X_train)]

plt.plot(train_rmse, label="Training")
plt.plot(staged_rmse, label="Test")
plt.xlabel("Number of trees"); plt.ylabel("RMSE"); plt.legend()
plt.title("Gradient boosting: error by round")
plt.show()
print("Best number of trees on test:", int(np.argmin(staged_rmse)) + 1)
```

`staged_predict` gives the ensemble's predictions after each round, so one fit shows the whole curve. In real work you'd use a validation set or cross-validation for this — not the test set. Course 5 shows **early stopping**, which stops adding trees automatically once validation error stops improving.

### 4.5 Stochastic gradient boosting

Two kinds of randomness, borrowed from bagging and random forests, often make gradient boosting generalize better:

- `subsample < 1.0`: each tree is trained on a random fraction of the rows (sampled **without** replacement).
- `max_features < 1.0`: each split considers a random fraction of the features.

This is **stochastic gradient boosting**. It also makes training faster.

```python
sgb = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                subsample=0.8, max_features=0.75, random_state=3)
sgb.fit(X_train, y_train)
print("Stochastic GB test RMSE:", round(root_mean_squared_error(y_test, sgb.predict(X_test)), 2))
```

For larger datasets (tens of thousands of rows and up), use **`HistGradientBoostingRegressor` / `HistGradientBoostingClassifier`** instead. They bucket feature values into bins first, which makes training dramatically faster, and they handle missing values natively. Course 5's XGBoost is built on the same ideas.

### Chapter 4 exercises

**Exercise 4.1 — AdaBoost learning rate.** For learning rates 0.05, 0.2, 0.5 and 1.0, train AdaBoost (stumps, 300 learners) on the breast cancer data and plot test accuracy against the number of learners using `staged_score`. What do lower learning rates do to the curve?

```python
fig, ax = plt.subplots()
for lr_ in [0.05, 0.2, 0.5, 1.0]:
    m = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                           n_estimators=300, learning_rate=lr_, random_state=1)
    # TODO: fit, then plot list(m.staged_score(Xc_te, yc_te)) with a label
ax.legend(); plt.show()
```

**Exercise 4.2 — Overfit a boosting model on purpose.** Train `GradientBoostingRegressor(n_estimators=2000, learning_rate=0.3, max_depth=5)` on MPG and plot training and test RMSE by round. Where is the best round, and what happens after it?

**Exercise 4.3 — Four models, one table.** Compare a single tree, a random forest, gradient boosting and stochastic gradient boosting on MPG with 10-fold CV RMSE on the training data, using reasonable settings from this chapter. Put the results in a DataFrame sorted from best to worst.

### Chapter 4 quiz

1. What's the key difference between how bagging and boosting train their models?
2. In AdaBoost, what happens to the weight of a row the previous learner got wrong?
3. In gradient boosting, what does each new tree try to predict?
4. Can a gradient-boosting model overfit as you add trees? Can a random forest?
5. What do `subsample` and `max_features` add to gradient boosting?

### Chapter 4 solutions

**Exercise 4.1**

```python
fig, ax = plt.subplots()
for lr_ in [0.05, 0.2, 0.5, 1.0]:
    m = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                           n_estimators=300, learning_rate=lr_, random_state=1).fit(Xc_tr, yc_tr)
    ax.plot(list(m.staged_score(Xc_te, yc_te)), label=f"lr={lr_}")
ax.set_xlabel("Number of learners"); ax.set_ylabel("Test accuracy"); ax.legend()
plt.show()
```

*Why:* high learning rates climb fast but bounce around; low ones climb slowly and smoothly, needing more learners to reach the same accuracy. In practice, pick a modest learning rate and then choose the number of learners by validation.

**Exercise 4.2**

```python
big = GradientBoostingRegressor(n_estimators=2000, learning_rate=0.3, max_depth=5, random_state=3)
big.fit(X_train, y_train)
test_curve = [root_mean_squared_error(y_test, p) for p in big.staged_predict(X_test)]
train_curve = [root_mean_squared_error(y_train, p) for p in big.staged_predict(X_train)]

plt.plot(train_curve, label="Training"); plt.plot(test_curve, label="Test")
plt.xlabel("Round"); plt.ylabel("RMSE"); plt.legend(); plt.show()
print("Best round:", int(np.argmin(test_curve)) + 1, "— final test RMSE:", round(test_curve[-1], 2))
```

*Why:* with a high learning rate and deep trees, test error bottoms out within the first few dozen rounds. After that, training error goes to essentially zero while test error creeps up and stays above its best — textbook overfitting. That's why boosting needs a validation set or early stopping.

**Exercise 4.3**

```python
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor

kf = KFold(n_splits=10, shuffle=True, random_state=3)
models = {
    "Single tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=3),
    "Random forest": RandomForestRegressor(n_estimators=400, max_features=0.33, n_jobs=-1, random_state=3),
    "Gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=3),
    "Stochastic GB": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                               subsample=0.8, max_features=0.75, random_state=3),
}
rows = []
for name, m in models.items():
    rmse = -cross_val_score(m, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")
    rows.append((name, rmse.mean(), rmse.std()))
print(pd.DataFrame(rows, columns=["model", "cv_rmse", "std"]).sort_values("cv_rmse").round(2))
```

*Why:* the ensembles beat the single tree clearly; the random forest and the two boosting models are close to one another on a dataset this small. On bigger, harder datasets, well-tuned boosting usually edges ahead — which is why XGBoost (Course 5) is so popular.

**Quiz answers**

1. Bagging trains models independently on bootstrap samples; boosting trains them one after another, each correcting the ensemble so far.
2. It goes up, so the next learner focuses on it.
3. The residual errors (more generally, the negative gradient of the loss) of the current ensemble.
4. Gradient boosting can — that's why you need validation or early stopping. A random forest doesn't overfit from adding trees.
5. Randomness: each tree sees a random subset of rows and each split a random subset of features, which reduces overfitting and speeds training.

---

# Chapter 5 — Model Tuning

### 5.1 Which hyperparameters matter

| Model | Most important | Also worth tuning |
|---|---|---|
| Decision tree | `max_depth`, `min_samples_leaf` | `max_features`, `criterion`, `ccp_alpha` (pruning) |
| Random forest | `max_features`, `min_samples_leaf` | `n_estimators` (just "enough"), `max_depth` |
| Gradient boosting | `learning_rate` + `n_estimators` (together), `max_depth` | `subsample`, `max_features`, `min_samples_leaf` |

You can list every setting of any model with `model.get_params()`.

### 5.2 Grid search for a tree

```python
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, KFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.2, random_state=1, stratify=yc)
kf = KFold(n_splits=5, shuffle=True, random_state=1)

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=1),
    {"max_depth": [2, 3, 4, 5, 6, None],
     "min_samples_leaf": [1, 0.02, 0.04, 0.08],
     "criterion": ["gini", "entropy"]},
    cv=kf, scoring="roc_auc", n_jobs=-1,
).fit(Xc_tr, yc_tr)

print("Best settings:", grid.best_params_)
print("Best CV AUC:", round(grid.best_score_, 3))
print("Test AUC:", round(roc_auc_score(yc_te, grid.predict_proba(Xc_te)[:, 1]), 3))
```

`grid.cv_results_` holds every combination's score. Turning it into a DataFrame is the easiest way to see which settings matter:

```python
results = pd.DataFrame(grid.cv_results_)
cols = ["param_max_depth", "param_min_samples_leaf", "param_criterion", "mean_test_score", "std_test_score"]
print(results[cols].sort_values("mean_test_score", ascending=False).head(8).round(3))
```

If the top several rows differ only slightly, the model isn't sensitive to those settings, and you can pick the simplest among them.

### 5.3 Random search for a forest

Forests and boosting have more settings and are slower to train, so a full grid quickly becomes expensive. **Random search** samples combinations at random and lets you set the budget with `n_iter`:

```python
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint, uniform

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True)
y = mpg["mpg"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

search = RandomizedSearchCV(
    RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=3),
    {"max_features": uniform(0.2, 0.8),          # random float between 0.2 and 1.0
     "min_samples_leaf": randint(1, 10),         # random integer 1–9
     "max_depth": [None, 6, 10, 15]},
    n_iter=25, cv=KFold(n_splits=5, shuffle=True, random_state=3),
    scoring="neg_root_mean_squared_error", random_state=3, n_jobs=-1,
).fit(X_train, y_train)

print("Best settings:", {k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in search.best_params_.items()})
print("Best CV RMSE:", round(-search.best_score_, 2))
print("Test RMSE:", round(-search.score(X_test, y_test), 2))
```

`uniform(0.2, 0.8)` from SciPy means "start at 0.2, width 0.8" — so values between 0.2 and 1.0. Sampling from ranges instead of fixed lists lets random search try values a grid would skip.

### 5.4 Pruning with ccp_alpha

Instead of stopping a tree early with `max_depth`, you can grow it fully and then **prune** it back: remove branches that add little relative to their complexity. **Cost-complexity pruning** does this with one hyperparameter, `ccp_alpha`: larger values prune more.

```python
full = DecisionTreeClassifier(random_state=1)
path = full.cost_complexity_pruning_path(Xc_tr, yc_tr)
alphas = path.ccp_alphas[:-1]            # the last value prunes to a single node

from sklearn.model_selection import cross_val_score
cv_scores = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=1),
                             Xc_tr, yc_tr, cv=kf).mean() for a in alphas]
best_alpha = alphas[int(np.argmax(cv_scores))]
pruned = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=1).fit(Xc_tr, yc_tr)
print(f"Best ccp_alpha {best_alpha:.4f}: {pruned.get_n_leaves()} leaves, test accuracy {pruned.score(Xc_te, yc_te):.3f}")
```

`cost_complexity_pruning_path` gives you exactly the alpha values at which the tree's shape changes, so there's no guessing a range.

### 5.5 A tuning workflow that doesn't waste time

1. **Start with defaults** and a baseline. A random forest with defaults is often within a few percent of its tuned score.
2. **Tune the most important hyperparameters first** (see 5.1), with coarse ranges.
3. **Use random search** for more than two or three settings; narrow the ranges around the best results and search again (coarse-to-fine).
4. **For boosting**, fix a smallish learning rate (0.05–0.1) and choose the number of trees by validation or early stopping, then tune tree depth.
5. **Stop when gains are smaller than the CV spread** — they're noise.
6. **Test once, at the end.**

Course 12 (Hyperparameter Tuning) goes deeper, including smarter search methods.

### Chapter 5 exercises

**Exercise 5.1 — Read the grid.** From the tree grid search in 5.2, make a pivot table of mean CV AUC with `max_depth` as rows and `min_samples_leaf` as columns (for `criterion="gini"` only). Which setting matters more?

> Hint: filter `results` to gini rows, then `results.pivot_table(index="param_max_depth", columns="param_min_samples_leaf", values="mean_test_score")`. `None` depths may need `.astype(str)` first.

**Exercise 5.2 — Tune gradient boosting.** Use `RandomizedSearchCV` (30 iterations, 5-fold) to tune a `GradientBoostingRegressor` on MPG with `n_estimators` 100–600, `learning_rate` 0.01–0.2, `max_depth` 2–5 and `subsample` 0.6–1.0. Compare the tuned model's test RMSE with the tuned random forest from 5.3.

**Exercise 5.3 — Pruning vs. max_depth.** Compare the pruned tree from 5.4 with the best tree from the 5.2 grid: number of leaves, depth (`get_depth()`), and test accuracy. Which would you rather explain to a doctor?

### Chapter 5 quiz

1. Which two gradient-boosting hyperparameters must be tuned together?
2. Why is random search usually preferred to grid search for random forests and boosting?
3. What does `uniform(0.2, 0.8)` sample from?
4. What does a larger `ccp_alpha` do?
5. Your best two settings differ by 0.002 CV AUC, and the CV standard deviation is 0.015. What should you do?

### Chapter 5 solutions

**Exercise 5.1**

```python
results = pd.DataFrame(grid.cv_results_)
g = results[results["param_criterion"] == "gini"].copy()
g["param_max_depth"] = g["param_max_depth"].apply(str)
print(g.pivot_table(index="param_max_depth", columns="param_min_samples_leaf",
                    values="mean_test_score").round(3))
```

*Why:* look at how much the numbers change along each direction. Typically `min_samples_leaf` matters a lot when depth is unlimited (it's the only thing stopping overfitting), and matters little for shallow trees. Settings interact — which is exactly why you search them together.

**Exercise 5.2**

```python
from sklearn.ensemble import GradientBoostingRegressor

gb_search = RandomizedSearchCV(
    GradientBoostingRegressor(random_state=3),
    {"n_estimators": randint(100, 601),
     "learning_rate": uniform(0.01, 0.19),
     "max_depth": randint(2, 6),
     "subsample": uniform(0.6, 0.4)},
    n_iter=30, cv=KFold(n_splits=5, shuffle=True, random_state=3),
    scoring="neg_root_mean_squared_error", random_state=3, n_jobs=-1,
).fit(X_train, y_train)

print("GB best CV RMSE:", round(-gb_search.best_score_, 2), " test:", round(-gb_search.score(X_test, y_test), 2))
print("RF best CV RMSE:", round(-search.best_score_, 2), " test:", round(-search.score(X_test, y_test), 2))
```

*Why:* the two end up close on this small dataset. `randint(100, 601)` includes 100 and excludes 601. If they're within the CV spread, prefer the random forest: it's less sensitive to its settings, so it's safer to retrain on new data later.

**Exercise 5.3**

```python
best_tree = grid.best_estimator_
for name, m in [("Grid-search tree", best_tree), ("Pruned tree", pruned)]:
    print(f"{name}: depth {m.get_depth()}, leaves {m.get_n_leaves()}, "
          f"test accuracy {m.score(Xc_te, yc_te):.3f}")
```

*Why:* both approaches usually reach similar accuracy. I'd show the doctor whichever has fewer leaves and less depth for the same accuracy — every leaf is a rule they'd need to check. Pruning often finds a smaller tree because it can keep a deep branch where it's useful and cut shallow ones that aren't, which a single `max_depth` can't do.

**Quiz answers**

1. `learning_rate` and `n_estimators`.
2. They have many hyperparameters and are slow to train; random search covers the space with a fixed budget and often finds settings just as good.
3. Values between 0.2 and 1.0 (start 0.2, width 0.8).
4. Prunes more — the tree gets smaller and simpler.
5. Treat them as tied and choose the simpler or faster one — the difference is noise.

---

# Course project — Bike-Share Demand Forecast

### The brief

A city bike-share operator moves bikes between stations by truck every few hours. They want an **hourly forecast of total rentals** so they can plan truck routes and staff. An under-forecast (empty stations, lost rides) costs more than an over-forecast.

### Data

**UCI Bike Sharing Dataset** — Capital Bikeshare in Washington, D.C., 2011–2012. Use `hour.csv`: 17,379 hours with date, season, hour, holiday and working-day flags, weather situation, temperature, "feels like" temperature, humidity, wind speed, and rental counts (`casual`, `registered`, `cnt`). Download it from the UCI Machine Learning Repository ("Bike Sharing").

**Important:** `casual + registered = cnt`. Drop `casual` and `registered` from your features, or your model will cheat — that's data leakage.

### Steps

1. **Repo and README** (`bike-demand-forecast`), problem statement first.
2. **Explore.** Average rentals by hour of day (separately for working days and weekends), by month, and by weather. Write down three patterns you see.
3. **Split by time, not at random.** Train on 2011 through mid-2012 and test on the last few months of 2012. A random split would let the model "see the future". For cross-validation use `TimeSeriesSplit` from scikit-learn.
4. **Baselines:** (a) average rentals for that hour of the week from the training data; (b) linear regression.
5. **Models:** decision tree, random forest, gradient boosting and `HistGradientBoostingRegressor`. Compare with time-series CV, using RMSE and mean absolute error.
6. **Tune** the best two with `RandomizedSearchCV`.
7. **Analyze errors.** Plot actual vs. predicted for two test weeks. When is the model worst — rush hours, bad weather, holidays?
8. **Importance.** Permutation importance on the test period; explain the top five features in plain words.
9. **Under-forecast penalty.** Calculate how often and by how much the model under-forecasts in the busiest hours. Try training on `log1p(cnt)` and converting back — does it change the bias?
10. **README** for the operations manager: how accurate the forecast is in bikes per hour, when to trust it least, and what extra data would help.

### What "done" looks like

| Area | Done when… |
|---|---|
| Leakage | `casual`/`registered` excluded; split is by time; CV is `TimeSeriesSplit` |
| Baselines | Hour-of-week average and linear regression reported |
| Comparison | Four tree models compared in one table with CV spread |
| Errors | Error analysis by hour and weather, with plots |
| Importance | Permutation importance, explained in plain words |
| Repo | README written for an operations manager |

### Stretch goals

- Add **lag features** (rentals one hour ago, same hour yesterday). How much do they help, and how would you use them for real forecasts where future lags aren't known yet?
- Train with a **quantile loss** (`GradientBoostingRegressor(loss="quantile", alpha=0.8)`) to produce a "plan for this many bikes" forecast that under-forecasts only 20% of the time.
- Save the pipeline with `joblib` and write `forecast.py` that reads a CSV of tomorrow's weather forecast and outputs 24 hourly predictions.

---

# Cheat sheet

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, RandomForestRegressor,
                              AdaBoostClassifier, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, VotingClassifier)
from sklearn.inspection import permutation_importance

DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, criterion="gini")
RandomForestRegressor(n_estimators=300, max_features=0.33, oob_score=True, n_jobs=-1)
GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8)
model.feature_importances_                          # impurity-based (training data)
permutation_importance(model, X_test, y_test)       # more trustworthy
gb.staged_predict(X)                                # predictions after each round
tree.cost_complexity_pruning_path(X, y).ccp_alphas
```

| Situation | Reach for |
|---|---|
| Need rules a person can read | A shallow, pruned decision tree |
| Strong default for tabular data | Random forest |
| Best accuracy on tabular data, time to tune | Gradient boosting (HistGradientBoosting / XGBoost) |
| More than ~10k rows with boosting | `HistGradientBoosting*` |
| Want a free validation score | `oob_score=True` on bagging/forests |
| Which features matter | Permutation importance on held-out data |

# Glossary

- **Decision tree / node / leaf / depth:** a model of yes/no questions / one question / an end point with a prediction / the longest path of questions.
- **CART:** the algorithm scikit-learn uses to grow trees.
- **Gini impurity / entropy:** measures of how mixed a node's classes are; 0 = pure.
- **Information gain / impurity decrease:** how much a split reduces impurity.
- **Stump:** a tree with a single split.
- **Bias / variance / irreducible error:** error from too-simple models / from sensitivity to training data / from noise.
- **Ensemble:** a combination of models.
- **Hard / soft voting:** majority class / average of probabilities.
- **Bootstrap sample:** N rows drawn with replacement from N.
- **Bagging:** averaging models trained on bootstrap samples.
- **Out-of-bag (OOB):** rows not in a tree's bootstrap sample; used for a free validation score.
- **Random forest:** bagged trees that also consider a random subset of features at each split.
- **Feature importance (impurity / permutation):** credit from impurity decreases / drop in score when a feature is shuffled.
- **Boosting / weak learner:** training models in sequence to fix earlier mistakes / a simple model only slightly better than guessing.
- **AdaBoost / gradient boosting:** boosting by reweighting rows / by fitting each tree to the current residuals.
- **Learning rate:** how much each boosting step counts.
- **Stochastic gradient boosting:** boosting with random row and feature subsets.
- **Cost-complexity pruning (`ccp_alpha`):** trimming a grown tree; larger alpha = smaller tree.

**Next:** Course 5 — Extreme Gradient Boosting with XGBoost.
