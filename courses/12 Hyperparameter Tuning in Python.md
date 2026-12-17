# Course 12 — Hyperparameter Tuning in Python

*Part 2: Data preparation, features and validation · My version of DataCamp's "Hyperparameter Tuning in Python"*

| | |
|---|---|
| Time | 6–8 hours of lessons and exercises, plus 3 hours for the course project |
| You need | Courses 1, 4 and 11 (cross-validation and nested CV) |
| You'll use | scikit-learn, Optuna, pandas, NumPy, matplotlib |
| You'll finish with | A "tuning showdown" comparing search methods on cost and benefit, in its own Git repo |

---

## How to use this course

Same structure as before. Install Optuna first:

```bash
pip install optuna
```

You've tuned models with `GridSearchCV` and `RandomizedSearchCV` in several courses. This course makes tuning a skill of its own: what to tune, how each search method works under the hood (you'll write simple versions yourself), smarter methods that **learn from earlier tries** — successive halving, Bayesian optimization and genetic algorithms — and how to decide when tuning is worth the compute.

The original DataCamp course uses Hyperopt and TPOT. This version uses **Optuna**, which is the most widely used library for this today; the ideas carry over directly.

### Dataset

A synthetic **credit-risk-style** classification problem made with `make_classification`: 4,000 applicants, 20 features (8 informative, the rest redundant or noise), 5% label noise, classes moderately hard to separate. Synthetic data lets us control difficulty and keeps every search fast. The course project uses real data.

### Learning goals

By the end of this course you can:

- Tell **parameters** from **hyperparameters**, and decide which hyperparameters are worth tuning.
- Write a **grid search** yourself, count its cost, and use and read `GridSearchCV` fully.
- Write a **random search** yourself, choose good **sampling distributions**, and explain why random often beats grid.
- Use **successive halving** to spend compute on promising settings.
- Run **coarse-to-fine**, **Bayesian (Optuna)** and **genetic** searches, and compare all methods on score **and** cost.

---

# Chapter 1 — Hyperparameters and Parameters

### 1.1 Parameters: learned from data

**Parameters** are what `fit` learns. You don't set them; you inspect them.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=4000, n_features=20, n_informative=8, n_redundant=4,
                           flip_y=0.05, class_sep=0.8, random_state=0)
X = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
coefs = pd.Series(logreg[-1].coef_[0], index=X.columns)
print("Logistic regression parameters (coefficients), largest five:")
print(coefs.abs().sort_values(ascending=False).head(5).round(3))
```

For a random forest, the parameters are the split features and thresholds inside every tree:

```python
rf = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=0).fit(X_train, y_train)
first_tree = rf.estimators_[0].tree_
print("Root split: feature", X.columns[first_tree.feature[0]], "at", round(first_tree.threshold[0], 3))
print("Nodes in the first tree:", first_tree.node_count)
```

### 1.2 Hyperparameters: set before training

**Hyperparameters** control *how* learning happens: regularization strength, tree depth, number of trees, learning rate. You choose them. Every model has many:

```python
print(len(RandomForestClassifier().get_params()), "settings for a random forest")
print(RandomForestClassifier().get_params())
```

Not all are worth tuning. Three kinds:

- **Ones that matter a lot**, tuned almost always: e.g. `C` for logistic regression; `max_depth`, `min_samples_leaf`, `max_features` for forests; `learning_rate`, number of trees and depth for boosting.
- **Ones that rarely matter much** once reasonable: e.g. `n_estimators` for a forest (more is just slower), `criterion`.
- **Ones that aren't about accuracy at all**: `n_jobs` (speed), `random_state` (repeatability), `verbose`. **Never tune these.**

Library documentation and experience (yours and others') tell you which is which. When in doubt, check the sensitivity with a validation curve.

### 1.3 Validation curves: one hyperparameter at a time

A **validation curve** shows cross-validated scores across a range of one hyperparameter:

```python
from sklearn.model_selection import validation_curve

depths = [1, 2, 3, 4, 6, 8, 12, 16, None]
train_s, val_s = validation_curve(
    RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1),
    X_train, y_train, param_name="max_depth", param_range=depths, cv=skf, scoring="roc_auc")

labels = [str(d) for d in depths]
plt.plot(labels, train_s.mean(axis=1), "o-", label="training")
plt.plot(labels, val_s.mean(axis=1), "o-", label="validation")
plt.xlabel("max_depth"); plt.ylabel("ROC AUC"); plt.legend()
plt.title("Validation curve")
plt.show()
```

Read it like the bias-variance plots from Courses 4 and 11: shallow trees underfit; validation AUC rises, then flattens. For forests, extra depth often doesn't hurt validation much — averaging protects against overfitting — so a flat curve on the right is common.

A flat validation curve is valuable information: that hyperparameter **doesn't need tuning** on this problem.

### 1.4 Learning curves for tuning decisions

A **learning curve** over the number of trees shows when adding more stops paying off:

```python
n_list = [10, 25, 50, 100, 200, 400]
scores = [cross_val_score(RandomForestClassifier(n_estimators=n, random_state=0, n_jobs=-1),
                          X_train, y_train, cv=skf, scoring="roc_auc").mean() for n in n_list]
plt.plot(n_list, scores, "o-"); plt.xlabel("n_estimators"); plt.ylabel("CV ROC AUC")
plt.title("More trees: diminishing returns")
plt.show()
```

Score rises steeply up to ~100 trees and then barely moves. So: **set** `n_estimators` to "enough" (e.g. 200–300) instead of searching over it — that saves the whole search a lot of time.

### 1.5 Good habits before any search

1. **Start with defaults** and record the baseline score.
2. **Choose the metric** that matches the business need (Courses 1 and 11).
3. **Pick 2–4 hyperparameters** that matter, with sensible ranges — on a **log scale** for things like `C`, `alpha` and learning rates, which matter by orders of magnitude.
4. **Fix** the others (including "enough" trees).
5. **Budget** the compute: number of settings × folds × time per fit.

```python
import time
t0 = time.perf_counter()
base = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
                       X_train, y_train, cv=skf, scoring="roc_auc")
per_cv = time.perf_counter() - t0
print(f"Default forest: CV AUC {base.mean():.4f} ± {base.std():.4f}, {per_cv:.1f}s per 5-fold run")
print(f"A 100-setting search would take about {100 * per_cv / 60:.1f} minutes")
```

### Chapter 1 exercises

**Exercise 1.1 — Parameters you can't set.** For a `DecisionTreeClassifier(max_depth=3)` fitted on the training data, print the number of leaves, the features used at each split, and the thresholds (`tree_.feature`, `tree_.threshold`; leaves have feature `-2`). Then explain which of these are parameters and which hyperparameter controls how many there are.

**Exercise 1.2 — Sensitivity check.** Draw validation curves for logistic regression's `C` (`np.logspace(-4, 2, 13)`) and for the random forest's `min_samples_leaf` (1, 2, 5, 10, 20, 50). Which needs tuning more on this data?

> Hint: in a pipeline made with `make_pipeline`, `C` is called `logisticregression__C`.

**Exercise 1.3 — Which settings matter?** Fit 30 random forests with **random** settings for `max_depth` (2–20 or None), `min_samples_leaf` (1–50), `max_features` (0.1–1.0) and `criterion` (gini, entropy), recording CV AUC for each. Then fit a small linear regression (or plot each setting against the score) to see which hyperparameter explains most of the variation in score.

### Chapter 1 quiz

1. Give two examples of parameters and two of hyperparameters for a random forest.
2. Why should you never tune `n_jobs` or `random_state`?
3. What does a flat validation curve tell you?
4. Why search `C` or learning rates on a log scale?
5. What's the first thing to do before any tuning?

### Chapter 1 solutions

**Exercise 1.1**

```python
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
tree = dt.tree_
print("Leaves:", dt.get_n_leaves())
for node in range(tree.node_count):
    if tree.feature[node] != -2:
        print(f"node {node}: {X.columns[tree.feature[node]]} <= {tree.threshold[node]:.3f}")
```

*Why:* the split features and thresholds are parameters — learned from the data. `max_depth=3` is the hyperparameter that limits them: at most 7 splits and 8 leaves. Change the hyperparameter and `fit` learns a different number of parameters.

**Exercise 1.2**

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
Cs = np.logspace(-4, 2, 13)
tr, va = validation_curve(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                          X_train, y_train, param_name="logisticregression__C", param_range=Cs,
                          cv=skf, scoring="roc_auc")
axes[0].semilogx(Cs, va.mean(1), "o-"); axes[0].set_title("LogReg: C")

leaves = [1, 2, 5, 10, 20, 50]
tr2, va2 = validation_curve(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1),
                            X_train, y_train, param_name="min_samples_leaf", param_range=leaves,
                            cv=skf, scoring="roc_auc")
axes[1].plot(leaves, va2.mean(1), "o-"); axes[1].set_title("Forest: min_samples_leaf")
plt.show()
```

*Why:* logistic regression's AUC collapses when C is tiny (too much regularization) and is flat across a wide range above that — so it only needs a rough setting. The forest's curve slides as leaves grow larger. Comparing the vertical range of each curve shows which setting is worth search effort.

**Exercise 1.3**

```python
rng = np.random.default_rng(1)
rows = []
for _ in range(30):
    params = {"max_depth": [None, *range(2, 21)][rng.integers(0, 20)],
              "min_samples_leaf": int(rng.integers(1, 51)),
              "max_features": float(rng.uniform(0.1, 1.0)),
              "criterion": ["gini", "entropy"][rng.integers(0, 2)]}
    s = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1, **params),
                        X_train, y_train, cv=skf, scoring="roc_auc").mean()
    rows.append({**params, "auc": s})
runs = pd.DataFrame(rows)
runs["depth_num"] = runs["max_depth"].fillna(30)
runs["is_entropy"] = (runs["criterion"] == "entropy").astype(int)
print(runs[["depth_num", "min_samples_leaf", "max_features", "is_entropy", "auc"]].corr()["auc"].round(2))
```

*Why:* the correlation of each setting with the score gives a rough sense of which ones drive performance. Typically `min_samples_leaf` and `max_depth` matter more than `criterion`. This "random runs then analyze" approach is also how Optuna's importance tools work (Chapter 4).

**Quiz answers**

1. Parameters: split features, thresholds, leaf values. Hyperparameters: `max_depth`, `min_samples_leaf`, `max_features`, `n_estimators`.
2. They don't change what the model learns about the data — only speed and repeatability.
3. That hyperparameter barely affects performance on this problem, so it doesn't need tuning.
4. Their effect is spread over orders of magnitude; a linear grid would waste most tries on large values.
5. Fit the default model and record a baseline score.

---

# Chapter 2 — Grid Search

### 2.1 Grid search by hand

**Grid search** tries every combination from lists of values. Writing it yourself shows exactly what the library does:

```python
import itertools
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier

X, y = make_classification(n_samples=4000, n_features=20, n_informative=8, n_redundant=4,
                           flip_y=0.05, class_sep=0.8, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def manual_grid_search(grid, X, y, cv):
    names = list(grid)
    results = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(names, values))
        model = HistGradientBoostingClassifier(random_state=0, **params)
        score = cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()
        results.append({**params, "score": score})
    return pd.DataFrame(results).sort_values("score", ascending=False)

grid = {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 4, 8]}
t0 = time.perf_counter()
manual = manual_grid_search(grid, X_train, y_train, skf)
print(manual.head().round(4))
print(f"{len(manual)} combinations x 5 folds = {len(manual) * 5} fits in {time.perf_counter() - t0:.1f}s")
```

`itertools.product` generates every combination of the lists — here 3 × 3 = 9.

`HistGradientBoostingClassifier` (Course 4) is used throughout this course because it's fast and has several settings that really matter.

### 2.2 Grids grow fast

The number of fits is **product of list lengths × folds**:

```python
def grid_cost(grid, folds=5):
    return int(np.prod([len(v) for v in grid.values()])) * folds

small = {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 4, 8]}
bigger = {**small, "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [10, 20, 50], "l2_regularization": [0, 0.1, 1]}
print("Small grid:", grid_cost(small), "fits")
print("Bigger grid:", grid_cost(bigger), "fits")
```

Adding three hyperparameters with three values each multiplies the cost by 27. This **combinatorial explosion** is grid search's main weakness.

### 2.3 GridSearchCV in full

```python
gs = GridSearchCV(
    estimator=HistGradientBoostingClassifier(random_state=0),
    param_grid={"learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 4, 8]},
    scoring="roc_auc",
    cv=skf,
    refit=True,                 # refit the best setting on all the training data
    n_jobs=-1,                  # use all CPU cores
    return_train_score=True,    # also record training scores (to see overfitting)
)
gs.fit(X_train, y_train)

print("Best params:", gs.best_params_)
print("Best CV score:", round(gs.best_score_, 4))
print("Best index in results:", gs.best_index_)
print("Refit model:", gs.best_estimator_)
```

Key inputs:

- `param_grid` can also be a **list of dictionaries** to search separate sub-grids (e.g. different settings for different `solver`s), avoiding invalid combinations.
- `scoring` can be a dictionary of several metrics; then `refit` names the one that chooses the winner.
- `refit=True` means `gs.predict` uses the best model, retrained on all the training data.

### 2.4 Reading the results

```python
res = pd.DataFrame(gs.cv_results_)
print(res.columns.tolist()[:12])

table = res.pivot_table(index="param_max_depth", columns="param_learning_rate", values="mean_test_score")
print(table.round(4))

plt.imshow(table, cmap="viridis")
plt.xticks(range(table.shape[1]), table.columns); plt.yticks(range(table.shape[0]), table.index)
plt.xlabel("learning_rate"); plt.ylabel("max_depth"); plt.colorbar(label="CV ROC AUC")
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        plt.text(j, i, f"{table.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontsize=9)
plt.title("Grid search results")
plt.show()

res["overfit_gap"] = res["mean_train_score"] - res["mean_test_score"]
print(res[["params", "mean_test_score", "overfit_gap", "mean_fit_time"]].sort_values("mean_test_score", ascending=False).head().round(4))
```

The heatmap shows how the two settings **interact**; the overfitting gap and fit time show the cost of each setting. The best score isn't the only thing that matters: a slightly lower score with a smaller gap and half the fit time may be the better choice.

### Chapter 2 exercises

**Exercise 2.1 — Iterative grid search.** Instead of searching two hyperparameters together, tune `max_depth` first (with `learning_rate=0.1`), fix the best, then tune `learning_rate`. Compare the result and the number of fits with the joint 3 × 3 grid. When could tuning one at a time miss the best combination?

**Exercise 2.2 — List of grids.** Search logistic regression with two sub-grids in one `GridSearchCV`: (a) `solver="lbfgs"` with `C` in `np.logspace(-3, 2, 6)`; (b) `solver="saga"`, `l1_ratio=1` (L1 penalty) with the same `C` values. Use a pipeline with a scaler. Which wins?

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))])
param_grid = [
    {"lr__solver": ["lbfgs"], "lr__C": np.logspace(-3, 2, 6)},
    # TODO: second dictionary for saga with l1_ratio=1
]
```

**Exercise 2.3 — Multi-metric grid.** Rerun the 3 × 3 `GridSearchCV` with `scoring={"auc": "roc_auc", "f1": "f1"}` and `refit="auc"`. Do the AUC winner and the F1 winner agree?

### Chapter 2 quiz

1. How many fits does a grid of 4 × 5 × 3 values take with 5-fold CV?
2. What is the combinatorial explosion?
3. What does `refit=True` do?
4. Why pass a list of dictionaries as `param_grid`?
5. Name two things to look at in `cv_results_` besides the best score.

### Chapter 2 solutions

**Exercise 2.1**

```python
step1 = manual_grid_search({"max_depth": [2, 4, 8], "learning_rate": [0.1]}, X_train, y_train, skf)
best_depth = int(step1.iloc[0]["max_depth"])
step2 = manual_grid_search({"max_depth": [best_depth], "learning_rate": [0.03, 0.1, 0.3]}, X_train, y_train, skf)
print("One at a time:", step2.iloc[0].to_dict(), "using", (len(step1) + len(step2)) * 5, "fits")
print("Joint grid:   ", manual.iloc[0].to_dict(), "using", len(manual) * 5, "fits")
```

*Why:* one-at-a-time used 6 settings instead of 9 and often lands on the same or a nearby answer. It can miss the best when hyperparameters **interact** — for boosting, the best depth depends on the learning rate (deeper trees with a lower rate, for example). The fewer interactions, the safer one-at-a-time is.

**Exercise 2.2**

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))])
param_grid = [
    {"lr__solver": ["lbfgs"], "lr__C": np.logspace(-3, 2, 6)},
    {"lr__solver": ["saga"], "lr__l1_ratio": [1], "lr__C": np.logspace(-3, 2, 6)},
]
g = GridSearchCV(pipe, param_grid, cv=skf, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
print(g.best_params_, round(g.best_score_, 4))
```

*Why:* a list of dictionaries searches each separately, so you never try invalid combinations (like L1 with a solver that doesn't support it). On this data the two are close; L1's advantage — dropping noise features — shows most when many features are pure noise.

**Exercise 2.3**

```python
mg = GridSearchCV(HistGradientBoostingClassifier(random_state=0),
                  {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 4, 8]},
                  scoring={"auc": "roc_auc", "f1": "f1"}, refit="auc", cv=skf, n_jobs=-1).fit(X_train, y_train)
r = pd.DataFrame(mg.cv_results_)
print("AUC winner:", r.loc[r["mean_test_auc"].idxmax(), "params"])
print("F1 winner: ", r.loc[r["mean_test_f1"].idxmax(), "params"])
```

*Why:* the winners often agree or are close, but not always: AUC judges ranking across all thresholds, F1 judges decisions at the 0.5 threshold. If they disagree, the business question decides which matters.

**Quiz answers**

1. 4 × 5 × 3 = 60 combinations × 5 folds = 300 fits.
2. The number of combinations multiplies with every hyperparameter added, so grids quickly become too expensive.
3. Retrains the best setting on all the training data, so the search object can predict directly.
4. To search separate sub-grids without trying invalid or meaningless combinations.
5. Any two of: the spread across folds (`std_test_score`), training scores (overfitting gap), fit time, how scores change across settings.

---

# Chapter 3 — Random Search

### 3.1 Random search by hand

**Random search** samples a fixed number of settings at random from ranges or distributions:

```python
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint, uniform
from sklearn.datasets import make_classification
from sklearn.model_selection import (train_test_split, cross_val_score, StratifiedKFold,
                                     RandomizedSearchCV, GridSearchCV)
from sklearn.ensemble import HistGradientBoostingClassifier

X, y = make_classification(n_samples=4000, n_features=20, n_informative=8, n_redundant=4,
                           flip_y=0.05, class_sep=0.8, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

rng = np.random.default_rng(0)
rows = []
for _ in range(15):
    params = {"learning_rate": float(10 ** rng.uniform(-2, -0.3)),    # 0.01 to 0.5, on a log scale
              "max_depth": int(rng.integers(2, 11))}
    s = cross_val_score(HistGradientBoostingClassifier(random_state=0, **params),
                        X_train, y_train, cv=skf, scoring="roc_auc").mean()
    rows.append({**params, "score": s})
manual_random = pd.DataFrame(rows).sort_values("score", ascending=False)
print(manual_random.head().round(4))
```

`10 ** uniform(-2, -0.3)` samples evenly on a **log scale**: as many tries between 0.01 and 0.1 as between 0.1 and 0.5. Sampling the learning rate uniformly between 0.01 and 0.5 would put most tries above 0.1.

### 3.2 Why random beats grid

With a budget of 9 tries on two hyperparameters, a 3 × 3 grid tests only **3 distinct values** of each. Random search tests **9 distinct values** of each. If only one hyperparameter really matters (common!), random search explores it three times as thoroughly:

```python
grid_pts = np.array([(a, b) for a in [0.2, 0.5, 0.8] for b in [0.2, 0.5, 0.8]])
rand_pts = rng.uniform(0, 1, size=(9, 2))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, pts, title in [(axes[0], grid_pts, "Grid: 3 distinct values each"),
                       (axes[1], rand_pts, "Random: 9 distinct values each")]:
    ax.scatter(pts[:, 0], pts[:, 1], s=60)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(title)
    ax.set_xlabel("important hyperparameter"); ax.set_ylabel("unimportant hyperparameter")
    for x_ in pts[:, 0]:
        ax.axvline(x_, color="grey", alpha=0.25)
plt.show()
```

Grid search spends most of its budget repeating the same values of the important setting; random search spreads its budget across it.

### 3.3 RandomizedSearchCV and sampling distributions

Pass **distributions** (from `scipy.stats`) instead of lists:

```python
param_dist = {
    "learning_rate": loguniform(0.01, 0.5),        # log-scale between 0.01 and 0.5
    "max_depth": randint(2, 11),                   # integers 2–10
    "min_samples_leaf": randint(5, 101),
    "l2_regularization": loguniform(1e-4, 10),
    "max_features": uniform(0.3, 0.7),             # 0.3 to 1.0 (start, width)
}
rs = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0), param_dist,
                        n_iter=30, scoring="roc_auc", cv=skf, random_state=0, n_jobs=-1)
t0 = time.perf_counter()
rs.fit(X_train, y_train)
print(f"Best CV AUC {rs.best_score_:.4f} in {time.perf_counter() - t0:.1f}s")
print({k: round(v, 4) if isinstance(v, float) else v for k, v in rs.best_params_.items()})
```

Choosing distributions:

| Hyperparameter type | Distribution |
|---|---|
| Spans orders of magnitude (`C`, `alpha`, learning rate, regularization) | `loguniform(low, high)` |
| Integer count (depth, leaf size, trees) | `randint(low, high + 1)` |
| Fraction (subsample, max_features) | `uniform(low, width)` |
| Choice among options | a list, e.g. `["gini", "entropy"]` |

### 3.4 Visualizing random search results

```python
res = pd.DataFrame(rs.cv_results_)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, p in zip(axes, ["param_learning_rate", "param_max_depth", "param_min_samples_leaf"]):
    ax.scatter(res[p].astype(float), res["mean_test_score"])
    ax.set_xlabel(p.replace("param_", "")); ax.set_ylabel("CV AUC")
axes[0].set_xscale("log")
plt.show()
```

Each dot is one sampled setting. Where the best dots cluster tells you the promising region — the starting point for coarse-to-fine search in Chapter 4.

### 3.5 Grid vs. random with the same budget

```python
budget = 16
gs = GridSearchCV(HistGradientBoostingClassifier(random_state=0),
                  {"learning_rate": [0.01, 0.05, 0.1, 0.3], "max_depth": [2, 4, 6, 10]},
                  scoring="roc_auc", cv=skf, n_jobs=-1).fit(X_train, y_train)
rs16 = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0), param_dist, n_iter=budget,
                          scoring="roc_auc", cv=skf, random_state=0, n_jobs=-1).fit(X_train, y_train)
print(f"Grid ({budget} settings, 2 hyperparameters):   {gs.best_score_:.4f}")
print(f"Random ({budget} settings, 5 hyperparameters): {rs16.best_score_:.4f}")
```

With the same budget, random search can explore **more hyperparameters** at once. Its weakness: it's random, so with a small budget it can miss a narrow sweet spot — rerun with another `random_state` to see the variation.

### 3.6 Successive halving: don't waste time on bad settings

Most settings are clearly worse than the best after a quick look. **Successive halving** starts many candidates with a **small budget** (few rows or few boosting iterations), keeps the best fraction, gives the survivors more budget, and repeats:

```python
from sklearn.experimental import enable_halving_search_cv   # noqa: F401  (switches the feature on)
from sklearn.model_selection import HalvingRandomSearchCV

hs = HalvingRandomSearchCV(HistGradientBoostingClassifier(random_state=0), param_dist,
                           n_candidates=60, factor=3, resource="n_samples", min_resources=200,
                           scoring="roc_auc", cv=skf, random_state=0, n_jobs=-1)
t0 = time.perf_counter()
hs.fit(X_train, y_train)
print(f"Halving: best CV AUC {hs.best_score_:.4f} in {time.perf_counter() - t0:.1f}s")
print("Candidates per round:", hs.n_candidates_, " rows per round:", hs.n_resources_)
```

- `n_candidates=60` starts with 60 random settings, each trained on only `min_resources=200` rows.
- `factor=3` keeps the best third each round and triples the rows.
- The last round trains the few finalists on (close to) all the data.

It tries **twice as many** settings as the 30-setting random search for a similar cost. Here, though, it finishes with a *lower* best score — the risk in action: settings that only shine with plenty of data (very low learning rates or large leaves, say) look poor on 200 rows and get eliminated early. Exercise 3.3 tries halving on boosting iterations instead.

### Chapter 3 exercises

**Exercise 3.1 — Wrong distribution.** Run `RandomizedSearchCV` on `learning_rate` alone (other settings default), 20 iterations, once with `uniform(0.001, 0.499)` and once with `loguniform(0.001, 0.5)`. Plot the sampled values on a log x-axis for both. Which explores the small values properly?

**Exercise 3.2 — Luck of the draw.** Run the 16-iteration random search from 3.5 with 10 different `random_state` values. Plot the distribution of best CV scores and compare with the grid's single score. How often does random beat grid?

**Exercise 3.3 — Halving on iterations.** Run `HalvingRandomSearchCV` with `resource="max_iter"` (the number of boosting iterations) and `max_resources=300`. The resource can't also be a searched setting — `param_dist` from 3.3 doesn't include `max_iter`, so it can be reused as it is. Compare the best score and time with the `n_samples` version. Which makes more sense for boosting?

> Hint: `HalvingRandomSearchCV(..., resource="max_iter", min_resources=20, max_resources=300, ...)`.

### Chapter 3 quiz

1. With 9 tries on two hyperparameters, how many distinct values of each does a 3 × 3 grid test? Random search?
2. Which distribution would you use for `l2_regularization` between 0.0001 and 10?
3. What does `uniform(0.3, 0.7)` sample from?
4. What's the main weakness of random search?
5. How does successive halving save compute, and what's its risk?

### Chapter 3 solutions

**Exercise 3.1**

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3))
for ax, (name, dist) in zip(axes, [("uniform", uniform(0.001, 0.499)), ("loguniform", loguniform(0.001, 0.5))]):
    r = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0), {"learning_rate": dist},
                           n_iter=20, scoring="roc_auc", cv=skf, random_state=0, n_jobs=-1).fit(X_train, y_train)
    lrs = pd.DataFrame(r.cv_results_)["param_learning_rate"].astype(float)
    ax.scatter(lrs, np.zeros_like(lrs), alpha=0.7); ax.set_xscale("log"); ax.set_yticks([])
    ax.set_title(f"{name}: best {r.best_params_['learning_rate']:.4f}, AUC {r.best_score_:.4f}")
plt.show()
```

*Why:* the uniform distribution puts almost every sample between 0.05 and 0.5; values like 0.002 or 0.01 are almost never tried. The log-uniform distribution spreads samples evenly across each order of magnitude. When the good region is at the small end, uniform sampling simply never finds it.

**Exercise 3.2**

```python
bests = []
for seed in range(10):
    r = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0), param_dist, n_iter=16,
                           scoring="roc_auc", cv=skf, random_state=seed, n_jobs=-1).fit(X_train, y_train)
    bests.append(r.best_score_)
plt.hist(bests, bins=8); plt.axvline(gs.best_score_, color="red", label="grid")
plt.xlabel("Best CV AUC"); plt.legend(); plt.show()
print(f"Random beats grid in {sum(b > gs.best_score_ for b in bests)} of 10 runs")
```

*Why:* random search's result varies from run to run; sometimes it beats the grid, sometimes not. With small budgets the luck matters; with larger budgets random search reliably gets close to the best. Either way, differences of a few thousandths of AUC are usually inside the CV noise.

**Exercise 3.3**

```python
hs_iter = HalvingRandomSearchCV(HistGradientBoostingClassifier(random_state=0, early_stopping=False), param_dist,
                                n_candidates=60, factor=3, resource="max_iter", min_resources=20, max_resources=300,
                                scoring="roc_auc", cv=skf, random_state=0, n_jobs=-1)
t0 = time.perf_counter()
hs_iter.fit(X_train, y_train)
print(f"Halving on max_iter: best CV AUC {hs_iter.best_score_:.4f} in {time.perf_counter() - t0:.1f}s")
print("Iterations per round:", hs_iter.n_resources_)
```

*Why:* `early_stopping=False` makes sure each candidate really trains for the number of iterations it's given. Halving on boosting iterations is natural: a setting that's bad after 20 rounds is rarely great after 300. Halving on rows can be misleading when some settings need lots of data to show their strength. Both work; the iteration version matches how boosting learns.

**Quiz answers**

1. Grid: 3 distinct values each. Random: up to 9 distinct values each.
2. `loguniform(1e-4, 10)`.
3. Values between 0.3 and 1.0 (start 0.3, width 0.7).
4. It's random: with a small budget it can miss a narrow good region, and results vary between runs.
5. It gives many candidates a small budget and only gives more budget to the best; the risk is eliminating settings that only shine with more data or iterations.

---

# Chapter 4 — Informed Search

### 4.1 Uninformed vs. informed

Grid and random search are **uninformed**: each try ignores the results of the others. **Informed** methods use earlier results to decide where to look next:

- **Coarse-to-fine:** search wide, then narrow the ranges around the best results.
- **Bayesian optimization:** build a model of "which settings score well" and use it to choose the next try.
- **Genetic algorithms:** keep a population of good settings and breed new ones from them.

### 4.2 Coarse-to-fine

```python
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier

X, y = make_classification(n_samples=4000, n_features=20, n_informative=8, n_redundant=4,
                           flip_y=0.05, class_sep=0.8, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def run_random(dist, n_iter, seed):
    r = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0), dist, n_iter=n_iter,
                           scoring="roc_auc", cv=skf, random_state=seed, n_jobs=-1).fit(X_train, y_train)
    return pd.DataFrame(r.cv_results_), r

coarse_dist = {"learning_rate": loguniform(0.005, 0.5), "max_depth": randint(2, 13),
               "min_samples_leaf": randint(5, 151), "l2_regularization": loguniform(1e-4, 10)}
coarse, coarse_search = run_random(coarse_dist, 20, seed=0)

top = coarse.nlargest(5, "mean_test_score")
lr_vals = top["param_learning_rate"].astype(float)
depth_vals = top["param_max_depth"].astype(int)
leaf_vals = top["param_min_samples_leaf"].astype(int)
print("Top-5 ranges — learning_rate:", lr_vals.min().round(3), "to", lr_vals.max().round(3),
      "| max_depth:", depth_vals.min(), "to", depth_vals.max(),
      "| min_samples_leaf:", leaf_vals.min(), "to", leaf_vals.max())

fine_dist = {"learning_rate": loguniform(lr_vals.min() * 0.7, lr_vals.max() * 1.3),
             "max_depth": randint(max(2, depth_vals.min() - 1), depth_vals.max() + 2),
             "min_samples_leaf": randint(max(1, leaf_vals.min() - 10), leaf_vals.max() + 11),
             "l2_regularization": loguniform(1e-4, 10)}
fine, fine_search = run_random(fine_dist, 20, seed=1)
print(f"Coarse best: {coarse_search.best_score_:.4f}   Fine best: {fine_search.best_score_:.4f}")
```

The fine search spends its whole budget in the region where good results appeared. It's simple and effective — but you choose the narrowed ranges by hand, and if the coarse search missed a good region entirely, the fine search won't find it.

### 4.3 Bayesian optimization: the idea

**Bayes' rule** describes how to update a belief when new evidence arrives:

```
P(belief | evidence) = P(evidence | belief) × P(belief) / P(evidence)
```

In words: start with a **prior** belief, see data, and get an updated **posterior** belief. Bayesian optimization applies this to tuning:

1. Try a few settings at random.
2. Fit a **surrogate model** that predicts "how good would this setting be?" from the results so far — including how *uncertain* it is.
3. Choose the next setting that looks most promising — balancing **exploitation** (near the current best) and **exploration** (uncertain regions that might be better).
4. Try it, add the result, update the surrogate, repeat.

Each try is chosen using everything learned so far, so good settings are usually found in far fewer tries than random search.

### 4.4 Bayesian optimization with Optuna

Optuna's default method, **TPE** (Tree-structured Parzen Estimator), is a popular Bayesian approach. You write an **objective function** that takes a `trial`, asks it for settings, and returns a score:

```python
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.5, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 150),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
    }
    model = HistGradientBoostingClassifier(random_state=0, **params)
    return cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc").mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
t0 = time.perf_counter()
study.optimize(objective, n_trials=40)
print(f"Optuna best CV AUC {study.best_value:.4f} in {time.perf_counter() - t0:.1f}s")
print({k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()})
```

- `suggest_float(..., log=True)` samples on a log scale, like `loguniform`.
- `direction="maximize"` because higher AUC is better.
- The first trials are random; after that, TPE focuses on promising regions.

See how it learns:

```python
trials = study.trials_dataframe()
plt.plot(trials["number"], trials["value"], "o", alpha=0.5, label="each trial")
plt.plot(trials["number"], trials["value"].cummax(), "r-", label="best so far")
plt.xlabel("Trial"); plt.ylabel("CV ROC AUC"); plt.legend()
plt.title("Optuna: best score over time")
plt.show()

importance = optuna.importance.get_param_importances(study)
print({k: round(v, 3) for k, v in importance.items()})
```

`get_param_importances` estimates which settings mattered most across the trials — the automated version of Exercise 1.3.

### 4.5 Genetic algorithms

A **genetic algorithm** borrows from evolution:

1. Start with a random **population** of settings.
2. Score them (**fitness**).
3. Keep the best (**selection**).
4. Create children by mixing two parents' settings (**crossover**) and randomly changing some values (**mutation**).
5. Repeat for several **generations**.

A small version written by hand:

```python
rng = np.random.default_rng(0)
space = {"learning_rate": (np.log10(0.005), np.log10(0.5)), "max_depth": (2, 12),
         "min_samples_leaf": (5, 150), "log_l2": (-4, 1)}

def random_individual():
    return {"learning_rate": 10 ** rng.uniform(*space["learning_rate"]),
            "max_depth": int(rng.integers(space["max_depth"][0], space["max_depth"][1] + 1)),
            "min_samples_leaf": int(rng.integers(space["min_samples_leaf"][0], space["min_samples_leaf"][1] + 1)),
            "log_l2": rng.uniform(*space["log_l2"])}

def fitness(ind):
    params = {"learning_rate": ind["learning_rate"], "max_depth": ind["max_depth"],
              "min_samples_leaf": ind["min_samples_leaf"], "l2_regularization": 10 ** ind["log_l2"]}
    return cross_val_score(HistGradientBoostingClassifier(random_state=0, **params),
                           X_train, y_train, cv=skf, scoring="roc_auc").mean()

def crossover(a, b):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

def mutate(ind, rate=0.3):
    fresh = random_individual()
    return {k: (fresh[k] if rng.random() < rate else v) for k, v in ind.items()}

population = [random_individual() for _ in range(8)]
history = []
for generation in range(4):
    scored = sorted(((fitness(ind), ind) for ind in population), key=lambda p: p[0], reverse=True)
    history.append(scored[0][0])
    print(f"Generation {generation}: best {scored[0][0]:.4f}")
    parents = [ind for _, ind in scored[:4]]                      # keep the best half
    children = [mutate(crossover(parents[rng.integers(4)], parents[rng.integers(4)])) for _ in range(4)]
    population = parents + children
best_ga = scored[0]
```

That's 32 evaluations (8 per generation × 4). Genetic algorithms shine on large, awkward search spaces — including searching over whole **pipelines** (which preprocessing, which model), which is what the TPOT library does. For ordinary tuning, Bayesian optimization usually needs fewer tries.

### 4.6 Comparing every method

The fair comparison: **same budget**, honest final check.

```python
from sklearn.metrics import roc_auc_score

final_models = {
    "Default": HistGradientBoostingClassifier(random_state=0),
    "Random (coarse)": coarse_search.best_estimator_,
    "Coarse-to-fine": fine_search.best_estimator_,
    "Optuna": HistGradientBoostingClassifier(random_state=0, **study.best_params),
    "Genetic": HistGradientBoostingClassifier(random_state=0, learning_rate=best_ga[1]["learning_rate"],
                                              max_depth=best_ga[1]["max_depth"],
                                              min_samples_leaf=best_ga[1]["min_samples_leaf"],
                                              l2_regularization=10 ** best_ga[1]["log_l2"]),
}
rows = []
for name, m in final_models.items():
    m.fit(X_train, y_train)
    rows.append((name, roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])))
print(pd.DataFrame(rows, columns=["method", "test AUC"]).round(4))
```

On this data the result is humbling: the **default** model scores as well on the test set as any tuned one — all five land within about 0.006 AUC of each other, well inside the test score's uncertainty (Course 11). Tuning nudged the CV scores up a little, and that didn't carry over. Typical lessons:

- **Gaps between tuning methods are usually small**, and sometimes so is the gap to the defaults — modern libraries ship sensible defaults.
- Informed methods reach good settings in **fewer tries**, which matters a lot when each fit takes minutes or hours.
- When tuning does help, the biggest gain usually comes from **the first sensible step**, not from the fanciest search. And always check whether a CV gain survives on untouched data.

### 4.7 Choosing a method

| Situation | Method |
|---|---|
| 1–2 hyperparameters, cheap model | Grid search |
| 3+ hyperparameters, moderate budget | Random search (log-scale distributions) |
| Many candidates, cost grows with data or iterations | Successive halving |
| Each fit is expensive (minutes–hours) | Bayesian optimization (Optuna) |
| Searching over whole pipeline structures | Genetic / AutoML tools |
| Always | Start from a baseline; stop when gains fall inside the CV noise; report with nested CV or a clean test set |

### Chapter 4 exercises

**Exercise 4.1 — Bayesian vs. random by trial count.** Run Optuna with `RandomSampler(seed=0)` and with `TPESampler(seed=0)`, 40 trials each. Plot "best so far" against the trial number for both on one chart. After how many trials does TPE pull ahead, if at all?

**Exercise 4.2 — Tune the genetic algorithm.** Rerun the genetic algorithm with mutation rates of 0.1 and 0.6. Plot best fitness per generation for both. What does a very low or very high mutation rate do?

**Exercise 4.3 — Optuna with early stopping of bad trials.** Optuna can **prune** trials that look bad partway through. Rewrite the objective to report the score after each of the 5 folds with `trial.report(mean_so_far, step=fold)` and stop with `raise optuna.TrialPruned()` when `trial.should_prune()` is true. Use `pruner=optuna.pruners.MedianPruner(n_startup_trials=5)`. How many trials were pruned, and how much time was saved?

```python
from sklearn.base import clone

def objective_pruned(trial):
    params = {...}   # TODO: same as before
    model = HistGradientBoostingClassifier(random_state=0, **params)
    scores = []
    for fold, (tr, va) in enumerate(skf.split(X_train, y_train)):
        m = clone(model).fit(X_train[tr], y_train[tr])
        scores.append(roc_auc_score(y_train[va], m.predict_proba(X_train[va])[:, 1]))
        # TODO: trial.report(np.mean(scores), step=fold); prune if trial.should_prune()
    return np.mean(scores)
```

### Chapter 4 quiz

1. What makes a search method "informed"?
2. What's the weakness of coarse-to-fine search?
3. In Bayesian optimization, what are exploitation and exploration?
4. Name the four steps of a genetic algorithm's loop.
5. Two tuning methods give test AUCs of 0.912 and 0.915. What should you conclude?

### Chapter 4 solutions

**Exercise 4.1**

```python
curves = {}
for name, sampler in [("Random", optuna.samplers.RandomSampler(seed=0)),
                      ("TPE", optuna.samplers.TPESampler(seed=0))]:
    s = optuna.create_study(direction="maximize", sampler=sampler)
    s.optimize(objective, n_trials=40)
    curves[name] = s.trials_dataframe()["value"].cummax()

for name, c in curves.items():
    plt.plot(c.values, label=name)
plt.xlabel("Trial"); plt.ylabel("Best CV AUC so far"); plt.legend(); plt.show()
```

*Why:* both start identically-ish for the first ~10 trials (TPE begins with random trials). After that, TPE usually climbs faster because each new trial is aimed at promising regions. With few hyperparameters and a forgiving model, the gap can be small — the benefit grows with the number of hyperparameters and the cost of each trial.

**Exercise 4.2**

```python
def run_ga(rate, generations=4, size=8, seed=0):
    global rng
    rng = np.random.default_rng(seed)
    pop = [random_individual() for _ in range(size)]
    best_curve = []
    for _ in range(generations):
        scored = sorted(((fitness(ind), ind) for ind in pop), key=lambda p: p[0], reverse=True)
        best_curve.append(scored[0][0])
        parents = [ind for _, ind in scored[: size // 2]]
        kids = [mutate(crossover(parents[rng.integers(len(parents))], parents[rng.integers(len(parents))]), rate)
                for _ in range(size - len(parents))]
        pop = parents + kids
    return best_curve

for rate in [0.1, 0.6]:
    plt.plot(run_ga(rate), "o-", label=f"mutation {rate}")
plt.xlabel("Generation"); plt.ylabel("Best CV AUC"); plt.legend(); plt.show()
```

*Why:* `global rng` lets the helper functions use the freshly seeded generator. Low mutation keeps the population near its early winners (fast improvement, but it can get stuck); high mutation behaves almost like random search (lots of exploration, slow refinement). Good settings balance the two — the same exploitation/exploration trade-off as Bayesian optimization.

**Exercise 4.3**

```python
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

def objective_pruned(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.5, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 150),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
    }
    model = HistGradientBoostingClassifier(random_state=0, **params)
    scores = []
    for fold, (tr, va) in enumerate(skf.split(X_train, y_train)):
        m = clone(model).fit(X_train[tr], y_train[tr])
        scores.append(roc_auc_score(y_train[va], m.predict_proba(X_train[va])[:, 1]))
        trial.report(np.mean(scores), step=fold)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return np.mean(scores)

pruned_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                   pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
t0 = time.perf_counter()
pruned_study.optimize(objective_pruned, n_trials=40)
states = pd.Series([t.state.name for t in pruned_study.trials]).value_counts()
print(states.to_dict(), f"time {time.perf_counter() - t0:.1f}s, best {pruned_study.best_value:.4f}")
```

*Why:* `MedianPruner` stops a trial when its running score is worse than the median of earlier trials at the same step. Many poor trials stop after one or two folds, saving a good share of the time with little or no loss in the best score. It's the same idea as successive halving, applied inside Bayesian optimization.

**Quiz answers**

1. It uses the results of earlier tries to choose the next ones.
2. You narrow the ranges by hand, and if the coarse search missed a good region, the fine search can't find it.
3. Exploitation: trying near the current best. Exploration: trying uncertain regions that might be better.
4. Evaluate fitness, select the best, crossover, mutate (then repeat).
5. They're effectively tied — the difference is within the uncertainty of the score; choose on cost or simplicity.

---

# Course project — Tuning Showdown

### The brief

Your team keeps asking: *"Is it worth spending a day tuning this model?"* Answer with evidence. On a real fraud-style dataset, compare tuning methods on **score gained per minute of compute**, and write a short internal guide.

### Data

Reuse the **Credit Card Fraud Detection** data from Course 5 (or, for a lighter version, Kaggle's **Default of Credit Card Clients** dataset from UCI: 30,000 Taiwanese card holders, 23 features, predict default next month). Use PR AUC for fraud, ROC AUC for default.

### Steps

1. **Repo and README** (`tuning-showdown`), the question first.
2. **Setup.** One model family (XGBoost or `HistGradientBoostingClassifier`), one train/test split, one CV scheme, one metric — fixed for every method.
3. **Baseline.** Defaults: CV score and fit time.
4. **Sensitivity.** Validation curves for the main hyperparameters; decide which to tune and which to fix.
5. **Methods**, each with the same budget of about 40 settings: grid (as close to 40 as possible), random (log-scale distributions), successive halving, coarse-to-fine, Optuna TPE (with pruning).
6. **Record for each:** best CV score, wall-clock time, and "best so far" against time.
7. **Repeat** random and Optuna with three seeds each to show the variation.
8. **Honest final scores.** Each method's chosen setting retrained and scored once on the test set, with a bootstrap interval.
9. **The chart.** Best score against elapsed time for every method on one plot — the main deliverable.
10. **The guide.** One page: when tuning is worth it on problems like this, which method to use for which budget, and the expected gain over defaults.

### What "done" looks like

| Area | Done when… |
|---|---|
| Fairness | Same model, split, CV, metric and similar budget for every method |
| Baseline | Defaults measured first |
| Variation | Seeds repeated for random and Bayesian methods |
| Main chart | Score vs. time, all methods |
| Honest results | Test scores with intervals; differences judged against them |
| Guide | Plain recommendations for the team |

### Stretch goals

- Run the best method under **nested CV** and compare with its `best_score_`.
- Use Optuna's dashboard or plots (`optuna.visualization`) to show parameter importances and contour plots.
- Add a cost model: if each extra 0.001 of PR AUC is worth $X per year, at what compute cost does tuning stop paying off?

---

# Cheat sheet

```python
# Inspect
model.get_params(); validation_curve(model, X, y, param_name=..., param_range=..., cv=cv)

# Grid
GridSearchCV(model, {"a": [...], "b": [...]}, scoring="roc_auc", cv=cv, refit=True, n_jobs=-1)
pd.DataFrame(gs.cv_results_); gs.best_params_; gs.best_estimator_

# Random
from scipy.stats import loguniform, randint, uniform
RandomizedSearchCV(model, {"lr": loguniform(1e-3, 0.5), "depth": randint(2, 11)}, n_iter=40, random_state=0)

# Successive halving
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingRandomSearchCV
HalvingRandomSearchCV(model, dist, n_candidates=60, factor=3, resource="n_samples")

# Bayesian (Optuna)
def objective(trial):
    lr = trial.suggest_float("lr", 1e-3, 0.5, log=True)
    depth = trial.suggest_int("depth", 2, 10)
    return cross_val_score(Model(lr, depth), X, y, cv=cv).mean()
study = optuna.create_study(direction="maximize"); study.optimize(objective, n_trials=50)
study.best_params; optuna.importance.get_param_importances(study)
```

# Glossary

- **Parameter / hyperparameter:** learned by `fit` / chosen before `fit`.
- **Validation curve:** CV score across values of one hyperparameter.
- **Grid search:** trying every combination of listed values.
- **Combinatorial explosion:** the number of grid combinations multiplying with every added hyperparameter.
- **Random search:** sampling a fixed number of settings from distributions.
- **Log-uniform distribution:** equal chance per order of magnitude.
- **Successive halving:** many candidates on a small budget, keeping and growing only the best.
- **Informed search:** using earlier results to choose the next tries.
- **Coarse-to-fine:** a wide search, then a narrower one around the best results.
- **Bayesian optimization / surrogate model:** choosing tries using a model of the score landscape / that model.
- **Exploitation / exploration:** searching near the best / searching uncertain regions.
- **TPE:** Tree-structured Parzen Estimator, Optuna's default Bayesian method.
- **Pruning:** stopping unpromising trials early.
- **Genetic algorithm:** evolving a population of settings by selection, crossover and mutation.

**Next:** Part 3 starts with Course 13 — Natural Language Processing (NLP) in Python.
