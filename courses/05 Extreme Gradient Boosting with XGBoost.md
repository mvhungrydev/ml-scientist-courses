# Course 5 — Extreme Gradient Boosting with XGBoost

*Part 1: Core supervised and unsupervised learning · My version of DataCamp's "Extreme Gradient Boosting with XGBoost"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1 (pipelines, CV, tuning) and Course 4, Chapter 4 (how gradient boosting works) |
| You'll use | XGBoost 2.0+, scikit-learn, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | A credit card fraud detector in its own Git repo |

---

## How to use this course

Same structure as before. Install XGBoost into your course environment first:

```bash
pip install xgboost
```

The code here was checked with XGBoost 3.x; anything from 2.0 onwards should work. Older tutorials pass `early_stopping_rounds` to `.fit()` — in current versions it goes in the model's constructor, as this course does.

### Datasets

- **Breast cancer** (scikit-learn built-in) — classification.
- **Diamonds** (`seaborn.load_dataset("diamonds")`) — 53,940 diamonds; predict price from carat, cut, color, clarity and size measurements. Regression, with categorical features.
- **Titanic** (`seaborn.load_dataset("titanic")`) — 891 passengers; predict survival. Messy data with missing values and categories — good for pipelines.

### Learning goals

By the end of this course you can:

- Explain what makes XGBoost different from basic gradient boosting, and when to use it.
- Train XGBoost classifiers and regressors with both the **scikit-learn API** and the **native API** (`DMatrix`, `xgb.train`, `xgb.cv`).
- Choose **objectives**, **base learners** and **regularization** settings (`lambda`, `alpha`, `gamma`).
- Use **early stopping** to choose the number of trees.
- Tune the key hyperparameters (`learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_weight`) efficiently.
- Handle **categorical features** and **missing values**, and put XGBoost inside a **pipeline**.

---

# Chapter 1 — Classification with XGBoost

### 1.1 What XGBoost is

**XGBoost** ("eXtreme Gradient Boosting") is a library that implements gradient boosting — the same idea as Course 4, Chapter 4: add small trees one at a time, each correcting the errors of the ensemble so far. It became famous for winning a large share of Kaggle competitions on tabular data from 2015 onwards, and it's still a standard tool in industry.

What it adds over scikit-learn's `GradientBoostingClassifier`:

- **Speed.** Trees are built using histograms of feature values and parallel computation across CPU cores (and GPUs). Large datasets that take minutes elsewhere take seconds.
- **Regularization built into the objective.** It penalizes tree complexity (number of leaves and size of leaf values), which reduces overfitting.
- **Smarter optimization.** It uses both the slope and the curvature of the loss (first and second derivatives) when building each tree, so each step is better aimed.
- **Missing values handled natively.** At each split, it learns which direction rows with a missing value should go.
- **Built-in cross-validation and early stopping**, and native support for categorical features.

### 1.2 A first model

XGBoost has a **scikit-learn-style API**, so it fits straight into what you know:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123, stratify=y)

model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=123)
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("ROC AUC: ", round(roc_auc_score(y_test, prob), 3))
```

- `n_estimators`: number of boosting rounds (trees).
- `learning_rate` (also called `eta`): how much each tree counts.
- `max_depth`: depth of each tree. XGBoost's default is 6; boosting usually works best with shallow trees (3–6).

### 1.3 The base learner: trees

Each "base learner" in XGBoost is, by default, a **CART-style regression tree**. Even for classification, each tree outputs numbers (not classes); the ensemble adds them up into a raw score, which is turned into a probability with the sigmoid function — exactly like logistic regression in Course 3.

You can look inside the trees as a table:

```python
trees = model.get_booster().trees_to_dataframe()
print(trees[trees["Tree"] == 0][["Node", "Feature", "Split", "Yes", "No", "Gain"]])
```

Each row is a node. For leaves, `Feature` is "Leaf" and the `Gain` column holds the leaf's output value. A single tree is a weak model; the strength comes from the sum of 100 of them.

### 1.4 Why boosting works: a quick check

Compare one tree with 1, 10 and 100 boosting rounds:

```python
for n in [1, 10, 100]:
    m = xgb.XGBClassifier(n_estimators=n, learning_rate=0.3, max_depth=3, random_state=123)
    m.fit(X_train, y_train)
    print(f"{n:>3} trees: test AUC {roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]):.3f}")
```

Most of the improvement comes in the first few dozen rounds. After that, gains are small — and with too many rounds, boosting can overfit (Chapter 3 shows how to stop at the right time).

### 1.5 When to use XGBoost — and when not

**Good fit:**

- Tabular ("spreadsheet") data: rows of examples, columns of features — numbers, categories, flags.
- Medium to large datasets (thousands to many millions of rows).
- Mixed feature types, non-linear relationships, interactions, missing values.

**Poor fit:**

- **Images, audio and raw text.** Deep learning (Courses 16–17, and the transformer models in Course 13) is far better at learning from raw pixels, sounds or word sequences.
- **Very small datasets** (a few hundred rows). XGBoost can still work, but simpler models (logistic regression, a random forest) are often just as good and less fragile.
- **When you need to extrapolate** a trend beyond the training range — trees can't (Course 4, Chapter 1).
- **When you need a model a person can fully read.** A single shallow tree or logistic regression is easier to explain.

### Chapter 1 exercises

**Exercise 1.1 — Compare with scikit-learn.** On the breast cancer data, compare 5-fold CV ROC AUC and training time for `XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3)`, scikit-learn's `GradientBoostingClassifier` with the same settings, and a `RandomForestClassifier(n_estimators=200)`.

```python
import time
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
models = {
    "XGBoost": ___,          # TODO
    "sklearn GB": ___,       # TODO
    "Random forest": ___,    # TODO
}
for name, m in models.items():
    t0 = time.perf_counter()
    # TODO: cross_val_score with scoring="roc_auc"
    # TODO: print mean AUC and elapsed seconds
```

> `StratifiedKFold` is `KFold` that keeps class proportions in every fold — the right choice for classification.

**Exercise 1.2 — How deep?** For `max_depth` in 1, 2, 3, 6 and 10 (with 200 trees, learning rate 0.1), compute 5-fold CV AUC. Do deeper trees help here?

**Exercise 1.3 — Inspect a tree.** Using `trees_to_dataframe()`, find (a) how many leaves each of the first five trees has, and (b) which feature appears in the most splits across all trees.

> Hint: leaves have `Feature == "Leaf"`. Use `groupby("Tree")` for (a) and `value_counts()` for (b).

### Chapter 1 quiz

1. Name three things XGBoost adds over basic gradient boosting.
2. In an XGBoost classifier, what does each tree output, and how does that become a probability?
3. Why are boosted trees usually shallow?
4. Give two kinds of problem where XGBoost is a poor choice.
5. What's the difference between `StratifiedKFold` and `KFold`?

### Chapter 1 solutions

**Exercise 1.1**

```python
import time
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
models = {
    "XGBoost": xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=123),
    "sklearn GB": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=123),
    "Random forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=123),
}
for name, m in models.items():
    t0 = time.perf_counter()
    s = cross_val_score(m, X, y, cv=skf, scoring="roc_auc")
    print(f"{name:>13}: AUC {s.mean():.3f} ± {s.std():.3f}   {time.perf_counter() - t0:.1f}s")
```

*Why:* all three score about the same on this small, easy dataset, and XGBoost is typically the fastest of the two boosting models. XGBoost's advantages show more on bigger, harder data — you'll see that with the diamonds data in Chapter 2.

**Exercise 1.2**

```python
for d in [1, 2, 3, 6, 10]:
    m = xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=d, random_state=123)
    print(f"max_depth={d:>2}: AUC {cross_val_score(m, X, y, cv=skf, scoring='roc_auc').mean():.3f}")
```

*Why:* scores are close across depths. Shallow trees (even stumps, depth 1) do well because boosting combines many of them; each extra level lets trees capture interactions between features, which this dataset doesn't need much of.

**Exercise 1.3**

```python
leaves_per_tree = trees[trees["Feature"] == "Leaf"].groupby("Tree").size()
print("Leaves in first five trees:", leaves_per_tree.head(5).tolist())
print("Most-used split features:")
print(trees[trees["Feature"] != "Leaf"]["Feature"].value_counts().head(5))
```

*Why:* with `max_depth=3`, a tree has at most 2³ = 8 leaves; some have fewer because XGBoost doesn't split when a split doesn't improve the regularized objective enough. Counting splits per feature is one way XGBoost measures importance (called "weight"); Chapter 2 covers better ones.

**Quiz answers**

1. Any three of: speed (histograms, parallelism), regularization in the objective, second-order optimization, native missing-value handling, built-in CV and early stopping, native categorical support.
2. A number (a leaf value). The trees' outputs are added into a raw score, and the sigmoid turns it into a probability.
3. Each tree only needs to make a small correction; shallow trees are weak learners that are fast and less prone to overfitting, and many of them added together capture complex patterns.
4. Any two of: images, audio, raw text, very small datasets, problems needing extrapolation, cases needing a fully readable model.
5. `StratifiedKFold` keeps each class's share the same in every fold; `KFold` doesn't.

---

# Chapter 2 — Regression with XGBoost

### 2.1 The diamonds data

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score

diamonds = sns.load_dataset("diamonds")
print(diamonds.head())
print(diamonds.dtypes)
```

`cut`, `color` and `clarity` are **ordered categories** (seaborn loads them with pandas' `category` dtype). `x`, `y` and `z` are length, width and depth in millimeters.

```python
X = diamonds.drop(columns="price")
y = diamonds["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### 2.2 Objectives and native categorical support

The **objective** is the loss function XGBoost minimizes (the same idea as Course 3, Chapter 2). Common ones:

| Objective | Use for |
|---|---|
| `reg:squarederror` | Regression (default) |
| `reg:absoluteerror` | Regression, less sensitive to outliers |
| `binary:logistic` | Two-class classification, outputs probabilities (default for `XGBClassifier`) |
| `multi:softprob` | More than two classes |
| `count:poisson` | Counts, such as rentals per hour |

XGBoost can use pandas `category` columns directly, without one-hot encoding — set `enable_categorical=True`:

```python
reg = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=500, learning_rate=0.1,
                       max_depth=6, enable_categorical=True, random_state=42)
reg.fit(X_train, y_train)
pred = reg.predict(X_test)

print("Test RMSE: $", round(root_mean_squared_error(y_test, pred)))
print("Test R²:", round(r2_score(y_test, pred), 4))
print("Typical price: $", round(y.median()))
```

An RMSE of roughly $530 on stones that cost anywhere from about $300 to $19,000 — with R² above 0.98 — is very good.

### 2.3 The native API: DMatrix and xgb.train

XGBoost also has its own **native API**. It's what the scikit-learn wrapper uses underneath, and it gives you built-in cross-validation (Chapter 3). Data goes into a **DMatrix**, XGBoost's optimized data structure, and settings go in a dictionary:

```python
dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
dtest = xgb.DMatrix(X_test, label=y_test, enable_categorical=True)

params = {"objective": "reg:squarederror", "eta": 0.1, "max_depth": 6, "seed": 42}
booster = xgb.train(params, dtrain, num_boost_round=500)

native_pred = booster.predict(dtest)
print("Native API RMSE: $", round(root_mean_squared_error(y_test, native_pred)))
```

Same model, different interface. In the native API, `learning_rate` is usually called `eta` and `n_estimators` is `num_boost_round`. Use whichever suits the job: the scikit-learn API for pipelines and scikit-learn's tuning tools; the native API for `xgb.cv` and advanced options.

### 2.4 Linear base learners

Trees aren't the only option. With `booster="gblinear"`, each base learner is a **linear model**, and the ensemble ends up as one big linear model — essentially regularized linear regression trained by boosting. It can't capture non-linear patterns or interactions, so it's rarely better than trees, but it's useful to see why trees are the default.

Linear learners need numeric inputs, so one-hot encode the categories first:

```python
X_num = pd.get_dummies(X, columns=["cut", "color", "clarity"], drop_first=True, dtype=float)
Xn_train, Xn_test = X_num.loc[X_train.index], X_num.loc[X_test.index]

lin = xgb.XGBRegressor(booster="gblinear", n_estimators=500, learning_rate=0.5, random_state=42)
lin.fit(Xn_train, y_train)
print("gblinear RMSE: $", round(root_mean_squared_error(y_test, lin.predict(Xn_test))))
```

Much worse than trees: diamond price rises steeply (not in a straight line) with carat, and the effect of clarity depends on size — patterns a linear model can't express.

### 2.5 Regularization: lambda, alpha and gamma

XGBoost's objective is **loss + complexity penalty**. Three settings control the penalty:

| Setting (native / sklearn name) | Penalizes | Effect |
|---|---|---|
| `lambda` / `reg_lambda` (default 1) | squared size of leaf values (L2) | smoother, smaller corrections |
| `alpha` / `reg_alpha` (default 0) | absolute size of leaf values (L1) | can push leaf values to zero |
| `gamma` / `gamma` (default 0) | each extra leaf | a split must reduce loss by at least `gamma` to happen — prunes weak splits |

```python
for lam in [0, 1, 10, 100]:
    m = xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, reg_lambda=lam,
                         enable_categorical=True, random_state=42).fit(X_train, y_train)
    print(f"reg_lambda={lam:>3}: test RMSE ${root_mean_squared_error(y_test, m.predict(X_test)):.0f}")
```

On this large, fairly clean dataset, regularization changes little. It matters more on small or noisy data, where trees are tempted to fit noise.

### 2.6 Feature importance in XGBoost

XGBoost offers several importance types:

- **weight:** how many times a feature is used to split.
- **gain:** the average loss reduction from splits on that feature — usually the most meaningful.
- **cover:** the average number of rows affected by splits on that feature.

```python
booster = reg.get_booster()
imp = pd.DataFrame({t: pd.Series(booster.get_score(importance_type=t))
                    for t in ["weight", "gain", "cover"]})
print((imp / imp.sum()).round(3).sort_values("gain", ascending=False))

xgb.plot_importance(reg, importance_type="gain", show_values=False)
plt.title("Feature importance (gain)")
plt.show()
```

The rankings disagree. By weight, `carat`, `color` and `depth` are split on most often — yet `depth` adds almost nothing by gain. By gain, `y` (width in mm) and `carat` dominate; both measure the stone's size, so they share the credit between them. **Use gain**, and confirm with permutation importance (Course 4, Chapter 3) when the decision matters.

### Chapter 2 exercises

**Exercise 2.1 — Predict log price.** Diamond prices are skewed (many cheap stones, a few very expensive ones). Train the same model on `np.log(y_train)`, convert predictions back with `np.exp`, and compare test RMSE and **mean absolute percentage error** (`sklearn.metrics.mean_absolute_percentage_error`) with the original model. Which is better for cheap stones?

**Exercise 2.2 — gamma in action.** Train models with `gamma` = 0, 100, 10,000 and 1,000,000 (prices are in dollars, so the loss is in dollars², which is why the values are large). For each, count the total number of leaves across all trees (`trees_to_dataframe()`) and report test RMSE.

```python
for g in [0, 100, 10_000, 1_000_000]:
    m = xgb.XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, gamma=g,
                         enable_categorical=True, random_state=42)
    # TODO: fit, count leaves, print leaves and test RMSE
```

**Exercise 2.3 — Categorical vs. one-hot.** Compare `enable_categorical=True` on the raw categories with one-hot encoded features (`X_num` from 2.4), both using trees, same settings. Compare test RMSE and training time. Then explain one advantage of each.

### Chapter 2 quiz

1. Which objective would you use for predicting the number of bike rentals per hour?
2. What is a DMatrix?
3. Why did `gblinear` do so much worse than trees on diamonds?
4. What does a large `gamma` do to the trees?
5. Which XGBoost importance type is usually most meaningful, and why can "weight" mislead?

### Chapter 2 solutions

**Exercise 2.1**

```python
from sklearn.metrics import mean_absolute_percentage_error as mape

log_model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=6,
                             enable_categorical=True, random_state=42).fit(X_train, np.log(y_train))
log_pred = np.exp(log_model.predict(X_test))

for name, p in [("raw price", pred), ("log price", log_pred)]:
    print(f"{name:>9}: RMSE ${root_mean_squared_error(y_test, p):.0f}   MAPE {mape(y_test, p):.3%}")

cheap = y_test < 1000
print(f"Cheap stones MAPE — raw: {mape(y_test[cheap], pred[cheap]):.1%}, log: {mape(y_test[cheap], log_pred[cheap]):.1%}")
```

*Why:* the raw model minimizes squared dollars, so it focuses on expensive stones, where errors are largest in dollars — and can be badly off in *percentage* terms on cheap stones. Training on log price makes errors roughly proportional, so cheap stones get fair treatment. RMSE in dollars may barely change, but percentage error improves, especially at the cheap end. Choose the target to match how the business judges errors.

**Exercise 2.2**

```python
for g in [0, 100, 10_000, 1_000_000]:
    m = xgb.XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, gamma=g,
                         enable_categorical=True, random_state=42).fit(X_train, y_train)
    t = m.get_booster().trees_to_dataframe()
    leaves = (t["Feature"] == "Leaf").sum()
    print(f"gamma={g:>9,}: {leaves:>6} leaves   test RMSE ${root_mean_squared_error(y_test, m.predict(X_test)):.0f}")
```

*Why:* as gamma rises, fewer splits clear the bar, so trees get smaller. Here even gamma = 1,000,000 cuts the number of leaves by more than half with no loss of accuracy — many splits were adding almost nothing. Push gamma much higher and accuracy eventually falls as useful splits are blocked too. The right scale for gamma depends on the units of the loss — which is why it's usually tuned rather than guessed.

**Exercise 2.3**

```python
import time
for name, Xtr, Xte, cat in [("native categorical", X_train, X_test, True),
                            ("one-hot", Xn_train, Xn_test, False)]:
    m = xgb.XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=6,
                         enable_categorical=cat, random_state=42)
    t0 = time.perf_counter()
    m.fit(Xtr, y_train)
    print(f"{name:>18}: RMSE ${root_mean_squared_error(y_test, m.predict(Xte)):.0f}   "
          f"{time.perf_counter() - t0:.1f}s")
```

*Why:* results are close here because there are only a few categories with few levels. Native categorical support shines with **many levels** (say, 500 product codes): one-hot would create 500 sparse columns, while native splits can group levels together in one split. One-hot works with any model and every library, which makes pipelines simpler to share.

**Quiz answers**

1. `count:poisson`.
2. XGBoost's optimized internal data structure for features and labels, used by the native API.
3. A linear model can't capture curved relationships (price vs. carat) or interactions (clarity matters more for big stones).
4. It makes splits harder to justify, so trees get fewer leaves — a form of pruning.
5. Gain. Weight just counts splits, so features with many possible split points (continuous measurements) get used often even when each split helps little.

---

# Chapter 3 — Fine-Tuning Your XGBoost Model

### 3.1 Is tuning worth it?

Tuning helps most when the defaults are far from right for your data — for example, when the dataset is small and default trees overfit, or when the learning rate and number of trees are badly matched. It's least worth it when you already have a reasonable model and the gains would be smaller than the spread between CV folds.

Always start by measuring an **untuned baseline** with cross-validation. Then you know what tuning actually bought you.

### 3.2 Built-in cross-validation: xgb.cv

The native API includes cross-validation that records the score **after every round**:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

diamonds = sns.load_dataset("diamonds")
X = diamonds.drop(columns="price")
y = diamonds["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
params = {"objective": "reg:squarederror", "eta": 0.1, "max_depth": 6}

cv = xgb.cv(params, dtrain, num_boost_round=300, nfold=4, metrics="rmse",
            as_pandas=True, seed=42)
print(cv.tail())

plt.plot(cv["train-rmse-mean"], label="train")
plt.plot(cv["test-rmse-mean"], label="CV")
plt.xlabel("Boosting round"); plt.ylabel("RMSE ($)"); plt.legend()
plt.title("xgb.cv: error by round")
plt.show()
```

Each row is one round: mean and standard deviation of training and validation RMSE across the 4 folds. One call gives you the whole learning curve.

### 3.3 Early stopping

Rather than guessing the number of rounds, let XGBoost **stop when the validation score hasn't improved for N rounds**:

```python
cv_es = xgb.cv(params, dtrain, num_boost_round=2000, nfold=4, metrics="rmse",
               early_stopping_rounds=30, as_pandas=True, seed=42)
print("Rounds kept:", len(cv_es))
print("Best CV RMSE: $", round(cv_es["test-rmse-mean"].iloc[-1]))
```

The result is truncated at the best round. With the scikit-learn API, pass `early_stopping_rounds` to the constructor and give `fit` a **validation set** carved out of the training data (never the test set):

```python
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

es_model = xgb.XGBRegressor(n_estimators=5000, learning_rate=0.05, max_depth=6,
                            early_stopping_rounds=50, eval_metric="rmse",
                            enable_categorical=True, random_state=42)
es_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

print("Best iteration:", es_model.best_iteration)
print("Test RMSE: $", round(root_mean_squared_error(y_test, es_model.predict(X_test))))
```

`n_estimators=5000` is just a ceiling; training stops long before. `predict` automatically uses the trees up to the best iteration.

This makes the classic recipe simple: **choose a small learning rate, set a high ceiling on rounds, and let early stopping pick the number.**

### 3.4 The hyperparameters that matter

| Hyperparameter | What it does | Typical range |
|---|---|---|
| `learning_rate` (`eta`) | Size of each step | 0.01–0.3 |
| `n_estimators` | Number of rounds | Set high; early stopping decides |
| `max_depth` | Tree depth: interactions vs. overfitting | 3–10 |
| `min_child_weight` | Minimum "weight" (≈ rows, for regression) in a leaf | 1–20 |
| `subsample` | Fraction of rows per tree | 0.5–1.0 |
| `colsample_bytree` | Fraction of features per tree | 0.5–1.0 |
| `gamma`, `reg_lambda`, `reg_alpha` | Regularization (Chapter 2) | depends on loss scale |

`subsample` and `colsample_bytree` add the same randomness as stochastic gradient boosting and random forests (Course 4).

See the effect of one setting at a time with `xgb.cv`:

```python
for depth in [2, 4, 6, 8, 10]:
    p = {**params, "max_depth": depth}
    r = xgb.cv(p, dtrain, num_boost_round=1000, nfold=4, metrics="rmse",
               early_stopping_rounds=30, as_pandas=True, seed=42)
    print(f"max_depth={depth:>2}: best rounds {len(r):>4}, CV RMSE ${r['test-rmse-mean'].iloc[-1]:.0f}")
```

`{**params, "max_depth": depth}` makes a copy of `params` with one setting changed. Notice how deeper trees need fewer rounds: each tree does more of the work.

### 3.5 Grid search and random search

Combine settings with scikit-learn's search tools. To keep run time reasonable while learning, tune on a 10,000-row sample:

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold
from scipy.stats import uniform, randint

sample = X_train.sample(10_000, random_state=1)
y_sample = y_train.loc[sample.index]
kf = KFold(n_splits=4, shuffle=True, random_state=42)

base = xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, enable_categorical=True, random_state=42)

grid = GridSearchCV(base, {"max_depth": [4, 6, 8], "colsample_bytree": [0.5, 0.8, 1.0]},
                    cv=kf, scoring="neg_root_mean_squared_error").fit(sample, y_sample)
print("Grid best:", grid.best_params_, " CV RMSE $", round(-grid.best_score_))

rand = RandomizedSearchCV(
    base,
    {"max_depth": randint(3, 10), "min_child_weight": randint(1, 20),
     "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.5, 0.5),
     "learning_rate": uniform(0.03, 0.2)},
    n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=42,
).fit(sample, y_sample)
print("Random best:", {k: round(v, 3) for k, v in rand.best_params_.items()},
      " CV RMSE $", round(-rand.best_score_))
```

### 3.6 The limits of tuning

- **Gains shrink fast.** The first sensible settings capture most of the improvement; after that, you're often chasing noise.
- **Searches get expensive.** Five settings with five values each is 3,125 combinations — times the number of folds.
- **A good feature beats a good hyperparameter.** On real projects, an hour spent understanding the data and adding a useful feature usually beats an hour of tuning.
- **Grid and random search learn nothing from earlier tries.** Smarter methods (Bayesian optimization, in Course 12) use earlier results to choose the next settings.

A practical order: early stopping for rounds → `max_depth` and `min_child_weight` → `subsample` and `colsample_bytree` → regularization → lower the learning rate and let early stopping add rounds for a final small gain.

### Chapter 3 exercises

**Exercise 3.1 — Learning rate vs. rounds.** Using `xgb.cv` with early stopping (30 rounds), find the best number of rounds and CV RMSE for `eta` = 0.3, 0.1, 0.05 and 0.01. Put the results in a table. What's the trade-off?

```python
rows = []
for eta in [0.3, 0.1, 0.05, 0.01]:
    p = {**params, "eta": eta}
    r = ___   # TODO: xgb.cv with num_boost_round=5000, nfold=4, early_stopping_rounds=30
    rows.append((eta, len(r), r["test-rmse-mean"].iloc[-1]))
print(pd.DataFrame(rows, columns=["eta", "rounds", "cv_rmse"]))
```

> Hint: `eta=0.01` takes a while. If it's too slow, use the 10,000-row sample in a new `DMatrix`.

**Exercise 3.2 — Early stopping in a classifier.** On the breast cancer data, train an `XGBClassifier` with `learning_rate=0.05`, `n_estimators=2000`, `early_stopping_rounds=50` and `eval_metric="logloss"`, using a validation split from the training data. Plot the validation log loss by round from `model.evals_result()`.

**Exercise 3.3 — Was it worth it?** Compare four models on the diamonds test set: (a) XGBoost defaults (just `enable_categorical=True`), (b) early stopping only, (c) the best random-search settings from 3.5 refitted on the full training set with early stopping, and (d) a random forest on one-hot features. Write two sentences on how much tuning actually gained.

### Chapter 3 quiz

1. What does `xgb.cv` return for each boosting round?
2. Why must the early-stopping validation set come from the training data, not the test set?
3. You lower the learning rate from 0.1 to 0.01. What happens to the number of rounds early stopping picks?
4. What do `subsample` and `colsample_bytree` control?
5. Name two reasons to stop tuning.

### Chapter 3 solutions

**Exercise 3.1**

```python
rows = []
for eta in [0.3, 0.1, 0.05, 0.01]:
    p = {**params, "eta": eta}
    r = xgb.cv(p, dtrain, num_boost_round=5000, nfold=4, metrics="rmse",
               early_stopping_rounds=30, as_pandas=True, seed=42)
    rows.append((eta, len(r), r["test-rmse-mean"].iloc[-1]))
print(pd.DataFrame(rows, columns=["eta", "rounds", "cv_rmse"]).round({"cv_rmse": 1}))
```

*Why:* smaller learning rates need many more rounds (roughly ten times more for a ten-times-smaller rate) and usually end slightly better. The trade-off is training time — and the gain from 0.05 to 0.01 is often tiny. A common compromise: tune with 0.1, then do a final fit with 0.05 or lower.

**Exercise 3.2**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.2, random_state=1, stratify=yc)
Xc_tr, Xc_val, yc_tr, yc_val = train_test_split(Xc_train, yc_train, test_size=0.2, random_state=1, stratify=yc_train)

clf = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3,
                        early_stopping_rounds=50, eval_metric="logloss", random_state=1)
clf.fit(Xc_tr, yc_tr, eval_set=[(Xc_val, yc_val)], verbose=False)

curve = clf.evals_result()["validation_0"]["logloss"]
plt.plot(curve); plt.axvline(clf.best_iteration, color="grey", linestyle="--")
plt.xlabel("Round"); plt.ylabel("Validation log loss"); plt.show()
print("Best iteration:", clf.best_iteration,
      " Test AUC:", round(roc_auc_score(yc_test, clf.predict_proba(Xc_test)[:, 1]), 3))
```

*Why:* the curve drops, flattens, and then may creep up; training stops 50 rounds after the best point. `validation_0` refers to the first (here, only) item in `eval_set`.

**Exercise 3.3**

```python
from sklearn.ensemble import RandomForestRegressor

results = {}
d = xgb.XGBRegressor(enable_categorical=True, random_state=42).fit(X_train, y_train)
results["(a) defaults"] = d.predict(X_test)
results["(b) early stopping"] = es_model.predict(X_test)

tuned = xgb.XGBRegressor(**rand.best_params_, n_estimators=5000, early_stopping_rounds=50,
                         enable_categorical=True, random_state=42)
tuned.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
results["(c) tuned + early stopping"] = tuned.predict(X_test)

X_oh = pd.get_dummies(X, columns=["cut", "color", "clarity"], dtype=float)
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42)
rf.fit(X_oh.loc[X_train.index], y_train)
results["(d) random forest"] = rf.predict(X_oh.loc[X_test.index])

for name, p in results.items():
    print(f"{name:>27}: test RMSE ${root_mean_squared_error(y_test, p):.0f}")
```

*Why:* the defaults are already strong; early stopping and tuning typically shave off only a few percent of RMSE. That's normal — XGBoost's defaults are sensible. Tuning matters most on small or noisy datasets, and on problems where a few percent is worth real money.

**Quiz answers**

1. Mean and standard deviation of the training and validation metric across folds.
2. If the test set chose the number of rounds, the test score would no longer be an honest estimate.
3. It increases — roughly in proportion.
4. The fraction of rows (`subsample`) and of features (`colsample_bytree`) each tree is trained on.
5. Any two of: gains are smaller than the CV spread, searches are getting expensive, effort would be better spent on features, the model is already good enough for the business need.

---

# Chapter 4 — Using XGBoost in Pipelines

### 4.1 Why pipelines still matter

XGBoost handles missing values and (optionally) categories by itself, so do you even need preprocessing? Often you still want a pipeline:

- Some columns need cleaning or feature engineering (extracting a title from a name, combining columns).
- You may want to compare XGBoost with other models that *do* need encoding and scaling, on exactly the same preprocessing.
- Tuning XGBoost's settings and preprocessing choices together, inside cross-validation, prevents leakage (Course 1, Chapter 4).
- One fitted pipeline object is easier to save, deploy and reuse.

### 4.2 The Titanic data

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

titanic = sns.load_dataset("titanic")
print(titanic.head())
print(titanic.isna().sum())
```

Some columns repeat others (`alive` is the target in words; `class` duplicates `pclass`; `who` and `adult_male` are derived from `sex` and `age`; `embark_town` duplicates `embarked`). Using `alive` would be blatant leakage. Keep a clean set:

```python
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "deck", "alone"]
X = titanic[features].copy()
y = titanic["survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
print(X.dtypes)
```

`age` is missing for about 20% of passengers and `deck` for about 77%.

### 4.3 Option A: let XGBoost handle it natively

```python
X_native = X.copy()
for col in ["sex", "embarked", "deck"]:
    X_native[col] = X_native[col].astype("category")
X_native["alone"] = X_native["alone"].astype(int)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
native = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                           enable_categorical=True, random_state=7)
scores = cross_val_score(native, X_native.loc[X_train.index], y_train, cv=skf, scoring="roc_auc")
print(f"Native handling: CV AUC {scores.mean():.3f} ± {scores.std():.3f}")
```

Missing ages and decks are left as missing. At each split, XGBoost learns whether "missing" should go left or right — so it can learn that, say, a missing deck goes with lower-class cabins.

### 4.4 Option B: a scikit-learn pipeline

The same model with explicit preprocessing in a `ColumnTransformer` (Course 1, Chapter 4):

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

numeric = ["pclass", "age", "sibsp", "parch", "fare"]
categorical = ["sex", "embarked", "deck", "alone"]

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), numeric),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

X_str = X.copy()
X_str[categorical] = X_str[categorical].astype(str).replace("nan", np.nan)

pipe = Pipeline([
    ("prep", preprocess),
    ("xgb", xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=7)),
])
scores = cross_val_score(pipe, X_str.loc[X_train.index], y_train, cv=skf, scoring="roc_auc")
print(f"Pipeline: CV AUC {scores.mean():.3f} ± {scores.std():.3f}")
```

- `add_indicator=True` adds an extra 0/1 column for each numeric column that had missing values ("age was missing"), so the model can still learn from missingness after imputation.
- Missing categories become their own category, `"missing"`, rather than being guessed.
- Converting the categorical columns to plain strings first avoids type clashes between `category`, `bool` and missing values inside the encoder.

### 4.5 Comparing models on the same preprocessing

The pipeline makes it easy to swap the model at the end:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

candidates = {
    "Logistic regression": Pipeline([("prep", preprocess), ("scale", StandardScaler(with_mean=False)),
                                     ("model", LogisticRegression(max_iter=2000))]),
    "Random forest": Pipeline([("prep", preprocess),
                               ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=7))]),
    "XGBoost": pipe,
}
for name, model in candidates.items():
    s = cross_val_score(model, X_str.loc[X_train.index], y_train, cv=skf, scoring="roc_auc")
    print(f"{name:>20}: CV AUC {s.mean():.3f} ± {s.std():.3f}")
```

`StandardScaler(with_mean=False)` is needed because one-hot output is a sparse matrix, which can't be centered without making it dense.

On a small dataset like Titanic, the three are close — a reminder that XGBoost's edge grows with data size and complexity.

### 4.6 Tuning the whole pipeline

Search over XGBoost's settings using the `step__parameter` naming from Course 1:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint

search = RandomizedSearchCV(
    pipe,
    {"xgb__max_depth": randint(2, 7),
     "xgb__learning_rate": uniform(0.01, 0.2),
     "xgb__n_estimators": randint(100, 600),
     "xgb__subsample": uniform(0.6, 0.4),
     "xgb__colsample_bytree": uniform(0.6, 0.4),
     "xgb__min_child_weight": randint(1, 10)},
    n_iter=30, cv=skf, scoring="roc_auc", random_state=7, n_jobs=-1,
).fit(X_str.loc[X_train.index], y_train)

print("Best CV AUC:", round(search.best_score_, 3))
from sklearn.metrics import roc_auc_score
test_prob = search.predict_proba(X_str.loc[X_test.index])[:, 1]
print("Test AUC:", round(roc_auc_score(y_test, test_prob), 3))
```

### 4.7 Saving the fitted pipeline

```python
import joblib

joblib.dump(search.best_estimator_, "titanic_xgb_pipeline.joblib")
loaded = joblib.load("titanic_xgb_pipeline.joblib")

new_passenger = pd.DataFrame([{"pclass": 3, "sex": "male", "age": 28, "sibsp": 0, "parch": 0,
                               "fare": 8.05, "embarked": "S", "deck": np.nan, "alone": "True"}])
print("Survival probability:", loaded.predict_proba(new_passenger)[0, 1].round(3))
```

One file holds the preprocessing *and* the model, so new data goes through exactly the same steps. This is the core of deploying a model — Capstone 1 builds an API around a file like this.

### Chapter 4 exercises

**Exercise 4.1 — Add a feature.** Add a `family_size` column (`sibsp + parch + 1`) and an `is_child` flag (`age < 14`, missing treated as not a child) to `X_str`, update the column lists, and rerun the pipeline's CV. Did it help?

**Exercise 4.2 — Does `add_indicator` matter?** Compare CV AUC with `add_indicator=True` and `False`. Then check the survival rate for passengers with and without a recorded age. Explain why the indicator might help.

```python
print(titanic.groupby(titanic["age"].isna())["survived"].mean())
```

**Exercise 4.3 — Final model report.** Using the tuned pipeline, report on the test set: confusion matrix, precision and recall for survivors, ROC AUC, and the top 10 features by XGBoost gain. Get the feature names with `search.best_estimator_.named_steps["prep"].get_feature_names_out()`.

> Hint: in the pipeline, XGBoost sees features named `f0, f1, …` in that order. Map them back with the list from `get_feature_names_out()`.

### Chapter 4 quiz

1. Give two reasons to use a pipeline even though XGBoost handles missing values itself.
2. What does `SimpleImputer(add_indicator=True)` add?
3. Why is `alive` excluded from the Titanic features?
4. What's the parameter name for XGBoost's `max_depth` inside a pipeline step called `xgb`?
5. Why save the whole pipeline rather than just the model?

### Chapter 4 solutions

**Exercise 4.1**

```python
X_fe = X_str.copy()
X_fe["family_size"] = X["sibsp"] + X["parch"] + 1
X_fe["is_child"] = (X["age"] < 14).astype(int)

preprocess_fe = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), numeric + ["family_size", "is_child"]),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
pipe_fe = Pipeline([("prep", preprocess_fe),
                    ("xgb", xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=7))])
s = cross_val_score(pipe_fe, X_fe.loc[X_train.index], y_train, cv=skf, scoring="roc_auc")
print(f"With new features: CV AUC {s.mean():.3f} ± {s.std():.3f}")
```

*Why:* `age < 14` is False for missing ages, so missing counts as "not a child". The change is usually small and within the CV spread: trees can already combine `sibsp`, `parch` and `age` themselves. Hand-made features help most when they express something trees find hard, like ratios or text extracted from strings.

**Exercise 4.2**

```python
for flag in [True, False]:
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=flag), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    p = Pipeline([("prep", prep), ("xgb", xgb.XGBClassifier(n_estimators=300, learning_rate=0.05,
                                                            max_depth=4, random_state=7))])
    s = cross_val_score(p, X_str.loc[X_train.index], y_train, cv=skf, scoring="roc_auc")
    print(f"add_indicator={flag}: CV AUC {s.mean():.3f}")

print(titanic.groupby(titanic["age"].isna())["survived"].mean())
```

*Why:* passengers with no recorded age survived noticeably less often — missingness itself carries information (probably because records for lower-class passengers were less complete). After median imputation, without the indicator, those passengers look like ordinary 28-year-olds and the signal is lost. Here the CV score comes out the same either way (0.868) — class and fare already carry most of that signal — but the habit matters on real data.

**Exercise 4.3**

```python
from sklearn.metrics import confusion_matrix, classification_report

best = search.best_estimator_
X_te = X_str.loc[X_test.index]
pred = best.predict(X_te)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["died", "survived"]))
print("ROC AUC:", round(roc_auc_score(y_test, best.predict_proba(X_te)[:, 1]), 3))

names = best.named_steps["prep"].get_feature_names_out()
gain = best.named_steps["xgb"].get_booster().get_score(importance_type="gain")
imp = pd.Series({names[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False)
print(imp.head(10).round(2))
```

*Why:* `k[1:]` strips the "f" from "f12" to get the column position. Sex dominates ("women and children first"), followed by whether the deck is missing and passenger class. A missing deck is largely a stand-in for lower class, because cabin records survive mostly for first-class passengers.

**Quiz answers**

1. Any two of: feature engineering, comparing with models that need encoding, tuning preprocessing and model together without leakage, one object to save and deploy.
2. Extra 0/1 columns marking which values were originally missing.
3. It's the target written as a word — using it would be leakage.
4. `xgb__max_depth`.
5. New data must go through exactly the same preprocessing; saving the pipeline guarantees that.

---

# Course project — Credit Card Fraud Detector

### The brief

A card issuer wants to flag fraudulent transactions for review. Fraud is under 0.2% of transactions. Each missed fraud costs the issuer about **$120** on average; each false alarm costs about **$5** in review time and customer annoyance. Build a model, choose a threshold based on those costs, and estimate the money saved compared with having no model.

### Data

**Credit Card Fraud Detection** (Kaggle, from the Université Libre de Bruxelles machine learning group) — 284,807 European card transactions over two days in 2013, 492 of them fraud. Features `V1`–`V28` are anonymized PCA components (Course 2!), plus `Time`, `Amount` and the target `Class`.

### Steps

1. **Repo and README** (`card-fraud-xgboost`), problem statement first.
2. **Explore.** Class balance; `Amount` and `Time` distributions by class. Note that the PCA features are already scaled and anonymous — you can't interpret them, so focus on behavior.
3. **Split by time.** Sort by `Time`; use the first ~70% to train, the next ~15% to validate (for early stopping and threshold choice) and the last ~15% to test. This mimics training on the past and predicting the future.
4. **Metric.** With 0.17% fraud, accuracy and even ROC AUC can look great while the model is useless. Use **PR AUC** (`average_precision_score`) as the main metric and report ROC AUC alongside.
5. **Baselines:** `DummyClassifier`, then logistic regression with `class_weight="balanced"`.
6. **XGBoost** with early stopping on the validation set (`eval_metric="aucpr"`). Try `scale_pos_weight` (roughly negatives ÷ positives) and compare with leaving it at 1.
7. **Tune** `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree` and `learning_rate` with random search, using time-ordered CV (`TimeSeriesSplit`) on the training portion.
8. **Threshold by cost.** On validation predictions, compute total cost = $120 × missed frauds + $5 × false alarms for each threshold, and pick the cheapest.
9. **Test once.** Report the confusion matrix, recall, precision, PR AUC and total cost — compared with no model (every fraud missed) and with the logistic regression baseline.
10. **Explain.** Gain importance and permutation importance (on validation data, using PR AUC). Write the README for a fraud-operations manager: frauds caught per 100, false alarms per day, dollars saved.

### What "done" looks like

| Area | Done when… |
|---|---|
| Split | Time-ordered train / validation / test; no shuffling across time |
| Metric | PR AUC is the main metric, with reasons given |
| Imbalance | `scale_pos_weight` compared with no weighting |
| Early stopping | Uses the validation set, never the test set |
| Cost | Threshold chosen by $120 / $5 costs, with a cost curve |
| README | Savings in dollars, frauds caught, false alarms per day |

### Stretch goals

- Calibrate probabilities with `CalibratedClassifierCV` and compare reliability plots before and after. (`scale_pos_weight` distorts probabilities — why?)
- Compare with `HistGradientBoostingClassifier` and with LightGBM (`pip install lightgbm`), on PR AUC and training time.
- Simulate a daily review team that can check only 50 transactions per day: rank by predicted probability, and report frauds caught per day under that limit.

---

# Cheat sheet

```python
import xgboost as xgb

# scikit-learn API
m = xgb.XGBClassifier(n_estimators=5000, learning_rate=0.05, max_depth=4,
                      subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                      reg_lambda=1, reg_alpha=0, gamma=0,
                      early_stopping_rounds=50, eval_metric="aucpr",
                      enable_categorical=True, random_state=0)
m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
m.best_iteration; m.evals_result(); m.predict_proba(X)[:, 1]

# Native API
d = xgb.DMatrix(X, label=y, enable_categorical=True)
booster = xgb.train(params, d, num_boost_round=500)
cv = xgb.cv(params, d, num_boost_round=2000, nfold=5, metrics="rmse",
            early_stopping_rounds=30, as_pandas=True, seed=0)

# Inspect
m.get_booster().get_score(importance_type="gain")
m.get_booster().trees_to_dataframe()
```

| Situation | Reach for |
|---|---|
| How many trees? | Early stopping on a validation set (or `xgb.cv`) |
| Overfitting | Lower `max_depth`, raise `min_child_weight`, `subsample`/`colsample_bytree` < 1, more `reg_lambda`/`gamma` |
| Underfitting | Higher `max_depth`, more rounds, lower regularization |
| Categorical columns | `enable_categorical=True` with pandas `category` dtype, or one-hot in a pipeline |
| Rare positive class | `eval_metric="aucpr"`, `scale_pos_weight`, cost-based threshold |
| Skewed regression target | Train on `log` of the target |

# Glossary

- **XGBoost:** a fast, regularized gradient-boosting library.
- **Base learner / booster:** the model added each round (`gbtree` = trees, `gblinear` = linear models).
- **Objective:** the loss XGBoost minimizes (e.g. `reg:squarederror`, `binary:logistic`).
- **DMatrix:** XGBoost's internal data structure for the native API.
- **`eta` / `learning_rate`:** how much each new tree counts.
- **`num_boost_round` / `n_estimators`:** number of boosting rounds.
- **`lambda`, `alpha`, `gamma`:** L2 penalty on leaf values, L1 penalty on leaf values, minimum loss reduction to make a split.
- **`subsample`, `colsample_bytree`:** fraction of rows / features used per tree.
- **`min_child_weight`:** minimum total weight (roughly, rows) allowed in a leaf.
- **Early stopping:** stop adding rounds once the validation score stops improving for N rounds.
- **Gain / weight / cover:** importance by loss reduction / number of splits / rows affected.
- **PR AUC (average precision):** area under the precision–recall curve; the better summary when positives are rare.
- **`scale_pos_weight`:** extra weight for the positive class in imbalanced problems.

**Next:** Course 6 — Cluster Analysis in Python, a hands-on return to clustering with SciPy.
