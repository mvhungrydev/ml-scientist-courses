# Course 11 — Model Validation in Python

*Part 2: Data preparation, features and validation · My version of DataCamp's "Model Validation in Python"*

| | |
|---|---|
| Time | 6–8 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1. Courses 4 (random forests) and 9 (time-series validation) help |
| You'll use | scikit-learn, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | An audit report on one of your earlier models, in its own Git repo |

---

## How to use this course

Same structure as before. Every earlier course used train/test splits and cross-validation. This course steps back and asks the question behind them: **how much can you trust a model's score, and how do you get a score you can trust?** You'll see how single splits mislead, how to choose the right validation scheme, how to tune without fooling yourself, and how to report results honestly.

### Datasets

- **Breast cancer** (scikit-learn) — classification.
- **Auto MPG** (`seaborn.load_dataset("mpg")`) — regression.
- **Penguins** (`seaborn.load_dataset("penguins")`) — for grouped data.

### Learning goals

By the end of this course you can:

- Explain the difference between **seen** and **unseen** data, and between **parameters** and **hyperparameters**.
- Use **train / validation / test** splits correctly, and choose metrics for regression and classification.
- Show why a single holdout score is unreliable, and use **K-fold**, **stratified**, **grouped**, **repeated** and **leave-one-out** cross-validation.
- Tune hyperparameters and get an honest final estimate with **nested cross-validation**.
- Use **learning curves** to decide whether more data would help.
- Write a validation report someone else can trust.

---

# Chapter 1 — Basic Modeling in scikit-learn

### 1.1 Why validate?

A model is only useful if it works on data it hasn't seen. **Validation** estimates that — before you rely on the model. Skipping it, or doing it carelessly, leads to models that look great in a notebook and disappoint in production.

The core idea: **a model's score on the data it was trained on says almost nothing about how it will do on new data.**

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True, dtype=int)
y = mpg["mpg"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1111)

rf = RandomForestRegressor(n_estimators=100, random_state=1111).fit(X_train, y_train)
print("MAE on seen (training) data:  ", round(mean_absolute_error(y_train, rf.predict(X_train)), 2))
print("MAE on unseen (test) data:    ", round(mean_absolute_error(y_test, rf.predict(X_test)), 2))
```

The training error is a fraction of the test error. Random forests memorize their training data heavily, so the "seen" score is wildly optimistic.

### 1.2 Modeling steps

The workflow you've used throughout, made explicit:

1. **Split** off data the model will never touch during development.
2. **Choose** a model and its hyperparameters.
3. **Fit** on training data.
4. **Validate** on data the model hasn't seen (validation set or cross-validation) and iterate on steps 2–3.
5. **Test** once, on the held-back data, for a final estimate.

### 1.3 Parameters and hyperparameters

- **Parameters** are learned during `fit` (tree split points, coefficients).
- **Hyperparameters** are chosen by you before `fit` (`n_estimators`, `max_depth`).

Inspect and change hyperparameters, and copy models safely:

```python
from sklearn.base import clone

print({k: v for k, v in rf.get_params().items() if k in ["n_estimators", "max_depth", "max_features"]})

rf.set_params(n_estimators=200, max_depth=6)
print(rf.get_params()["n_estimators"], rf.get_params()["max_depth"])

fresh = clone(rf)           # same hyperparameters, NOT fitted
print("Is the clone fitted?", hasattr(fresh, "estimators_"))
```

`clone` copies the settings without the learned parameters — exactly what cross-validation does internally for every fold.

### 1.4 Classification models: predictions and probabilities

```python
from sklearn.datasets import load_breast_cancer

Xc, yc = load_breast_cancer(return_X_y=True, as_frame=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.25, random_state=1111, stratify=yc)

clf = RandomForestClassifier(n_estimators=200, random_state=1111).fit(Xc_train, yc_train)
probs = clf.predict_proba(Xc_test)[:, 1]
preds = clf.predict(Xc_test)
print("Predicted class counts:", pd.Series(preds).value_counts().to_dict())
print("First five probabilities:", probs[:5].round(2))

importances = pd.Series(clf.feature_importances_, index=Xc.columns).sort_values(ascending=False)
print(importances.head(5).round(3))
```

For a random forest, the predicted probability is the share of trees voting for each class. Feature importances describe what the model **uses** — not whether its predictions are **any good**. That's what validation is for.

### Chapter 1 exercises

**Exercise 1.1 — Seen vs. unseen across models.** For the MPG data, compare training MAE and test MAE for `LinearRegression`, `DecisionTreeRegressor()` (no limits) and `RandomForestRegressor(n_estimators=200)`. Put them in a table with the gap (test − train). Which model's training score is most misleading?

**Exercise 1.2 — Reuse hyperparameters.** Fit a random forest classifier with `max_depth=4, n_estimators=150, min_samples_leaf=3`. Use `clone` to make a copy, fit the copy on a **different** random 75% of the data, and compare the two models' top-5 feature importances. How stable are they?

**Exercise 1.3 — Probabilities vs. classes.** Count how many test predictions from `clf` have probabilities between 0.3 and 0.7. What's the accuracy within that band compared with outside it?

### Chapter 1 quiz

1. Why is a model's training score a poor guide to new data?
2. List the five modeling steps.
3. What's the difference between `set_params` and `clone`?
4. What does a random forest's predicted probability represent?
5. Do high feature importances mean the model is accurate?

### Chapter 1 solutions

**Exercise 1.1**

```python
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

rows = []
for name, m in [("Linear", LinearRegression()), ("Tree", DecisionTreeRegressor(random_state=0)),
                ("Forest", RandomForestRegressor(n_estimators=200, random_state=0))]:
    m.fit(X_train, y_train)
    tr = mean_absolute_error(y_train, m.predict(X_train))
    te = mean_absolute_error(y_test, m.predict(X_test))
    rows.append((name, tr, te, te - tr))
print(pd.DataFrame(rows, columns=["model", "train_MAE", "test_MAE", "gap"]).round(2))
```

*Why:* the unlimited tree scores a perfect 0 on training data — every training car has its own leaf — so its training score is completely misleading. The linear model's two scores are close, because it can't memorize. A large gap is the signature of overfitting, and it's why validation must use unseen data.

**Exercise 1.2**

```python
base = RandomForestClassifier(max_depth=4, n_estimators=150, min_samples_leaf=3, random_state=0)
a = base.fit(Xc_train, yc_train)
copy = clone(base)
X2, _, y2, _ = train_test_split(Xc, yc, test_size=0.25, random_state=7, stratify=yc)
b = copy.fit(X2, y2)
top_a = pd.Series(a.feature_importances_, index=Xc.columns).nlargest(5).index.tolist()
top_b = pd.Series(b.feature_importances_, index=Xc.columns).nlargest(5).index.tolist()
print("Model A top 5:", top_a)
print("Model B top 5:", top_b)
print("In common:", len(set(top_a) & set(top_b)))
```

*Why:* `fit` returns the same object, so `a` and `base` are the same model — that's why we clone before fitting the second one. Usually most of the top five overlap but the order shifts. Importances are themselves estimates that vary with the data — treat small differences in ranking as noise.

**Exercise 1.3**

```python
unsure = (probs > 0.3) & (probs < 0.7)
correct = preds == yc_test.values
print(f"Unsure predictions: {unsure.sum()} of {len(probs)}")
print(f"Accuracy when unsure: {correct[unsure].mean():.2f}   when confident: {correct[~unsure].mean():.2f}")
```

*Why:* most mistakes sit in the unsure band, while confident predictions are almost all correct. A single accuracy number hides this; breaking results down by confidence shows where the model can be trusted.

**Quiz answers**

1. The model has seen those exact rows and may have memorized them; it says little about rows it hasn't seen.
2. Split, choose model and hyperparameters, fit, validate and iterate, test once.
3. `set_params` changes settings on an existing model; `clone` makes a new, unfitted model with the same settings.
4. The share of trees voting for that class.
5. No — importances show what the model relies on, not whether its predictions are correct.

---

# Chapter 2 — Validation Basics

### 2.1 Training, validation and testing

Using one holdout set for **both** choosing the model and reporting its score makes the reported score optimistic: you picked the model that happened to do best on that particular set. The fix is a **second** holdout:

- **Training set:** fit models.
- **Validation set:** compare models and choose hyperparameters.
- **Test set:** touched once, at the very end, for the final estimate.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True, dtype=int)
y = mpg["mpg"]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=1)
print(len(X_train), len(X_val), len(X_test))           # 60% / 20% / 20%
```

Splitting twice: first carve off the test set, then split what's left into training and validation. `0.25` of the remaining 80% is 20% of the total.

```python
results = {}
for depth in [2, 4, 6, 8, None]:
    m = RandomForestRegressor(n_estimators=200, max_depth=depth, random_state=1).fit(X_train, y_train)
    results[depth] = mean_absolute_error(y_val, m.predict(X_val))
best_depth = min(results, key=results.get)
print({k: round(v, 2) for k, v in results.items()}, "→ best depth:", best_depth)

final = RandomForestRegressor(n_estimators=200, max_depth=best_depth, random_state=1).fit(X_temp, y_temp)
print("Final test MAE:", round(mean_absolute_error(y_test, final.predict(X_test)), 2))
```

After choosing, the final model is retrained on training **plus** validation data (more data, same settings), then scored once on the test set.

With small datasets, a 20% validation set is only ~80 rows — noisy. That's the motivation for cross-validation in Chapter 3.

### 2.2 Regression metrics

| Metric | Formula (in words) | Units | Properties |
|---|---|---|---|
| **MAE** | average absolute error | target units | easy to explain; treats all errors equally |
| **MSE** | average squared error | squared units | punishes big errors heavily |
| **RMSE** | square root of MSE | target units | like MSE, but readable |
| **R²** | share of variance explained | none | relative to predicting the mean |

```python
pred = final.predict(X_test)
print("MAE: ", round(mean_absolute_error(y_test, pred), 2))
print("MSE: ", round(mean_squared_error(y_test, pred), 2))
print("RMSE:", round(root_mean_squared_error(y_test, pred), 2))
```

RMSE is always at least as large as MAE; the bigger the gap between them, the more your errors include a few large misses. Choose the metric that matches the cost of errors: if being off by 10 is more than twice as bad as being off by 5, use RMSE; if not, MAE.

### 2.3 Performance on subsets

An overall score can hide groups where the model does badly:

```python
test_frame = X_test.assign(actual=y_test, pred=pred, abs_err=(y_test - pred).abs())
test_frame["origin"] = mpg.loc[X_test.index, "origin"]
print(test_frame.groupby("origin")["abs_err"].agg(["mean", "size"]).round(2))
print(test_frame.groupby("cylinders")["abs_err"].agg(["mean", "size"]).round(2))
```

Always check results for the groups that matter to the business (regions, customer types, product lines) — and their sizes, because a group of 5 rows gives a very noisy average.

### 2.4 Classification metrics recap

From Course 1, Chapter 3:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

Xc, yc = load_breast_cancer(return_X_y=True, as_frame=True)
yc = 1 - yc                                         # make malignant = 1 (the positive class)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3, random_state=1, stratify=yc)

clf = RandomForestClassifier(n_estimators=200, random_state=1).fit(Xc_tr, yc_tr)
p = clf.predict(Xc_te)
tn, fp, fn, tp = confusion_matrix(yc_te, p).ravel()
print(f"TN {tn}  FP {fp}  FN {fn}  TP {tp}")
print("Accuracy:", round(accuracy_score(yc_te, p), 3), " Precision:", round(precision_score(yc_te, p), 3),
      " Recall:", round(recall_score(yc_te, p), 3), " F1:", round(f1_score(yc_te, p), 3))
```

`confusion_matrix(...).ravel()` flattens the 2×2 table in the order TN, FP, FN, TP. Precision answers "of the cases flagged, how many were right?"; recall answers "of the real cases, how many did we catch?"

### 2.5 The bias-variance tradeoff, measured

Course 4 introduced bias and variance. With a validation set you can see them directly: compare training and validation error as a model gets more flexible.

```python
train_err, val_err = [], []
depths = range(1, 16)
for d in depths:
    m = RandomForestRegressor(n_estimators=100, max_depth=d, random_state=1).fit(X_train, y_train)
    train_err.append(mean_absolute_error(y_train, m.predict(X_train)))
    val_err.append(mean_absolute_error(y_val, m.predict(X_val)))

plt.plot(depths, train_err, "o-", label="training MAE")
plt.plot(depths, val_err, "o-", label="validation MAE")
plt.xlabel("max_depth"); plt.ylabel("MAE (mpg)"); plt.legend()
plt.title("Underfitting on the left, overfitting gap growing to the right")
plt.show()
```

- **Underfitting (high bias):** both errors high and close together.
- **Overfitting (high variance):** training error much lower than validation error.
- The best model has the lowest **validation** error, even though its training error isn't the lowest.

### Chapter 2 exercises

**Exercise 2.1 — Optimistic validation scores.** Repeat 2.1 but try 40 different random-forest settings (vary `max_depth`, `min_samples_leaf` and `max_features`). Record the best validation MAE, then the test MAE of that same model (refitted on train + validation). Which is lower? Repeat with 5 different `random_state` values for the splits and summarize the pattern.

**Exercise 2.2 — RMSE vs. MAE.** Make two sets of fake predictions for `y_test`: (a) every prediction off by exactly 3 mpg, (b) 90% perfect and 10% off by 30 mpg. Compute MAE and RMSE for both. Which metric tells them apart?

**Exercise 2.3 — Choose a metric for the business.** For the breast cancer model, compute precision and recall at thresholds 0.2, 0.35, 0.5 and 0.65. A hospital says missing a cancer is 20× worse than a false alarm. Which threshold would you pick? Show the expected cost (20 × FN + FP) for each.

### Chapter 2 quiz

1. Why use separate validation and test sets?
2. After choosing hyperparameters, what data do you retrain the final model on?
3. When is RMSE a better choice than MAE?
4. Why check performance on subsets, and what should you look at besides the average error?
5. In a training-vs-validation error plot, what does a large gap mean?

### Chapter 2 solutions

**Exercise 2.1**

```python
rng = np.random.default_rng(0)
summary = []
for seed in range(5):
    Xt, Xte, yt, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    Xtr, Xva, ytr, yva = train_test_split(Xt, yt, test_size=0.25, random_state=seed)
    best = (None, np.inf)
    for _ in range(40):
        params = {"max_depth": int(rng.integers(2, 15)), "min_samples_leaf": int(rng.integers(1, 10)),
                  "max_features": float(rng.uniform(0.3, 1.0))}
        m = RandomForestRegressor(n_estimators=100, random_state=0, **params).fit(Xtr, ytr)
        v = mean_absolute_error(yva, m.predict(Xva))
        if v < best[1]:
            best = (params, v)
    m = RandomForestRegressor(n_estimators=100, random_state=0, **best[0]).fit(Xt, yt)
    summary.append((seed, best[1], mean_absolute_error(yte, m.predict(Xte))))
print(pd.DataFrame(summary, columns=["split seed", "best validation MAE", "test MAE"]).round(2))
```

*Why:* in principle, picking the winner out of 40 tries partly picks the one that got lucky on that validation set, so its validation score is biased toward looking good — that's why the test set must stay untouched until the end. But look at the actual numbers: the validation MAE is lower than the test MAE in some splits and higher in others. With only about 80 validation rows, the **noise** from which rows land in each set is bigger than the selection bias. That's the second lesson, and the more important one here: a single small validation set is too noisy to trust — which is what cross-validation fixes.

**Exercise 2.2**

```python
yt_arr = y_test.to_numpy()
a = yt_arr + 3
b = yt_arr.copy()
idx = np.random.default_rng(1).choice(len(b), size=len(b) // 10, replace=False)
b[idx] += 30
for name, p in [("all off by 3", a), ("10% off by 30", b)]:
    print(f"{name:>14}: MAE {mean_absolute_error(yt_arr, p):.2f}  RMSE {root_mean_squared_error(yt_arr, p):.2f}")
```

*Why:* both have about the same MAE (~3), but RMSE is much larger for the second, because squaring makes the few huge misses dominate. If occasional huge misses are dangerous (stocking a warehouse, dosing a drug), RMSE reveals them; MAE doesn't.

**Exercise 2.3**

```python
probs = clf.predict_proba(Xc_te)[:, 1]
for t in [0.2, 0.35, 0.5, 0.65]:
    pt = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yc_te, pt).ravel()
    print(f"t={t:.2f}: precision {precision_score(yc_te, pt):.2f}  recall {recall_score(yc_te, pt):.2f}  "
          f"cost {20 * fn + fp}")
```

*Why:* with misses 20× as costly, lower thresholds win: you accept more false alarms to catch nearly every cancer. In practice choose the threshold on validation or cross-validated predictions, not the test set; here we look at the test set only to see the trade-off.

**Quiz answers**

1. Choosing the best model on a set biases that set's score optimistically; a separate test set gives an unbiased final estimate.
2. Training plus validation data, with the chosen hyperparameters.
3. When large errors are disproportionately costly.
4. An overall average can hide groups where the model does badly; also check the size of each group.
5. Overfitting (high variance).

---

# Chapter 3 — Cross-Validation

### 3.1 The problem with a single holdout

How much does a holdout score depend on **which** rows land in it?

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

mpg = sns.load_dataset("mpg").dropna()
X = pd.get_dummies(mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True, dtype=int)
y = mpg["mpg"]

scores = []
for seed in range(50):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    m = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    scores.append(mean_absolute_error(yte, m.predict(Xte)))

plt.hist(scores, bins=15)
plt.xlabel("Test MAE"); plt.title("Same model, 50 different random splits")
plt.show()
print(f"MAE ranged from {min(scores):.2f} to {max(scores):.2f}")
```

The **same model** scores anywhere across a wide range depending purely on the split. If you compared two models on one split each, the difference could easily be luck.

### 3.2 K-fold cross-validation

**K-fold** splits the data into K folds; each fold takes a turn as the validation set while the others train. Every row is validated exactly once.

```python
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=1)
for i, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Fold {i}: {len(train_idx)} train rows, {len(val_idx)} validation rows, "
          f"first validation rows {val_idx[:5]}")
```

`split` returns **row positions**, so you'd use `X.iloc[train_idx]`. In practice, scikit-learn's helpers do this for you:

```python
from sklearn.model_selection import cross_val_score, cross_validate

rf = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
cv_mae = -cross_val_score(rf, X, y, cv=kf, scoring="neg_mean_absolute_error")
print("Fold MAEs:", cv_mae.round(2), " mean:", cv_mae.mean().round(2), " std:", cv_mae.std().round(2))
```

`cross_validate` gives more: several metrics at once, training scores, and timing.

```python
res = cross_validate(rf, X, y, cv=kf, return_train_score=True,
                     scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
print(pd.DataFrame(res).drop(columns=["fit_time", "score_time"]).mean().round(3))
```

Comparing `train_mae` with `test_mae` (validation) shows the overfitting gap in one call.

### 3.3 Choosing the right splitter

| Data | Splitter | Why |
|---|---|---|
| Regression, independent rows | `KFold(shuffle=True)` | the default |
| Classification | `StratifiedKFold` | keeps class shares in every fold |
| Several rows per person, patient, store… | `GroupKFold` / `StratifiedGroupKFold` | a group never appears in both training and validation |
| Time series | `TimeSeriesSplit` | always train on the past (Course 9) |
| Very small data | `LeaveOneOut` or repeated K-fold | uses almost all rows for training |

Passing an integer (`cv=5`) uses `StratifiedKFold` for classifiers and plain, **unshuffled** `KFold` otherwise — if your rows are sorted in some way, unshuffled folds can be badly unbalanced. Passing an explicit splitter makes your intent clear.

### 3.4 Grouped data

If the same entity appears in several rows, random folds put some of its rows in training and some in validation. The model then recognizes the entity rather than learning the general pattern, and scores look too good.

Simulate it: penguins measured several times each, with measurements that vary slightly.

```python
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

penguins = sns.load_dataset("penguins").dropna().reset_index(drop=True)
rng = np.random.default_rng(0)
feats = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

repeated = penguins.loc[penguins.index.repeat(5)].reset_index().rename(columns={"index": "penguin_id"})
noise_scale = penguins[feats].std().to_numpy() * 0.05
repeated[feats] = repeated[feats] + rng.normal(0, 1, (len(repeated), 4)) * noise_scale
Xg, yg, groups = repeated[feats], repeated["sex"], repeated["penguin_id"]

clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
naive = cross_val_score(clf, Xg, yg, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
grouped = cross_val_score(clf, Xg, yg, cv=GroupKFold(n_splits=5), groups=groups).mean()
honest_once = cross_val_score(clf, penguins[feats], penguins["sex"],
                              cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()

print(f"Random folds on repeated rows: {naive:.3f}")
print(f"GroupKFold on repeated rows:   {grouped:.3f}")
print(f"One row per penguin:           {honest_once:.3f}")
```

Predicting a penguin's sex from its body measurements: random folds score much higher, because each penguin's near-duplicate rows are on both sides of the split. `GroupKFold` gives the honest number, matching the one-row-per-penguin result. Real examples: several scans per patient, many transactions per customer, multiple sensor windows per volunteer (the Course 7 project).

### 3.5 Leave-one-out cross-validation (LOOCV)

**LOOCV** is K-fold with K equal to the number of rows: train on all rows but one, predict that one, repeat for every row.

```python
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import LinearRegression

small = mpg.sample(40, random_state=2)
Xs = small[["weight", "horsepower"]]
ys = small["mpg"]

loo = -cross_val_score(LinearRegression(), Xs, ys, cv=LeaveOneOut(), scoring="neg_mean_absolute_error")
k5 = -cross_val_score(LinearRegression(), Xs, ys, cv=KFold(5, shuffle=True, random_state=0),
                      scoring="neg_mean_absolute_error")
print(f"LOOCV: {len(loo)} fits, MAE {loo.mean():.2f}")
print(f"5-fold: {len(k5)} fits, MAE {k5.mean():.2f}")
```

- **Pros:** uses nearly all data for training each time — useful for very small datasets.
- **Cons:** one fit per row (slow for big data), and each validation "fold" is a single row, so you can't compute fold-level metrics like AUC.

**Repeated K-fold** (`RepeatedKFold`, `RepeatedStratifiedKFold`) is often a better choice for small data: run K-fold several times with different shuffles and average. It reduces the luck of one particular fold assignment.

### Chapter 3 exercises

**Exercise 3.1 — How many folds?** For the MPG random forest, compute the mean and standard deviation of CV MAE for K = 2, 3, 5, 10 and 20, plus the total fit time. What happens to the mean, the spread of fold scores, and the time?

**Exercise 3.2 — Unshuffled folds on sorted data.** Sort the MPG data by `model_year`, then run `cross_val_score` with `cv=5` (unshuffled) and with `KFold(5, shuffle=True, random_state=0)`. Explain the difference. When would the unshuffled version actually be the right test?

**Exercise 3.3 — Repeated CV for model comparison.** Compare a random forest and linear regression on the 40-car sample using (a) one 5-fold run, (b) `RepeatedKFold(n_splits=5, n_repeats=10)`. With (b), compute the **per-repeat** difference between the two models and how often the forest wins. Is the winner clear?

```python
from sklearn.model_selection import RepeatedKFold

rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
# TODO: cross_val_score for both models with the same rkf
# TODO: reshape each to (10, 5), average per repeat, compare
```

### Chapter 3 quiz

1. Why is a single train/test split unreliable for comparing models?
2. What does `cv=5` mean for a classifier, and for a regressor?
3. When must you use `GroupKFold`?
4. Give one advantage and one disadvantage of LOOCV.
5. What does repeated K-fold add?

### Chapter 3 solutions

**Exercise 3.1**

```python
import time
for k in [2, 3, 5, 10, 20]:
    t0 = time.perf_counter()
    s = -cross_val_score(rf, X, y, cv=KFold(k, shuffle=True, random_state=1), scoring="neg_mean_absolute_error")
    print(f"K={k:>2}: mean MAE {s.mean():.2f}  fold std {s.std():.2f}  time {time.perf_counter() - t0:.1f}s")
```

*Why:* the mean MAE improves slightly as K grows, because each model trains on a larger share of the data. The spread of individual fold scores grows, because each fold is smaller and noisier. Time grows roughly in proportion to K. 5 or 10 is the usual compromise.

**Exercise 3.2**

```python
sorted_mpg = mpg.sort_values("model_year")
Xs_sorted = pd.get_dummies(sorted_mpg.drop(columns=["mpg", "name"]), columns=["origin"], drop_first=True, dtype=int)
ys_sorted = sorted_mpg["mpg"]
unshuffled = -cross_val_score(rf, Xs_sorted, ys_sorted, cv=5, scoring="neg_mean_absolute_error")
shuffled = -cross_val_score(rf, Xs_sorted, ys_sorted, cv=KFold(5, shuffle=True, random_state=0),
                            scoring="neg_mean_absolute_error")
print("Unshuffled folds:", unshuffled.round(2), " mean", unshuffled.mean().round(2))
print("Shuffled folds:  ", shuffled.round(2), " mean", shuffled.mean().round(2))
```

*Why:* unshuffled, each fold is a block of years — the model must predict cars from years it never saw, including years outside the training range for the first and last folds. Errors are larger and vary a lot by fold. That's the *right* test if the real question is "how well will this predict next year's cars?" — the time-series logic from Course 9. For "how well does it predict typical cars?", shuffle.

**Exercise 3.3**

```python
from sklearn.model_selection import RepeatedKFold

rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
small_X = small[["weight", "horsepower"]]
forest = -cross_val_score(RandomForestRegressor(n_estimators=100, random_state=0), small_X, ys,
                          cv=rkf, scoring="neg_mean_absolute_error").reshape(10, 5).mean(axis=1)
linear = -cross_val_score(LinearRegression(), small_X, ys, cv=rkf,
                          scoring="neg_mean_absolute_error").reshape(10, 5).mean(axis=1)
diff = forest - linear
print("Per-repeat MAE difference (forest − linear):", diff.round(2))
print("Forest wins in", (diff < 0).sum(), "of 10 repeats")
```

*Why:* `reshape(10, 5)` groups the 50 scores by repeat; both models use the **same** folds, so their scores can be compared fold by fold. Here linear regression wins every one of the 10 repeats — on 40 cars with two features, the forest has too little data to beat a straight-line relationship. When one model wins (nearly) every repeat, the difference is real; when the winner flips between repeats, a single 5-fold run could have crowned either model.

**Quiz answers**

1. The score depends heavily on which rows land in the test set, so differences between models can be luck.
2. For a classifier: 5-fold `StratifiedKFold`. For a regressor: 5-fold `KFold` without shuffling.
3. When several rows belong to the same entity (person, patient, store), so that entity's rows never sit in both training and validation.
4. Advantage: uses nearly all data for training each time. Disadvantage: one fit per row (slow) and single-row validation folds.
5. Several different shuffles of the folds, averaged, which reduces the luck of one particular fold assignment.

---

# Chapter 4 — Selecting the Best Model with Hyperparameter Tuning

### 4.1 Tuning with cross-validation

Course 1 and Course 4 introduced grid and random search. Here's the validation view of it: each candidate setting is scored by cross-validation, and the best **average** wins.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, RandomizedSearchCV, GridSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, make_scorer

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
y = 1 - y                                             # malignant = 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

param_dist = {"max_depth": [2, 4, 6, 8, 12, None],
              "min_samples_leaf": [1, 2, 4, 8],
              "max_features": ["sqrt", 0.3, 0.6, 1.0]}
search = RandomizedSearchCV(RandomForestClassifier(n_estimators=200, random_state=1, n_jobs=-1),
                            param_dist, n_iter=20, cv=skf, scoring="accuracy", random_state=1)
search.fit(X_train, y_train)
print("Best:", search.best_params_, " CV accuracy:", round(search.best_score_, 3))
```

### 4.2 Read all the results, not just the winner

```python
res = pd.DataFrame(search.cv_results_)
cols = ["param_max_depth", "param_min_samples_leaf", "param_max_features", "mean_test_score", "std_test_score"]
print(res[cols].sort_values("mean_test_score", ascending=False).head(8).round(3))
```

When the top scores differ by less than their standard deviations, they're statistically tied. Choose the **simplest** (shallowest, most regularized) among them: it's more likely to hold up on new data. A common rule is the **one-standard-error rule**: pick the simplest model whose score is within one standard error of the best.

### 4.3 Scoring for what matters

Tune for the metric the business cares about. If false alarms are costly, maximize precision:

```python
precision_search = RandomizedSearchCV(RandomForestClassifier(n_estimators=200, random_state=1, n_jobs=-1),
                                      param_dist, n_iter=20, cv=skf,
                                      scoring=make_scorer(precision_score, zero_division=0),
                                      random_state=1).fit(X_train, y_train)
print("Best for precision:", precision_search.best_params_, round(precision_search.best_score_, 3))
```

`make_scorer` turns any metric function into a scorer; `zero_division=0` avoids warnings when a setting predicts no positives at all. You can also pass several metrics with `scoring={...}` and choose which one decides the winner with `refit="name"`.

Be careful optimizing precision **alone** — a model that flags only the most obvious case has perfect precision and useless recall. Usually optimize one metric while checking that others stay acceptable.

### 4.4 Nested cross-validation: an honest estimate of the whole process

`search.best_score_` is optimistic: it's the best of 20 tries, measured on the same folds used to choose it (the problem from Exercise 2.1). To estimate how well **"tune, then train"** will do on new data, wrap the whole search in an **outer** cross-validation:

```python
inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=2)
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=3)
tuned_model = RandomizedSearchCV(RandomForestClassifier(n_estimators=100, random_state=1, n_jobs=-1),
                                 param_dist, n_iter=10, cv=inner, scoring="accuracy", random_state=1)
nested = cross_val_score(tuned_model, X_train, y_train, cv=outer, scoring="accuracy")
print(f"Nested CV accuracy: {nested.mean():.3f} ± {nested.std():.3f}")
print(f"Inner best_score_ from 4.1: {search.best_score_:.3f}")
```

Each outer fold runs its own complete search on its training part, then scores the chosen model on its held-out part. The nested score estimates the performance of your **procedure**, including the tuning — it's what you should report when you can't spare a separate test set. It costs outer × inner × candidates fits, so keep searches modest.

### 4.5 Learning curves: would more data help?

A **learning curve** shows training and validation scores as the training set grows:

```python
from sklearn.model_selection import learning_curve

sizes, train_scores, val_scores = learning_curve(
    RandomForestClassifier(n_estimators=100, max_depth=6, random_state=1, n_jobs=-1),
    X_train, y_train, cv=skf, train_sizes=np.linspace(0.1, 1.0, 8), scoring="accuracy")

plt.plot(sizes, train_scores.mean(axis=1), "o-", label="training")
plt.plot(sizes, val_scores.mean(axis=1), "o-", label="validation")
plt.fill_between(sizes, val_scores.mean(axis=1) - val_scores.std(axis=1),
                 val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.2)
plt.xlabel("Training rows"); plt.ylabel("Accuracy"); plt.legend()
plt.title("Learning curve")
plt.show()
```

How to read it:

- **Validation still rising at the right edge:** more data would probably help.
- **Both curves flat and close together:** more data won't help much; you need better features or a more flexible model.
- **Big gap that isn't closing:** overfitting; regularize, simplify, or get more data.

### 4.6 Selecting and reporting the final model

1. Choose the model and settings using **cross-validation on training data only**, preferring the simplest among near-ties.
2. Estimate the performance of that procedure honestly — **nested CV**, or a held-out **test set** used once.
3. Retrain the chosen settings on **all the training data**.
4. Report the final score **with its uncertainty** (CV spread, or a bootstrap interval), the metric and why, the validation scheme, and any subgroup results.

```python
final = search.best_estimator_                       # already refitted on all training data
test_acc = accuracy_score(y_test, final.predict(X_test))

rng = np.random.default_rng(0)
correct = (final.predict(X_test) == y_test.to_numpy()).astype(float)
boot = [rng.choice(correct, size=len(correct), replace=True).mean() for _ in range(2000)]
print(f"Test accuracy {test_acc:.3f} (95% bootstrap interval {np.percentile(boot, 2.5):.3f}–{np.percentile(boot, 97.5):.3f})")
```

With 143 test rows, the interval spans several percentage points — honest reporting includes that.

### Chapter 4 exercises

**Exercise 4.1 — One-standard-error rule.** From the search in 4.1, compute the standard error of the best setting's score (`std_test_score / sqrt(5)`). List all settings within one standard error of the best, and choose the one with the smallest `max_depth` (treat `None` as deepest). Compare its test accuracy with the overall winner's.

**Exercise 4.2 — Optimism of best_score_.** Run 4.1's search with `n_iter` = 5, 20 and 60. For each, record `best_score_` and the nested CV score (using the same `n_iter` inside). How does the gap between them change as the search grows? Why?

**Exercise 4.3 — Learning curves for two models.** Draw learning curves for `LogisticRegression` (scaled, in a pipeline) and `RandomForestClassifier(max_depth=None)` on the breast cancer training data, side by side. For each, would you rather have more data or a different model?

### Chapter 4 quiz

1. Why is `best_score_` from a search optimistic?
2. What is the one-standard-error rule?
3. What does nested cross-validation estimate?
4. On a learning curve, validation accuracy is still rising at the largest training size. What does that suggest?
5. Name four things a good model report includes.

### Chapter 4 solutions

**Exercise 4.1**

```python
res = pd.DataFrame(search.cv_results_)
best = res.loc[res["mean_test_score"].idxmax()]
se = best["std_test_score"] / np.sqrt(5)
close = res[res["mean_test_score"] >= best["mean_test_score"] - se].copy()
close["depth_rank"] = close["param_max_depth"].apply(lambda d: 99 if d is None or pd.isna(d) else d)
simplest = close.sort_values(["depth_rank", "mean_test_score"], ascending=[True, False]).iloc[0]
print("Within one SE:", len(close), "settings")
print("Simplest:", simplest["params"])

simple_model = RandomForestClassifier(n_estimators=200, random_state=1, n_jobs=-1, **simplest["params"]).fit(X_train, y_train)
print("Simplest test accuracy:", round(accuracy_score(y_test, simple_model.predict(X_test)), 3),
      " Winner test accuracy:", round(accuracy_score(y_test, search.best_estimator_.predict(X_test)), 3))
```

*Why:* several settings are typically within one standard error of the best — statistically tied. The simplest of them usually scores about the same on the test set, with less risk of overfitting and faster predictions.

**Exercise 4.2**

```python
for n in [5, 20, 60]:
    s = RandomizedSearchCV(RandomForestClassifier(n_estimators=100, random_state=1, n_jobs=-1),
                           param_dist, n_iter=n, cv=inner, scoring="accuracy", random_state=1)
    s.fit(X_train, y_train)
    nested_n = cross_val_score(s, X_train, y_train, cv=outer, scoring="accuracy").mean()
    print(f"n_iter={n:>2}: best_score_ {s.best_score_:.3f}   nested {nested_n:.3f}   gap {s.best_score_ - nested_n:+.3f}")
```

*Why:* in theory, the more settings you try, the more chances one gets lucky on the validation folds, so `best_score_` should drift above the honest nested score. On this easy, clean dataset the gap is essentially zero — the settings mostly perform alike, so there's little luck to exploit. On small, noisy datasets with big searches, the gap can be several points. Nested CV is how you find out which situation you're in.

**Exercise 4.3**

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (name, model) in zip(axes, [("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
                                    ("Deep random forest", RandomForestClassifier(n_estimators=100, random_state=1, n_jobs=-1))]):
    sz, tr, va = learning_curve(model, X_train, y_train, cv=skf, train_sizes=np.linspace(0.1, 1.0, 8))
    ax.plot(sz, tr.mean(1), "o-", label="training"); ax.plot(sz, va.mean(1), "o-", label="validation")
    ax.set_title(name); ax.set_xlabel("Training rows"); ax.legend()
plt.show()
```

*Why:* the deep forest's training accuracy is ~1.0 at every size, with a gap to validation that slowly narrows — more data would help it a little. Logistic regression's two curves sit close together near the top — it's already doing about as well as this feature set allows, so more data of the same kind won't change much.

**Quiz answers**

1. It's the best of many tries, scored on the same folds used to pick it, so luck inflates it.
2. Choose the simplest model whose score is within one standard error of the best score.
3. The performance of the whole procedure — tuning plus training — on new data.
4. More training data would probably improve the model.
5. Any four of: the metric and why, the validation scheme, the score with its uncertainty, subgroup results, the final settings, how the test set was used.

---

# Course project — Model Audit

### The brief

Your manager asks: *"How much should we trust the model you built in an earlier course?"* Audit one of your own models as if you were a skeptical reviewer — then write the report.

### Data and model

Pick one of your earlier projects: the **Loan Default Predictor** (Course 1), the **Bike-Share Demand Forecast** (Course 4), or the **Airbnb Price Model** (Course 10). Use its original data and final pipeline.

### Steps

1. **Repo and README** (`model-audit`), stating which model you're auditing and the claim being tested (for example, "test AUC 0.78").
2. **Reproduce.** Rerun the original pipeline from scratch. Do you get the same number? Record any randomness (seeds, library versions).
3. **Leakage review.** For every feature: would it be known at prediction time? Was any preprocessing (scaling, imputation, encoding, feature selection, group statistics) fitted outside the cross-validation loop?
4. **Split stability.** Rerun the final evaluation with 30 different random splits (or, for time data, 5 different cut-off dates). Plot the distribution of scores. Where does the originally reported number fall?
5. **Right splitter?** Should the data have used grouped, stratified or time-based splitting? If so, rerun with the correct scheme and compare.
6. **Nested CV.** Re-estimate the performance of the full tune-then-train procedure with nested cross-validation.
7. **Metric check.** Is the reported metric the one that matches the business cost? Recompute with the better one if not.
8. **Subgroups.** Report performance for at least two meaningful subgroups (regions, customer types, seasons), with group sizes.
9. **Learning curve.** Would more data help?
10. **Report.** One page for a manager: the original claim, the honest estimate with a range, the issues found (ranked by severity), and recommendations.

### What "done" looks like

| Area | Done when… |
|---|---|
| Reproduction | Original result rerun, differences explained |
| Leakage | Every feature and preprocessing step reviewed, in a table |
| Stability | Score distribution across splits plotted |
| Validation scheme | Correct splitter used and justified |
| Honest estimate | Nested CV (or clean test) result with uncertainty |
| Report | Issues ranked by severity, with plain-language recommendations |

### Stretch goals

- Write a reusable `audit.py` with functions for split stability, nested CV and subgroup reports that work on any scikit-learn pipeline.
- Check **calibration** of predicted probabilities (`sklearn.calibration.calibration_curve`) for a classifier.
- Simulate **data drift**: shift one important feature by 10% in the test set and measure the damage.

---

# Cheat sheet

```python
from sklearn.base import clone
from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold, GroupKFold,
    TimeSeriesSplit, LeaveOneOut, RepeatedKFold, cross_val_score, cross_validate,
    GridSearchCV, RandomizedSearchCV, learning_curve)
from sklearn.metrics import make_scorer

# Three-way split
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2)
X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25)

# Cross-validation
cross_validate(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
               scoring={"auc": "roc_auc", "acc": "accuracy"}, return_train_score=True)
cross_val_score(model, X, y, cv=GroupKFold(5), groups=ids)

# Nested CV
inner_search = RandomizedSearchCV(model, params, cv=inner)
cross_val_score(inner_search, X, y, cv=outer)
```

| Situation | Reach for |
|---|---|
| Comparing models | Cross-validation with the same folds for each model |
| Classification | `StratifiedKFold` |
| Repeated entities | `GroupKFold` / `StratifiedGroupKFold` |
| Time-ordered data | `TimeSeriesSplit` |
| Tiny dataset | `RepeatedKFold` or LOOCV |
| Honest estimate after tuning | Nested CV or an untouched test set |
| "Would more data help?" | Learning curve |
| Near-tied settings | One-standard-error rule — pick the simplest |

# Glossary

- **Validation:** estimating how a model performs on unseen data.
- **Seen / unseen data:** rows used / not used to train the model.
- **Holdout set:** data set aside from training for evaluation.
- **Validation set / test set:** holdout used for choosing models / for the final estimate, once.
- **MAE / MSE / RMSE / R²:** average absolute error / average squared error / its square root / variance explained.
- **K-fold cross-validation:** K rounds, each fold used once for validation.
- **Stratified / grouped / repeated K-fold:** keeps class shares / keeps groups together / repeats with new shuffles.
- **LOOCV:** leave-one-out — K equals the number of rows.
- **`clone`:** an unfitted copy of a model with the same settings.
- **Nested cross-validation:** an outer CV around a whole tuning procedure, for an honest estimate.
- **One-standard-error rule:** choose the simplest model within one standard error of the best score.
- **Learning curve:** scores against training-set size.

**Next:** Course 12 — Hyperparameter Tuning in Python.
