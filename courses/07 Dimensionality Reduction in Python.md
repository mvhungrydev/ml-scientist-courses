# Course 7 — Dimensionality Reduction in Python

*Part 2: Data preparation, features and validation · My version of DataCamp's "Dimensionality Reduction in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1. Courses 2 (PCA, t-SNE) and 4 (random forests) help |
| You'll use | scikit-learn, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | A sensor-feature compression study in its own Git repo |

---

## How to use this course

Same structure as before. Course 2 introduced PCA and t-SNE as unsupervised tools. This course is about the practical question every modeler faces: **you have too many features — which do you keep, which do you drop, and which do you combine?**

There are two families of answers:

- **Feature selection** keeps a subset of the original features. The model stays easy to explain ("we use these 8 measurements").
- **Feature extraction** builds new features from combinations of the old ones (like PCA). It often compresses better, but the new features are harder to explain.

### Datasets

- **Breast cancer** (scikit-learn) — 30 strongly correlated measurements.
- **Diabetes** (scikit-learn) — regression with 10 features.
- **Titanic** (`seaborn.load_dataset("titanic")`) — has columns with lots of missing values.
- **Digits** (scikit-learn) — 64 pixel features, for image compression.

### Learning goals

By the end of this course you can:

- Explain the **curse of dimensionality** and show its effect on a model.
- Remove features that carry little information: **constant**, **low-variance**, **mostly missing** and **highly correlated** ones.
- Select features by their usefulness to a model: **RFE**, **tree-based importance**, **Lasso**, and a **vote** across methods.
- Use **PCA** inside a modeling pipeline, choose how many components to keep, and interpret them.
- Compress images with PCA and see what you lose.

---

# Chapter 1 — Exploring High-Dimensional Data

### 1.1 What "dimensions" are

Each feature is a dimension. A table with 30 columns describes each row as a point in 30-dimensional space. **High-dimensional** data has many features — dozens, thousands, or (for text and images) millions.

More features sound like more information, but they bring costs:

- Models train and predict more slowly and need more memory.
- More features give a model more ways to overfit, especially with few rows.
- Features are often **redundant** — several columns measure the same thing.
- Models with many features are harder to explain, and every feature has to be collected and maintained in production.

### 1.2 First pass: look for useless columns

Start by looking for columns that can't help at all. A column with a **single value** can't distinguish anything.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

titanic = sns.load_dataset("titanic")
print(titanic.shape)
print(titanic.nunique().sort_values())
```

`nunique()` counts distinct values per column. Columns with 1 distinct value are constant; drop them. Here none are constant, but several are **duplicates in disguise**: `alive` is `survived` in words, `class` is `pclass` as text, and `embark_town` is `embarked` spelled out. They add a dimension with zero new information.

```python
# Same information? Compare them side by side.
print(pd.crosstab(titanic["class"], titanic["pclass"]))
```

Every first-class passenger has `pclass` 1, and so on — the two columns are identical in meaning. Keep one.

### 1.3 Spotting redundancy visually

With a handful of numeric features, a **pair plot** shows relationships at a glance. Strong straight-line patterns mean two features carry nearly the same information.

```python
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer(as_frame=True)
X = cancer.data
y = cancer.target

subset = X[["mean radius", "mean perimeter", "mean area", "mean texture"]].copy()
subset["diagnosis"] = y.map({0: "malignant", 1: "benign"})
sns.pairplot(subset, hue="diagnosis", diag_kind="kde", plot_kws={"s": 10})
plt.show()
```

Radius, perimeter and area lie on near-perfect curves against each other — they all measure **size**. Texture is different. Three of these four columns could become one.

### 1.4 Feature selection vs. feature extraction

| | Feature selection | Feature extraction |
|---|---|---|
| What you get | A subset of the original columns | New columns, each a mix of the originals |
| Example | Keep `mean radius`, drop `mean perimeter` and `mean area` | PCA component = 0.3 × radius + 0.3 × area + … |
| Explainable? | Yes — features keep their meaning | Less — components need interpreting |
| Saves data collection? | Yes — dropped features needn't be measured | No — every original feature is still needed |
| Compression | Good | Often better |

### 1.5 t-SNE for a first look

Before reducing dimensions for a model, you can *look* at high-dimensional data in 2D with t-SNE (Course 2, Chapter 2). It shows whether classes separate at all:

```python
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X)
emb = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(X_scaled)

plt.scatter(emb[:, 0], emb[:, 1], c=y, cmap="coolwarm", s=10)
plt.title("t-SNE of 30 breast-cancer features (red = benign)")
plt.show()
```

The two diagnoses form mostly separate regions with some overlap at the border — so a model should do well, and a handful of well-chosen features may be enough. Remember: t-SNE is for looking, not for feeding into models.

### Chapter 1 exercises

**Exercise 1.1 — Find redundant columns.** For the Titanic data, list each pair of columns that encode the same information. For each pair, show evidence (a crosstab or `.equals()` comparison) and decide which to keep.

> Hint: compare `who` and `adult_male` with `sex` and `age`; compare `alone` with `sibsp + parch`.

**Exercise 1.2 — Columns with too few values.** Make a copy of the breast cancer features and add three columns: a constant (all 1s), a column that's 0 for 99% of rows and 1 for the rest, and a copy of `mean radius` rounded to the nearest 10. Use `nunique()` and `value_counts(normalize=True)` to find them. Which would you drop, and why is the 99%-zero column a judgment call?

**Exercise 1.3 — Pair plot to choose.** Draw a pair plot of the five `worst …` size and shape features: `worst radius`, `worst perimeter`, `worst area`, `worst concavity`, `worst concave points`. Which features look redundant with each other? Which two would you keep?

### Chapter 1 quiz

1. Give three costs of having many features.
2. What's the key practical difference between feature selection and feature extraction?
3. Why can't a constant column help a model?
4. What does a near-perfect line between two features in a pair plot tell you?
5. Can you feed t-SNE output into a model? Why or why not?

### Chapter 1 solutions

**Exercise 1.1**

```python
t = titanic
print((t["alive"] == "yes").equals(t["survived"] == 1))
print(pd.crosstab(t["class"], t["pclass"]))
print(pd.crosstab(t["embark_town"], t["embarked"]))
print(pd.crosstab(t["alone"], (t["sibsp"] + t["parch"]) == 0))
print(pd.crosstab(t["who"], t["sex"]))
print(pd.crosstab(t["adult_male"], t["who"]))
```

*Why:* `alive`/`survived`, `class`/`pclass`, `embark_town`/`embarked` and `alone`/`sibsp + parch == 0` are exact duplicates; `adult_male` is exactly `who == "man"`. `who` (man, woman, child) is `sex` plus an age cutoff — mostly redundant but it adds "child", so keep either `who` or `sex` + `age` rather than all three. For each pair, keep the numeric or more detailed version.

**Exercise 1.2**

```python
Xt = X.copy()
Xt["constant"] = 1
rng = np.random.default_rng(0)
Xt["mostly_zero"] = (rng.random(len(Xt)) < 0.01).astype(int)
Xt["radius_rounded"] = (Xt["mean radius"] / 10).round() * 10

print(Xt.nunique().sort_values().head(5))
print(Xt["mostly_zero"].value_counts(normalize=True))
```

*Why:* `constant` has 1 value — drop it. `radius_rounded` has only 2–3 values and duplicates `mean radius` coarsely — drop it. `mostly_zero` is the judgment call: a rare flag can be extremely valuable (a "previous fraud" flag might be 1% of rows and the strongest predictor of all). Rare isn't the same as useless; check its relationship with the target before dropping it.

**Exercise 1.3**

```python
cols = ["worst radius", "worst perimeter", "worst area", "worst concavity", "worst concave points"]
sub = X[cols].copy()
sub["diagnosis"] = y.map({0: "malignant", 1: "benign"})
sns.pairplot(sub, hue="diagnosis", diag_kind="kde", plot_kws={"s": 8})
plt.show()
```

*Why:* radius, perimeter and area are redundant (all size); concavity and concave points are related (both measure indentations) but less tightly. A sensible pair: `worst radius` (size) and `worst concave points` (shape). Two features capture most of what the five offer.

**Quiz answers**

1. Any three of: slower training and prediction, more memory, more overfitting, redundancy, harder explanation, more data to collect and maintain.
2. Selection keeps original columns (explainable, and dropped ones needn't be collected); extraction creates new mixed columns (often better compression, less explainable).
3. It has the same value for every row, so it can't tell rows apart.
4. The two features carry nearly the same information — one is mostly redundant.
5. No. t-SNE has no `transform` for new data, and its axes have no stable meaning; it's for visualization only.

---

# Chapter 2 — Feature Selection I: Selecting for Feature Information

### 2.1 The curse of dimensionality

As dimensions grow, data becomes **sparse**: the same number of rows has to cover an exponentially larger space. Distances between points become less meaningful — in very high dimensions, nearly every point is "far" from every other. Models that rely on distance (KNN, clustering) suffer most, but all models need more rows to learn reliably as features are added.

Show it: add useless random features to the breast cancer data and watch a KNN model get worse.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

cancer = load_breast_cancer(as_frame=True)
X, y = cancer.data, cancer.target
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rng = np.random.default_rng(0)

results = []
for n_noise in [0, 10, 30, 100, 300]:
    noise = pd.DataFrame(rng.normal(size=(len(X), n_noise)),
                         columns=[f"noise_{i}" for i in range(n_noise)])
    X_aug = pd.concat([X.reset_index(drop=True), noise], axis=1)
    acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                          X_aug, y, cv=skf).mean()
    results.append((n_noise, acc))
    print(f"{n_noise:>3} noise features: CV accuracy {acc:.3f}")
```

Accuracy drops steadily as useless dimensions drown out the useful ones. That's why removing features that carry no information is worthwhile.

### 2.2 Low-variance features

A feature that barely varies carries little information. scikit-learn's `VarianceThreshold` drops features whose variance is below a cutoff.

The catch: variance depends on units. Area in square micrometers has a huge variance; smoothness (around 0.1) has a tiny one. So you can't compare raw variances. A common trick is to divide each feature by its mean first, putting variances on a relative scale:

```python
from sklearn.feature_selection import VarianceThreshold

print(X.var().sort_values().head(5))                      # raw: dominated by units

normalized = X / X.mean()
print(normalized.var().sort_values().round(4).head(8))    # relative spread

selector = VarianceThreshold(threshold=0.03)
selector.fit(normalized)
mask = selector.get_support()
print(f"Kept {mask.sum()} of {len(mask)} features")
print("Dropped:", X.columns[~mask].tolist())
```

`get_support()` returns a True/False mask of the kept features. Look at what was dropped before accepting it — low relative variance doesn't guarantee a feature is useless (a feature that varies a little can still be the one that separates classes). Treat the threshold as a first filter, then check model performance.

### 2.3 Features with many missing values

A column that's mostly missing gives the model little to learn from, and imputing 80% of a column mostly invents data.

```python
titanic = sns.load_dataset("titanic")
missing_share = titanic.isna().mean().sort_values(ascending=False)
print(missing_share.head(5).round(3))

keep = missing_share[missing_share < 0.5].index
reduced = titanic[keep]
print("Dropped:", sorted(set(titanic.columns) - set(keep)))
```

`deck` is 77% missing — a candidate to drop. But as Course 5 showed, *whether* a value is missing can itself be informative (missing deck ≈ lower class). Before dropping, check whether missingness relates to the target:

```python
print(titanic.groupby(titanic["deck"].isna())["survived"].mean().round(3))
```

Passengers with no recorded deck survived far less often. So rather than dropping all deck information, you could keep a single `deck_known` flag. Dropping is a decision, not a rule.

### 2.4 Pairwise correlation

Highly correlated features are redundant. A **correlation matrix** shows every pair:

```python
corr = X.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))     # hide the upper triangle (it's a mirror)

plt.figure(figsize=(12, 10))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.6})
plt.title("Correlation matrix — breast cancer features")
plt.show()
```

- Correlation ranges from −1 (perfect opposite) through 0 (no straight-line relationship) to +1 (perfect same direction).
- `np.triu` makes a mask that hides the upper triangle, since the matrix is symmetric and the diagonal is always 1.

The deep red blocks are groups of features that measure the same thing.

### 2.5 Removing highly correlated features

Drop one feature from every pair with absolute correlation above a cutoff (0.9 or 0.95 are common):

```python
def drop_correlated(df, threshold=0.9):
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
    return df.drop(columns=to_drop), to_drop

X_reduced, dropped = drop_correlated(X, 0.9)
print(f"Kept {X_reduced.shape[1]} of {X.shape[1]} features; dropped {len(dropped)}")

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
print("All features CV accuracy:    ", cross_val_score(pipe, X, y, cv=skf).mean().round(3))
print("Reduced features CV accuracy:", cross_val_score(pipe, X_reduced, y, cv=skf).mean().round(3))
```

`k=1` in `np.triu` keeps only cells *above* the diagonal, so each pair is checked once. The model loses little or nothing with far fewer features.

This simple rule has a weakness: which member of a pair it drops depends on column order, not on which is more useful. Chapter 3's model-based methods choose more intelligently.

### 2.6 Correlation is not causation

A strong correlation between a feature and the target doesn't mean the feature *causes* it. Ice cream sales and drownings rise together — both are caused by hot weather. For **prediction**, that's fine: ice cream sales would predict drownings. But don't draw conclusions about **causes** or **interventions** from correlations ("ban ice cream to prevent drowning"), and be wary when the hidden common cause might change in the future.

### Chapter 2 exercises

**Exercise 2.1 — Curse of dimensionality for trees.** Repeat the noise experiment in 2.1 with `RandomForestClassifier(n_estimators=200)` instead of KNN. Is the forest hurt as much? Why might that be?

**Exercise 2.2 — Choose the correlation cutoff.** Use `drop_correlated` with thresholds 0.99, 0.95, 0.9, 0.8 and 0.7. For each, record the number of features kept and the 5-fold CV accuracy of a scaled logistic regression. Plot both against the threshold. Where would you set it?

```python
from sklearn.linear_model import LogisticRegression

rows = []
for th in [0.99, 0.95, 0.9, 0.8, 0.7]:
    Xr, _ = drop_correlated(X, th)
    # TODO: CV accuracy of make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    # TODO: rows.append((th, Xr.shape[1], acc))
```

**Exercise 2.3 — Missing-value filter in a pipeline.** Write a small function `drop_mostly_missing(df, max_share=0.5)` that returns the DataFrame without columns missing more than `max_share` of values, plus a new 0/1 `<col>_known` column for each dropped column. Apply it to Titanic and show the result's columns.

### Chapter 2 quiz

1. Why does KNN suffer especially from added dimensions?
2. Why can't you compare raw variances across features with different units?
3. A column is 80% missing. Give one reason to drop it and one reason to keep information from it.
4. Why does the simple "drop correlated pairs" rule sometimes drop the better feature?
5. Ice cream sales predict drownings. Is it fine to use them in a prediction model? To set policy?

### Chapter 2 solutions

**Exercise 2.1**

```python
from sklearn.ensemble import RandomForestClassifier

for n_noise in [0, 10, 30, 100, 300]:
    noise = pd.DataFrame(rng.normal(size=(len(X), n_noise)),
                         columns=[f"noise_{i}" for i in range(n_noise)])
    X_aug = pd.concat([X.reset_index(drop=True), noise], axis=1)
    acc = cross_val_score(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
                          X_aug, y, cv=skf).mean()
    print(f"{n_noise:>3} noise features: CV accuracy {acc:.3f}")
```

*Why:* the forest degrades much more slowly. Each split picks the best feature, so noise features are mostly ignored when real ones are better. But with hundreds of noise features, many splits only *see* noise (because each split considers a random subset), so performance still slips. Every model benefits from dropping junk; distance-based models benefit most.

**Exercise 2.2**

```python
from sklearn.linear_model import LogisticRegression

rows = []
for th in [0.99, 0.95, 0.9, 0.8, 0.7]:
    Xr, _ = drop_correlated(X, th)
    acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                          Xr, y, cv=skf).mean()
    rows.append((th, Xr.shape[1], acc))
res = pd.DataFrame(rows, columns=["threshold", "features", "cv_accuracy"])
print(res.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(res.threshold, res.features, "o-"); axes[0].set_title("Features kept")
axes[1].plot(res.threshold, res.cv_accuracy, "o-"); axes[1].set_title("CV accuracy")
for ax in axes: ax.set_xlabel("Correlation threshold"); ax.invert_xaxis()
plt.show()
```

*Why:* the x-axis is inverted so stricter thresholds (dropping more) are on the right. Feature count falls quickly while accuracy holds up until the threshold gets low; around 0.8–0.9 is usually a good balance here. Note this selection used all of `X` before cross-validation — strictly, that leaks a little information. Chapter 3 shows selection inside pipelines.

**Exercise 2.3**

```python
def drop_mostly_missing(df, max_share=0.5):
    share = df.isna().mean()
    drop = share[share > max_share].index
    out = df.drop(columns=drop).copy()
    for col in drop:
        out[f"{col}_known"] = df[col].notna().astype(int)
    return out

print(drop_mostly_missing(sns.load_dataset("titanic")).columns.tolist())
```

*Why:* only `deck` exceeds 50% missing, so it's replaced by `deck_known`. This keeps the useful signal (whether a deck was recorded) while dropping the mostly invented values. Wrapping it in a function makes it reusable — and later it can become a custom transformer in a pipeline.

**Quiz answers**

1. It relies on distances, and with many dimensions (especially useless ones) distances become dominated by noise and less meaningful.
2. Variance is measured in squared units, so a feature measured in large units always has a larger variance.
3. Drop: little real data, and imputing would mostly invent values. Keep information: whether it's missing may relate to the target (keep a "known" flag).
4. It drops whichever comes later in column order, not the one that's less useful for prediction.
5. For prediction, yes — the correlation is real. For policy, no — the relationship isn't causal (hot weather drives both).

---

# Chapter 3 — Feature Selection II: Selecting for Model Accuracy

### 3.1 Let the model choose

Chapter 2's filters looked only at the features. The methods here look at **how useful each feature is to a model** predicting the target.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

cancer = load_breast_cancer(as_frame=True)
X, y = cancer.data, cancer.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X_train, y_train)
print("All 30 features, test accuracy:", round(full.score(X_test, y_test), 3))
```

### 3.2 Recursive Feature Elimination (RFE)

**RFE** repeatedly fits a model, drops the least important feature(s) — judged by coefficient size or feature importance — and refits, until the requested number remain.

```python
from sklearn.feature_selection import RFE

rfe = make_pipeline(
    StandardScaler(),
    RFE(estimator=LogisticRegression(max_iter=5000), n_features_to_select=6, step=1),
)
rfe.fit(X_train, y_train)
selector = rfe.named_steps["rfe"]

print("Kept:", X.columns[selector.support_].tolist())
print("Test accuracy with 6 features:", round(rfe.score(X_test, y_test), 3))

ranking = pd.Series(selector.ranking_, index=X.columns).sort_values()
print(ranking.head(12))
```

- `step=1` drops one feature per round. Larger steps are faster but cruder.
- `ranking_` shows the order of elimination: 1 means kept, 2 was dropped last, and so on.
- Because the pipeline scales first, the coefficients are comparable — essential when RFE ranks by coefficient size.

Why drop one at a time instead of keeping the top 6 from a single fit? Because importance changes as features leave: when one of two correlated features goes, the other often becomes much more important.

### 3.3 Choosing how many features with RFECV

`RFECV` runs RFE inside cross-validation and picks the number of features with the best CV score:

```python
from sklearn.feature_selection import RFECV

rfecv = RFECV(LogisticRegression(max_iter=5000), step=1, cv=skf, scoring="accuracy", min_features_to_select=1)
rfecv_pipe = make_pipeline(StandardScaler(), rfecv).fit(X_train, y_train)

scores = rfecv.cv_results_["mean_test_score"]
plt.plot(range(1, len(scores) + 1), scores, "o-", markersize=3)
plt.xlabel("Number of features"); plt.ylabel("CV accuracy")
plt.title("RFECV")
plt.show()
print("Best number of features:", rfecv.n_features_)
```

The curve usually rises fast and then flattens. The "best" count is often on a long plateau; choosing a smaller count within the plateau gives nearly the same accuracy with a simpler model.

### 3.4 Tree-based feature importance

A random forest's `feature_importances_` (Course 4, Chapter 3) can drive selection too. `SelectFromModel` keeps features above an importance threshold:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X_train, y_train)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.head(10).round(3))

sfm = SelectFromModel(rf, threshold="mean", prefit=True)
print("Features above mean importance:", int(sfm.get_support().sum()))
```

- `threshold="mean"` keeps features more important than average. You can also give a number, or `"median"`.
- `prefit=True` reuses the already fitted forest.

RFE also works with forests (it uses `feature_importances_` instead of coefficients):

```python
rfe_rf = RFE(RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
             n_features_to_select=6, step=2).fit(X_train, y_train)
print("RF-RFE kept:", X.columns[rfe_rf.support_].tolist())
```

### 3.5 Lasso for feature selection

Lasso (Course 1) pushes the coefficients of unhelpful features to exactly zero, so fitting it *is* feature selection. `LassoCV` picks the penalty strength by cross-validation:

```python
from sklearn.linear_model import LassoCV

diabetes = load_diabetes(as_frame=True)
Xd, yd = diabetes.data, diabetes.target

lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(Xd, yd)
coefs = pd.Series(lasso[-1].coef_, index=Xd.columns)
print("Chosen alpha:", round(lasso[-1].alpha_, 3))
print(coefs.round(2))
print("Kept:", coefs[coefs != 0].index.tolist())
```

For classification, the equivalent is L1 logistic regression (Course 3, Chapter 3).

### 3.6 Combining selectors by voting

Each method has blind spots. A robust approach: run several and keep features that **most of them agree on**.

```python
from sklearn.ensemble import GradientBoostingClassifier

X_scaled_train = pd.DataFrame(StandardScaler().fit_transform(X_train), columns=X.columns)

lr_mask = RFE(LogisticRegression(max_iter=5000), n_features_to_select=8).fit(X_scaled_train, y_train).support_
rf_mask = RFE(RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
              n_features_to_select=8, step=2).fit(X_train, y_train).support_
gb_mask = RFE(GradientBoostingClassifier(random_state=0),
              n_features_to_select=8, step=2).fit(X_train, y_train).support_

votes = pd.Series(lr_mask.astype(int) + rf_mask.astype(int) + gb_mask.astype(int), index=X.columns)
print(votes[votes > 0].sort_values(ascending=False))

chosen = votes[votes >= 2].index.tolist()
print(f"Chosen by at least 2 of 3: {len(chosen)} features")

final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X_train[chosen], y_train)
print("Test accuracy:", round(final.score(X_test[chosen], y_test), 3))
```

Features chosen by all three methods are the ones you can be most confident about.

### 3.7 Selection inside cross-validation

Selecting features on all the data and *then* cross-validating leaks information: the selection already "saw" the validation rows. When you report CV scores, put the selector inside the pipeline so it's refitted on each training fold:

```python
honest = make_pipeline(StandardScaler(),
                       RFE(LogisticRegression(max_iter=5000), n_features_to_select=6),
                       LogisticRegression(max_iter=5000))
print("Honest CV accuracy, 6 features:", cross_val_score(honest, X_train, y_train, cv=skf).mean().round(3))
```

The pipeline has three steps: scale, select, model. On each fold, RFE picks its own 6 features from that fold's training rows only.

### Chapter 3 exercises

**Exercise 3.1 — RFE step size.** Run RFE with logistic regression to select 6 features using `step=1`, `step=3` and `step=0.2` (a fraction means "drop 20% of the remaining features each round"). Compare the chosen features and the time each takes. Do they agree?

**Exercise 3.2 — Leakage from selection.** Build a dataset with **no real signal**: 100 rows, 1,000 random features, and a random 0/1 target. (a) Select the 10 features most correlated with the target using all rows, then cross-validate a logistic regression on them. (b) Do the same selection inside a pipeline with `SelectKBest(f_classif, k=10)`. Compare the CV accuracies and explain the difference.

```python
from sklearn.feature_selection import SelectKBest, f_classif

rng = np.random.default_rng(1)
X_noise = rng.normal(size=(100, 1000))
y_noise = rng.integers(0, 2, 100)
# TODO: (a) select 10 best on ALL rows, then cross_val_score on those 10 columns
# TODO: (b) cross_val_score on a pipeline: SelectKBest(f_classif, k=10) -> LogisticRegression
```

**Exercise 3.3 — Lasso path.** For the diabetes data, fit a scaled Lasso for 50 alphas from `np.logspace(-2, 1.5, 50)` and record all coefficients. Plot each coefficient against alpha (log x-axis). In what order do features drop out as alpha grows?

### Chapter 3 quiz

1. How does RFE decide which feature to drop each round?
2. Why does RFE drop features gradually rather than keeping the top N from one fit?
3. What does `SelectFromModel(threshold="median")` keep?
4. Why should feature selection happen inside the pipeline when you cross-validate?
5. Why combine several selection methods by voting?

### Chapter 3 solutions

**Exercise 3.1**

```python
import time
for step in [1, 3, 0.2]:
    t0 = time.perf_counter()
    r = RFE(LogisticRegression(max_iter=5000), n_features_to_select=6, step=step).fit(X_scaled_train, y_train)
    print(f"step={step}: {time.perf_counter() - t0:.2f}s  {sorted(X.columns[r.support_].tolist())}")
```

*Why:* bigger steps finish in fewer rounds, so they're faster, and usually choose mostly the same features with one or two swaps. With many hundreds of features, a fractional step is the practical choice; finish with `step=1` near the end if you need precision.

**Exercise 3.2**

```python
from sklearn.feature_selection import SelectKBest, f_classif

rng = np.random.default_rng(1)
X_noise = rng.normal(size=(100, 1000))
y_noise = rng.integers(0, 2, 100)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

best10 = SelectKBest(f_classif, k=10).fit(X_noise, y_noise).get_support()
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_noise[:, best10], y_noise, cv=cv).mean()

pipe = make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression(max_iter=1000))
honest = cross_val_score(pipe, X_noise, y_noise, cv=cv).mean()

print(f"(a) select first, then CV: {leaky:.2f}")
print(f"(b) select inside CV:      {honest:.2f}")
```

*Why:* there's nothing to learn, so the honest answer is about 50%. Selecting on all rows finds 10 features that happen — by chance — to line up with the target in *every* row, including the ones later used for validation, so (a) reports a wildly optimistic score (often 70–80%+). Inside the pipeline, the selector only sees training rows, and the score drops to around chance (with only 100 rows, anything from about 0.4 to 0.6 is normal noise). With many features and few rows, this mistake can make a worthless model look excellent.

**Exercise 3.3**

```python
from sklearn.linear_model import Lasso

Xd_s = StandardScaler().fit_transform(Xd)
alphas = np.logspace(-2, 1.5, 50)
path = pd.DataFrame([Lasso(alpha=a).fit(Xd_s, yd).coef_ for a in alphas], index=alphas, columns=Xd.columns)

path.plot(logx=True, figsize=(9, 5))
plt.axhline(0, color="k", linewidth=0.6)
plt.xlabel("alpha (log scale)"); plt.ylabel("Coefficient")
plt.title("Lasso path — diabetes")
plt.show()

first_zero = {c: alphas[np.argmax(path[c].abs().values < 1e-9)] if (path[c].abs() < 1e-9).any() else np.inf
              for c in Xd.columns}
print(pd.Series(first_zero).sort_values().round(3))
```

*Why:* as alpha grows, weak features hit zero first (several by around alpha 1–2) while `bmi` and `s5` survive longest — the same story as Course 1. The order in which features drop out is a ranking of their usefulness *in combination* with the others.

**Quiz answers**

1. It fits the model and drops the feature(s) with the smallest absolute coefficient or lowest importance.
2. Importances change as features are removed — especially among correlated features — so refitting gives a better ranking.
3. Features whose importance is above the median importance — so about half of them.
4. Otherwise the selection sees the validation rows, which leaks information and inflates the CV score.
5. Each method has blind spots; features most methods agree on are the safest choices.

---

# Chapter 4 — Feature Extraction

### 4.1 Manual feature extraction

Sometimes domain knowledge tells you exactly how to combine features. If several columns measure the same thing, replace them with one:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

cancer = load_breast_cancer(as_frame=True)
X, y = cancer.data, cancer.target
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

size_cols = ["mean radius", "mean perimeter", "mean area"]
z = (X[size_cols] - X[size_cols].mean()) / X[size_cols].std()
X_manual = X.drop(columns=size_cols).copy()
X_manual["mean size"] = z.mean(axis=1)            # one "size" score from three columns

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
print("Original 30:", cross_val_score(pipe, X, y, cv=skf).mean().round(3))
print("Manual 28:  ", cross_val_score(pipe, X_manual, y, cv=skf).mean().round(3))
```

The three size columns are standardized first so each counts equally, then averaged. Manual extraction keeps meaning ("mean size") — but you have to know which features belong together.

### 4.2 PCA recap

**PCA** (Course 2, Chapter 3) does this automatically: it finds the directions of greatest variance, and each **principal component** is a weighted mix of all the features. Components are uncorrelated and ordered by how much variance they explain. Always scale first.

```python
X_s = StandardScaler().fit_transform(X)
pca = PCA().fit(X_s)
ratios = pca.explained_variance_ratio_

plt.bar(range(1, 31), ratios)
plt.plot(range(1, 31), np.cumsum(ratios), "ro-", markersize=3)
plt.xlabel("Component"); plt.ylabel("Share of variance")
plt.title("Explained variance — 30 breast-cancer features")
plt.show()
print("First 2:", ratios[:2].sum().round(3), " First 7:", ratios[:7].sum().round(3))
```

About 63% of the total variance is in the first two components and about 91% in the first seven — the 30 features are heavily redundant.

### 4.3 Understanding the components

Each component's **loadings** (`components_`) show how much each original feature contributes:

```python
loadings = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print(loadings["PC1"].sort_values(key=abs, ascending=False).head(6).round(3))
print(loadings["PC2"].sort_values(key=abs, ascending=False).head(6).round(3))
```

PC1 has roughly equal positive weights on almost everything — it's an overall "bigger and more irregular cells" score. PC2 contrasts size features with features like fractal dimension and smoothness — roughly "small but irregular" vs. "big but smooth".

Plot the data on the first two components:

```python
pc = pca.transform(X_s)[:, :2]
plt.scatter(pc[:, 0], pc[:, 1], c=y, cmap="coolwarm", s=10)
plt.xlabel("PC1 — overall size and irregularity"); plt.ylabel("PC2")
plt.title("Breast cancer in two principal components (red = benign)")
plt.show()
```

The diagnoses separate mostly along PC1 — which matches the loadings: bigger, more irregular cells mean malignant.

### 4.4 PCA in a model pipeline

```python
for n in [1, 2, 3, 5, 7, 10, 30]:
    p = make_pipeline(StandardScaler(), PCA(n_components=n), LogisticRegression(max_iter=5000))
    print(f"{n:>2} components: CV accuracy {cross_val_score(p, X, y, cv=skf).mean():.3f}")
```

A handful of components gets within a point of all 30 features. Because PCA is inside the pipeline, it's refitted on each training fold — no leakage.

### 4.5 How many components?

Three common approaches:

1. **Share of variance:** keep enough components for, say, 90% or 95% of the variance — pass a fraction: `PCA(n_components=0.95)`.
2. **The elbow:** where the explained-variance bars drop off.
3. **Model performance:** treat `n_components` as a hyperparameter and tune it with cross-validation — the best choice when the goal is prediction.

```python
from sklearn.model_selection import GridSearchCV

grid = GridSearchCV(make_pipeline(StandardScaler(), PCA(), LogisticRegression(max_iter=5000)),
                    {"pca__n_components": [2, 3, 5, 7, 10, 15, 20]}, cv=skf).fit(X, y)
print("Best:", grid.best_params_, " CV accuracy:", round(grid.best_score_, 3))

p95 = PCA(n_components=0.95).fit(X_s)
print("Components for 95% variance:", p95.n_components_)
```

### 4.6 PCA for image compression

Each 8×8 digit image is 64 numbers. PCA can store it in far fewer, then rebuild an approximation with `inverse_transform`:

```python
digits = load_digits()
Xdig = digits.data

fig, axes = plt.subplots(4, 8, figsize=(10, 5.5))
for row, n in enumerate([64, 20, 10, 4]):
    pca_n = PCA(n_components=n).fit(Xdig)
    rebuilt = pca_n.inverse_transform(pca_n.transform(Xdig[:8]))
    kept = pca_n.explained_variance_ratio_.sum()
    for col in range(8):
        axes[row, col].imshow(rebuilt[col].reshape(8, 8), cmap="gray_r")
        axes[row, col].axis("off")
    axes[row, 0].set_title(f"{n} comps ({kept:.0%})", fontsize=8, loc="left")
plt.suptitle("Digits rebuilt from PCA components")
plt.show()
```

With 20 components (less than a third of the 64 pixels) the digits look almost unchanged; with 10 they're blurry but readable; with 4 they're barely recognizable. Here PCA is fitted without scaling, because all pixels already share the same 0–16 scale — and scaling would give rarely used border pixels as much weight as the center.

The same idea compresses larger images, removes noise (small components often hold mostly noise), and speeds up models trained on images.

### Chapter 4 exercises

**Exercise 4.1 — Manual vs. PCA.** For each of the three groups of size features (`mean`, `error` and `worst` radius/perimeter/area), replace the three columns with one averaged standardized score, as in 4.1. That's 30 → 24 features. Compare CV accuracy with (a) all 30 features and (b) PCA with 24 components. Which is more explainable?

**Exercise 4.2 — Reconstruction error.** For the digits, compute the mean squared reconstruction error (`np.mean((X - rebuilt) ** 2)`) for 1 to 64 components and plot it. Mark the components needed for 90% and 95% of variance.

```python
errors = []
for n in range(1, 65):
    p = PCA(n_components=n).fit(Xdig)
    rebuilt = ___   # TODO: transform then inverse_transform all of Xdig
    errors.append(np.mean((Xdig - rebuilt) ** 2))
# TODO: plot
```

**Exercise 4.3 — Denoising.** Add random noise to the digits (`Xdig + rng.normal(0, 4, Xdig.shape)`), fit PCA keeping 50% of the variance on the noisy data, and rebuild. Show 8 originals, 8 noisy and 8 denoised side by side. Why does keeping fewer components remove noise?

### Chapter 4 quiz

1. Give one advantage of manual feature extraction over PCA.
2. What do the loadings of a principal component tell you?
3. Why should PCA be inside the pipeline when cross-validating?
4. Name three ways to choose the number of components.
5. Why didn't we scale the digit pixels before PCA?

### Chapter 4 solutions

**Exercise 4.1**

```python
X_m = X.copy()
for group in ["mean", "error", "worst"]:
    cols = [f"{group} radius", f"{group} perimeter", f"{group} area"] if group != "error" \
        else ["radius error", "perimeter error", "area error"]
    zz = (X_m[cols] - X_m[cols].mean()) / X_m[cols].std()
    X_m = X_m.drop(columns=cols)
    X_m[f"{group} size"] = zz.mean(axis=1)

print("Features:", X_m.shape[1])
print("All 30:    ", cross_val_score(pipe, X, y, cv=skf).mean().round(3))
print("Manual 24: ", cross_val_score(pipe, X_m, y, cv=skf).mean().round(3))
pca24 = make_pipeline(StandardScaler(), PCA(n_components=24), LogisticRegression(max_iter=5000))
print("PCA 24:    ", cross_val_score(pca24, X, y, cv=skf).mean().round(3))
```

*Why:* scikit-learn names the error columns "radius error" rather than "error radius", hence the special case. All three score about the same. The manual version is clearly more explainable: every feature still means something ("worst size"), whereas each of the 24 PCA components mixes all 30 originals.

**Exercise 4.2**

```python
errors = []
for n in range(1, 65):
    p = PCA(n_components=n).fit(Xdig)
    rebuilt = p.inverse_transform(p.transform(Xdig))
    errors.append(np.mean((Xdig - rebuilt) ** 2))

cum = np.cumsum(PCA().fit(Xdig).explained_variance_ratio_)
n90, n95 = np.argmax(cum >= 0.90) + 1, np.argmax(cum >= 0.95) + 1
plt.plot(range(1, 65), errors)
plt.axvline(n90, linestyle="--", color="grey", label=f"90% variance ({n90})")
plt.axvline(n95, linestyle=":", color="grey", label=f"95% variance ({n95})")
plt.xlabel("Components"); plt.ylabel("Mean squared reconstruction error"); plt.legend()
plt.show()
```

*Why:* reconstruction error falls fast for the first ~10 components and then flattens — the same story as explained variance, seen from the other side. In fact, for PCA the reconstruction error is directly proportional to the variance left out (the sum of the dropped components' variances).

**Exercise 4.3**

```python
rng = np.random.default_rng(0)
noisy = Xdig + rng.normal(0, 4, Xdig.shape)
p = PCA(n_components=0.5).fit(noisy)
denoised = p.inverse_transform(p.transform(noisy))
print("Components kept:", p.n_components_)

fig, axes = plt.subplots(3, 8, figsize=(10, 4))
for col in range(8):
    for row, data in enumerate([Xdig, noisy, denoised]):
        axes[row, col].imshow(data[col].reshape(8, 8), cmap="gray_r")
        axes[row, col].axis("off")
plt.show()
```

*Why:* the real structure of digits (strokes) lives in a few high-variance directions; random noise is spread thinly across all 64 directions. Keeping only the top components keeps most of the structure and throws away most of the noise.

**Quiz answers**

1. The new feature keeps a clear meaning (e.g. "size"), which makes the model easier to explain.
2. How much each original feature contributes to the component, and in which direction.
3. So it's refitted on each training fold and never sees the validation rows — no leakage.
4. A share of explained variance, the elbow of the variance plot, and tuning it as a hyperparameter with CV.
5. All pixels share the same 0–16 scale; scaling would inflate rarely used border pixels to equal importance.

---

# Course project — Sensor Compression Study

### The brief

A wearables company records hundreds of features from phone sensors to recognize what a person is doing (walking, sitting, climbing stairs…). Computing and sending every feature drains the battery. They want to know: **how few features can we keep without losing much accuracy — and is it better to select features or compress them?**

### Data

**UCI Human Activity Recognition Using Smartphones** — 30 volunteers wearing a waist-mounted phone; 10,299 windows of accelerometer and gyroscope readings, summarized as **561 features**, labeled with one of six activities. It comes already split into train (21 volunteers) and test (9 volunteers) — keep that split, because it tests on *new people*.

### Steps

1. **Repo and README** (`sensor-feature-compression`), problem statement first.
2. **Explore.** Class balance; check for constant or duplicate columns (there are some duplicated names in this dataset — handle them).
3. **Baseline.** Scaled logistic regression and a random forest on all 561 features; test accuracy and macro F1.
4. **Filters.** Variance threshold and correlation filter (try 0.95 and 0.9). Features kept vs. accuracy.
5. **Model-based selection.** RFE (with a fractional step), `SelectFromModel` with a random forest, and L1 logistic regression. Report the features kept and accuracy for each.
6. **Voting.** Keep features chosen by at least two methods.
7. **PCA.** Accuracy against number of components (5, 10, 20, 50, 100, 200).
8. **The big chart.** One plot: test accuracy against number of features (or components) for every method. This is the main deliverable.
9. **Recommendation.** At 95% of baseline accuracy, which approach needs the fewest inputs? Remember that PCA still needs *all 561* features computed on the phone — only selection saves battery.
10. **README** for the product team: the chart, the recommended feature set, and the trade-off in plain words.

### What "done" looks like

| Area | Done when… |
|---|---|
| Split | Original train/test split by person kept |
| Leakage | All selection and PCA done inside pipelines or on training data only |
| Coverage | Filters, three model-based selectors, voting and PCA all compared |
| Main chart | Accuracy vs. features for every method on one plot |
| Recommendation | Accounts for the fact that PCA doesn't reduce what must be measured |
| README | Written for a product team, not data scientists |

### Stretch goals

- Report per-activity recall: which activities suffer most when features are dropped?
- Use `GroupKFold` with volunteer IDs (in `subject_train.txt`) for cross-validation, so validation is always on unseen people.
- Time the prediction step for each feature set to estimate the on-device speed-up.

---

# Cheat sheet

```python
# Filters
df.nunique(); df.isna().mean()
from sklearn.feature_selection import VarianceThreshold
VarianceThreshold(threshold=0.03).fit(df / df.mean()).get_support()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))

# Model-based
from sklearn.feature_selection import RFE, RFECV, SelectFromModel, SelectKBest, f_classif
RFE(LogisticRegression(max_iter=5000), n_features_to_select=6, step=1)
RFECV(estimator, step=1, cv=cv)
SelectFromModel(RandomForestClassifier(), threshold="mean")
LassoCV(cv=5)                               # zero coefficients = dropped features

# Extraction
PCA(n_components=0.95)                      # keep 95% of variance
pca.components_; pca.explained_variance_ratio_; pca.inverse_transform(Z)

# Always: selection/extraction inside the pipeline when cross-validating
make_pipeline(StandardScaler(), RFE(...), LogisticRegression())
```

| Situation | Reach for |
|---|---|
| Obvious junk columns | `nunique`, missing share, duplicates check |
| Groups of near-duplicate features | Correlation filter, or a manual combined feature |
| Want the best small set for a model | RFE / RFECV, or voting across selectors |
| Linear model with many features | Lasso / L1 logistic regression |
| Maximum compression, explanation not needed | PCA |
| Need to stop *collecting* some inputs | Selection — extraction still needs every input |

# Glossary

- **Dimension:** a feature.
- **Curse of dimensionality:** data gets sparse and distances lose meaning as dimensions grow, so models need more data.
- **Feature selection / extraction:** keep a subset of features / build new features from combinations.
- **Variance threshold:** dropping features whose (relative) variance is too low.
- **Correlation matrix:** pairwise correlations between all features.
- **RFE / RFECV:** repeatedly drop the least important feature / do so inside cross-validation to choose how many to keep.
- **`SelectFromModel`:** keep features whose importance or coefficient is above a threshold.
- **Lasso / L1:** regularization that sets some coefficients exactly to zero.
- **Principal component / loading:** a direction of maximum variance / an original feature's weight in that direction.
- **Explained variance ratio:** the share of total variance a component captures.
- **Reconstruction (`inverse_transform`):** rebuilding the original features from the kept components.

**Next:** Course 8 — Preprocessing for Machine Learning in Python.
