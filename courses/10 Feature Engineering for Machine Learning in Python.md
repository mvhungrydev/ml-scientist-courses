# Course 10 — Feature Engineering for Machine Learning in Python

*Part 2: Data preparation, features and validation · My version of DataCamp's "Feature Engineering for Machine Learning in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1, plus Course 8 for pipelines and custom transformers |
| You'll use | pandas, scikit-learn, NumPy, matplotlib, seaborn |
| You'll finish with | An Airbnb price model where most of the gain comes from features, in its own Git repo |

---

## How to use this course

Same structure as before. Course 8 was about building preprocessing **pipelines**. This course is about the **craft** of making good features: which encoding to choose, how to treat messy and missing values, how to make numbers behave, and how to turn text into features. Many techniques are shown first in pandas (to see exactly what happens), then in their pipeline-safe scikit-learn form.

> A model can only learn from what its features express. On real projects, better features usually beat a better algorithm.

### Datasets

- **Auto MPG** (`seaborn.load_dataset("mpg")`) and **Titanic** — categorical and numeric features.
- **Diamonds** — skewed numeric features.
- A small set of product reviews written in the course — text features.

### Learning goals

By the end of this course you can:

- Encode categories with **one-hot** and **dummy** encoding, group **rare** categories, and **binarize** and **bin** numbers.
- Diagnose **why** values are missing and choose between **deletion**, **constant fills**, **statistical** and **model-based imputation**.
- Clean stray characters with **method chaining**.
- Reshape distributions with **log**, **power** and **quantile** transforms; remove **outliers**; and apply every transformation consistently to new data.
- Turn text into features: **cleaning**, **counts**, **tf-idf**, **n-grams**, and limits on vocabulary size.

---

# Chapter 1 — Creating Features

### 1.1 Why generate features?

Raw columns are rarely in the best form for a model:

- A model can't use text categories directly.
- A number may matter only above a threshold ("any previous claims?" vs. the exact count).
- A relationship may be clearer in groups ("age band") than as a raw number.
- Two columns may matter only in combination (price **per** square foot).

Feature engineering creates those forms. Start by knowing your data:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

mpg = sns.load_dataset("mpg")
print(mpg.dtypes)
print(mpg.select_dtypes(include="number").columns.tolist())
print(mpg.select_dtypes(exclude="number").columns.tolist())
```

`select_dtypes` splits columns by type — the first step in deciding how to treat each. Watch for numbers that are really categories: `cylinders` (3, 4, 5, 6, 8) and `model_year` (70–82) are stored as numbers, but you might treat them either way.

### 1.2 One-hot encoding vs. dummy encoding

Both turn a category into 0/1 columns:

- **One-hot:** one column per level (k columns for k levels).
- **Dummy:** one column per level **except one** (k − 1 columns). The dropped level becomes the "reference" that the others are compared with.

```python
one_hot = pd.get_dummies(mpg["origin"], prefix="origin", dtype=int)
dummy = pd.get_dummies(mpg["origin"], prefix="origin", drop_first=True, dtype=int)
print(one_hot.head(3))
print(dummy.head(3))
```

Which to use?

- **Linear models without regularization:** dummy encoding. With one-hot, the columns always sum to 1, which duplicates the intercept and makes coefficients unstable (the "dummy variable trap").
- **Regularized linear models and trees:** one-hot is fine and easier to read — every level gets its own column.
- With dummy encoding, each coefficient means "difference compared with the reference level", so choose a sensible reference (usually the most common level).

### 1.3 Rare categories

Levels that appear only a handful of times add columns but almost no reliable information. Group them:

```python
names = mpg["name"].str.split().str[0]            # the manufacturer: first word of the name
counts = names.value_counts()
print(counts.tail(8))

rare = counts[counts < 10].index
mpg["make"] = names.where(~names.isin(rare), "other")
print(mpg["make"].value_counts())
```

`where(condition, other)` keeps values where the condition is true and uses `"other"` elsewhere. In a pipeline, `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")` does the same thing — and learns the rare list from training data only.

Notice also "chevy" vs. "chevrolet", "vw" vs. "volkswagen" vs. "vokswagen": real data needs spelling clean-up before rare-grouping, or one maker gets split across several levels.

### 1.4 Binarizing

Sometimes *whether* something happened matters more than *how much*:

```python
titanic = sns.load_dataset("titanic")
titanic["has_siblings_spouse"] = (titanic["sibsp"] > 0).astype(int)
titanic["has_parents_children"] = (titanic["parch"] > 0).astype(int)
print(titanic.groupby("has_parents_children")["survived"].mean().round(3))
```

Binarizing throws away detail on purpose. It helps when the effect really is "any vs. none", and it makes models simpler and more robust to a few extreme counts.

### 1.5 Binning

**Binning** turns a number into ranges:

```python
titanic["age_band"] = pd.cut(titanic["age"], bins=[0, 12, 18, 35, 60, 100],
                             labels=["child", "teen", "young adult", "adult", "senior"])
print(titanic.groupby("age_band", observed=True)["survived"].agg(["mean", "size"]).round(3))

titanic["fare_quartile"] = pd.qcut(titanic["fare"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
print(titanic["fare_quartile"].value_counts().sort_index())
```

- `pd.cut` uses **fixed** edges you choose (meaningful cut-offs like ages).
- `pd.qcut` uses **quantiles**, so each bin holds about the same number of rows.
- `observed=True` tells `groupby` to show only bins that actually occur.

When to bin:

- The relationship has **steps** or thresholds (pricing tiers, age limits).
- You want a linear model to capture a **non-linear** shape: one coefficient per bin instead of one straight line.
- You want robustness: a bin isn't affected by how extreme an outlier is.

When not to: binning throws information away, and trees find their own cut points anyway.

In a pipeline, `KBinsDiscretizer(n_bins=4, strategy="quantile")` learns bin edges from training data.

### Chapter 1 exercises

**Exercise 1.1 — Dummy trap.** Fit an unregularized `LinearRegression` on MPG predicting `mpg` from `weight` plus (a) one-hot encoded `origin` and (b) dummy-encoded `origin`. Print the coefficients and intercept of each. Then compute `one_hot.sum(axis=1).unique()` and explain the dummy variable trap in your own words.

**Exercise 1.2 — Clean before grouping.** Standardize the manufacturer names in MPG: lower case, and map these spelling variants to one name — `chevy`/`chevroelt` → `chevrolet`, `vw`/`vokswagen` → `volkswagen`, `toyouta` → `toyota`, `maxda` → `mazda`, `mercedes-benz` → `mercedes`. Then group makes with fewer than 10 cars into "other". How many levels did cleaning save?

```python
fixes = {"chevy": "chevrolet", "chevroelt": "chevrolet", "vw": "volkswagen", "vokswagen": "volkswagen",
         "toyouta": "toyota", "maxda": "mazda", "mercedes-benz": "mercedes"}
makes = mpg["name"].str.split().str[0].str.lower()
# TODO: replace with the fixes, then group rare makes into "other"
```

**Exercise 1.3 — Does binning help a linear model?** Predict `mpg` from `horsepower` with linear regression using (a) raw horsepower, (b) horsepower in 6 quantile bins (one-hot), (c) both. Compare 5-fold CV R². Plot the predictions of (a) and (b) against horsepower.

> Hint: drop rows where horsepower is missing first. Use `KBinsDiscretizer(n_bins=6, encode="onehot-dense", strategy="quantile")` in a pipeline.

### Chapter 1 quiz

1. What's the difference between one-hot and dummy encoding?
2. When does the dummy variable trap matter?
3. Why group rare categories, and what should you do first?
4. What's the difference between `pd.cut` and `pd.qcut`?
5. Give one reason to bin a number and one reason not to.

### Chapter 1 solutions

**Exercise 1.1**

```python
from sklearn.linear_model import LinearRegression

for name, enc in [("one-hot", one_hot), ("dummy", dummy)]:
    Xo = pd.concat([mpg[["weight"]], enc], axis=1)
    m = LinearRegression().fit(Xo, mpg["mpg"])
    print(f"{name}: intercept {m.intercept_:.2f}, coefs {dict(zip(Xo.columns, m.coef_.round(3)))}")
print("One-hot rows sum to:", one_hot.sum(axis=1).unique())
```

*Why:* one-hot columns always sum to 1 — exactly the same as the intercept's implicit column of ones. So there are infinitely many equally good solutions (add 5 to every origin coefficient and subtract 5 from the intercept), and the coefficients you get are arbitrary. Predictions are the same either way, but the coefficients can't be interpreted. Dummy encoding removes the duplicate: each coefficient is then "compared with the reference origin".

**Exercise 1.2**

```python
fixes = {"chevy": "chevrolet", "chevroelt": "chevrolet", "vw": "volkswagen", "vokswagen": "volkswagen",
         "toyouta": "toyota", "maxda": "mazda", "mercedes-benz": "mercedes"}
makes = mpg["name"].str.split().str[0].str.lower()
cleaned = makes.replace(fixes)
print("Levels before:", makes.nunique(), " after cleaning:", cleaned.nunique())

c = cleaned.value_counts()
grouped = cleaned.where(cleaned.map(c) >= 10, "other")
print("After grouping rare makes:", grouped.nunique())
print(grouped.value_counts())
```

*Why:* `cleaned.map(c)` looks up each row's make count, which avoids building a separate list of rare makes. Cleaning removes several duplicate levels, and it also moves rows *into* makes that then clear the "rare" bar — Chevrolet, for example, gains several cars. Clean first, group second.

**Exercise 1.3**

```python
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, KFold

d = mpg.dropna(subset=["horsepower"])
Xh, yh = d[["horsepower"]], d["mpg"]
kf = KFold(n_splits=5, shuffle=True, random_state=0)
bins = KBinsDiscretizer(n_bins=6, encode="onehot-dense", strategy="quantile")

models = {
    "raw": make_pipeline(LinearRegression()),
    "bins": make_pipeline(bins, LinearRegression()),
    "both": make_pipeline(ColumnTransformer([("raw", "passthrough", ["horsepower"]),
                                             ("bins", bins, ["horsepower"])]), LinearRegression()),
}
for name, m in models.items():
    print(f"{name:>4}: CV R² {cross_val_score(m, Xh, yh, cv=kf).mean():.3f}")

grid = pd.DataFrame({"horsepower": np.linspace(Xh.min().iloc[0], Xh.max().iloc[0], 200)})
plt.scatter(Xh, yh, s=8, alpha=0.4)
for name in ["raw", "bins"]:
    plt.plot(grid, models[name].fit(Xh, yh).predict(grid), label=name)
plt.xlabel("horsepower"); plt.ylabel("mpg"); plt.legend(); plt.show()
```

*Why:* mpg falls steeply at low horsepower and then levels off — a curve. A straight line can't follow it; six bins give a staircase that follows the curve much better, so R² improves. "Both" lets the line add a slope inside the steps. `"passthrough"` in a `ColumnTransformer` sends a column through unchanged.

**Quiz answers**

1. One-hot makes one column per level; dummy drops one level as the reference.
2. In unregularized linear models with an intercept: the columns sum to 1, duplicating the intercept and making coefficients arbitrary.
3. Rare levels add columns with little reliable information. First fix spelling variants, so a level isn't split across several names.
4. `cut` uses fixed edges you choose; `qcut` uses quantiles so bins hold equal numbers of rows.
5. For: capture thresholds, or let a linear model follow a curve, or add robustness to outliers. Against: it throws detail away, and trees find their own cut points.

---

# Chapter 2 — Dealing with Messy Data

### 2.1 Why values are missing

Before filling anything, ask **why** values are missing. Statisticians use three categories:

- **Missing completely at random:** a sensor randomly drops readings. Filling or deleting is safe.
- **Missing at random (given other columns):** older passenger records lack ages more often, but within a class, missingness is random. Use the related columns to fill.
- **Missing not at random:** people with high incomes skip the income question. The missingness depends on the value itself — the fact that it's missing is information. Keep a flag.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

titanic = sns.load_dataset("titanic")
print(titanic.isna().sum()[titanic.isna().sum() > 0])
print(titanic.groupby("pclass")["age"].apply(lambda s: s.isna().mean()).round(3))
```

Ages are missing far more often in third class — not completely at random.

### 2.2 How sparse is the data?

Look at which values go missing **together**:

```python
cols = ["age", "deck", "embarked", "embark_town"]
pattern = titanic[cols].isna()
print(pattern.value_counts().head())

sns.heatmap(pattern.iloc[:80], cbar=False, cmap="Greys")
plt.title("Missing values (black) in the first 80 rows"); plt.show()
```

`value_counts()` on the True/False table lists missingness **patterns** and how often each occurs. `embarked` and `embark_town` are always missing together — the same information — while `deck` is missing for most rows.

### 2.3 Listwise deletion

Dropping every row with any missing value is called **listwise deletion**:

```python
complete = titanic.dropna()
print(f"{len(complete)} of {len(titanic)} rows survive dropna() on all columns")

fewer = titanic.dropna(subset=["age", "embarked"])
print(f"{len(fewer)} rows survive dropping only on age and embarked")
```

Dropping on every column keeps fewer than a quarter of the rows (mostly because of `deck`), and it biases the data toward first-class passengers, whose records are more complete. Delete rows only when few are affected and missingness looks random — and say so in your write-up.

### 2.4 Replacing with constants and statistics

```python
filled = titanic.copy()
filled["deck"] = filled["deck"].cat.add_categories("Unknown").fillna("Unknown")
filled["embarked"] = filled["embarked"].fillna(filled["embarked"].mode()[0])
filled["age_missing"] = filled["age"].isna().astype(int)
filled["age"] = filled["age"].fillna(filled.groupby(["pclass", "sex"])["age"].transform("median"))
print(filled[["deck", "embarked", "age"]].isna().sum())
```

- A **constant** ("Unknown") keeps missingness visible as its own category — good for text categories. `deck` is a pandas `category` column, so the new level must be added first.
- The **mode** (most common value) is reasonable for a category with only a couple of gaps.
- **Group medians** use related columns: a third-class man's missing age is filled with the median for third-class men, which is more accurate than the overall median.
- The **missing flag** keeps the information that the value was originally absent.

In a pipeline, use `SimpleImputer` (constant, mean, median, most frequent) with `add_indicator=True`.

### 2.5 Model-based imputation

Fill a missing value by **predicting** it from the other columns. scikit-learn has two tools:

- `KNNImputer`: uses the average of the k most similar rows.
- `IterativeImputer`: models each column with missing values as a function of the others, in rounds.

```python
from sklearn.experimental import enable_iterative_imputer   # noqa: F401  (switches the feature on)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

num = titanic[["age", "fare", "pclass", "sibsp", "parch"]]
rng = np.random.default_rng(0)

# Hide 20% of the known ages and see which method recovers them best.
known = num["age"].notna().to_numpy()
hide = known & (rng.random(len(num)) < 0.2)
test_frame = num.copy()
test_frame.loc[hide, "age"] = np.nan

for name, imp in [("median", SimpleImputer(strategy="median")),
                  ("KNN", KNNImputer(n_neighbors=10)),
                  ("iterative", IterativeImputer(random_state=0))]:
    guessed = imp.fit_transform(test_frame)[:, 0]
    err = np.sqrt(np.mean((guessed[hide] - num.loc[hide, "age"]) ** 2))
    print(f"{name:>9}: RMSE on hidden ages {err:.2f} years")
```

The importing line is required because `IterativeImputer` is still marked experimental. Note `KNNImputer` uses distances, so in real use scale the columns first.

Model-based methods usually beat a single median — but they're slower, harder to explain, and can produce over-confident values. Whatever you use, the **missing flag** is often worth as much as the fill.

### 2.6 Stray characters and method chaining

Text columns that should be numbers often contain currency signs, commas, units or typos:

```python
raw = pd.DataFrame({
    "salary": ["$85,000", "92000", "$101,500 ", "n/a", "€70,000", "120k"],
    "years_coding": ["5", "10+", "less than 1", "3", "  7", "12"],
})
print(raw.dtypes)
```

**Method chaining** writes several cleaning steps as one readable sequence, each on its own line:

```python
clean = (
    raw.assign(
        salary_is_euro=lambda d: d["salary"].str.contains("€"),
        salary=lambda d: (d["salary"]
                          .str.strip()
                          .str.replace(r"[$,]", "", regex=True)
                          .str.replace(r"^(\d+)k$", r"\g<1>000", regex=True)
                          .pipe(pd.to_numeric, errors="coerce")),
        years_coding=lambda d: (d["years_coding"]
                                .str.strip()
                                .replace({"10+": "10", "less than 1": "0.5"})
                                .astype(float)),
    )
)
print(clean)
print(clean.dtypes)
```

- `assign` creates or replaces columns; `lambda d:` receives the DataFrame at that point in the chain.
- `[$,]` matches any dollar sign or comma; `^(\d+)k$` matches a number ending in "k", and `\g<1>000` puts the number back with three zeros.
- `.pipe(func, ...)` lets you insert any function into the chain.
- The euro row can't be converted yet: `[$,]` doesn't remove the € sign, so `to_numeric` turns it into `NaN`. The `salary_is_euro` flag records which row it was, so it can be converted properly (exercise 2.3) instead of silently mixing currencies.

Chained code reads top to bottom like a recipe, and it doesn't leave half-cleaned intermediate variables lying around.

### Chapter 2 exercises

**Exercise 2.1 — Compare imputation by model quality.** Predict Titanic survival with a random forest using `pclass`, `sex` (as 0/1), `age`, `sibsp`, `parch`, `fare`. Compare 5-fold CV AUC when age is filled with (a) the overall median, (b) the median by class and sex, (c) `IterativeImputer`, (d) the overall median **plus** a missing flag. Do the fill methods matter much?

> Hint: (b) uses group statistics — compute them inside each training fold to be strict, or accept a tiny leak for this exercise and note it.

**Exercise 2.2 — Missingness as a feature.** For each column with missing values in Titanic, compare the survival rate of rows where it's missing versus present. Which missingness flags look informative?

**Exercise 2.3 — Chain a full clean.** Extend the method chain in 2.6: strip the € sign too, convert euro salaries to dollars at 1.08, and add a `seniority` column: `"junior"` for under 3 years, `"mid"` for 3 up to (not including) 8, `"senior"` for 8 or more (use `pd.cut`).

### Chapter 2 quiz

1. What are the three types of missingness?
2. Why can listwise deletion bias your data?
3. Why fill ages with the median for class and sex rather than the overall median?
4. What does `IterativeImputer` do?
5. Why is method chaining easier to maintain than many separate cleaning lines?

### Chapter 2 solutions

**Exercise 2.1**

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

base = titanic[["pclass", "sibsp", "parch", "fare", "age"]].copy()
base["sex"] = (titanic["sex"] == "male").astype(int)
y = titanic["survived"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1)

variants = {}
v = base.copy(); v["age"] = v["age"].fillna(v["age"].median()); variants["(a) median"] = v
v = base.copy(); v["age"] = v["age"].fillna(v.groupby(["pclass", "sex"])["age"].transform("median"))
variants["(b) group median"] = v
v = base.copy(); v[:] = IterativeImputer(random_state=0).fit_transform(v); variants["(c) iterative"] = v
v = base.copy(); v["age_missing"] = v["age"].isna().astype(int); v["age"] = v["age"].fillna(v["age"].median())
variants["(d) median + flag"] = v

for name, Xv in variants.items():
    print(f"{name:>18}: CV AUC {cross_val_score(rf, Xv, y, cv=skf, scoring='roc_auc').mean():.3f}")
```

*Why:* the differences are small — typically within the CV spread. Trees are fairly forgiving of how missing values are filled, and age is only one of several useful features. The habit to take away: **measure** the effect of a cleaning choice on the model instead of assuming the fanciest method wins.

**Exercise 2.2**

```python
for col in titanic.columns[titanic.isna().any()]:
    rates = titanic.groupby(titanic[col].isna())["survived"].mean()
    print(f"{col:>12}: present {rates.get(False, np.nan):.3f}   missing {rates.get(True, np.nan):.3f}")
```

*Why:* `deck` and `age` missingness are strongly linked to lower survival — both mostly reflect third-class passengers, whose records were less complete. Those flags are informative. `embarked` is missing for only two passengers, so its rate means nothing.

**Exercise 2.3**

```python
clean2 = (
    raw.assign(
        salary_is_euro=lambda d: d["salary"].str.contains("€"),
        salary=lambda d: (d["salary"].str.strip()
                          .str.replace(r"[$,€]", "", regex=True)
                          .str.replace(r"^(\d+)k$", r"\g<1>000", regex=True)
                          .pipe(pd.to_numeric, errors="coerce")),
        years_coding=lambda d: (d["years_coding"].str.strip()
                                .replace({"10+": "10", "less than 1": "0.5"}).astype(float)),
    )
    .assign(
        salary=lambda d: d["salary"].where(~d["salary_is_euro"], d["salary"] * 1.08),
        seniority=lambda d: pd.cut(d["years_coding"], bins=[-1, 3, 8, 100],
                                   labels=["junior", "mid", "senior"], right=False),
    )
)
print(clean2)
```

*Why:* a second `assign` is needed because the currency conversion depends on the numeric salary created in the first. With `right=False`, bins include their left edge and exclude their right edge, so exactly 3 years counts as "mid" and exactly 8 as "senior". Edge rules like this belong in your documentation.

**Quiz answers**

1. Missing completely at random, missing at random (given other columns), missing not at random.
2. If missingness relates to other characteristics, the remaining rows are no longer representative (e.g. mostly first-class passengers).
3. Age differs by class and sex, so the group median is a closer guess for that passenger.
4. It predicts each column with missing values from the other columns, repeating in rounds.
5. Steps read top to bottom in one place, with no half-cleaned intermediate variables to keep track of.

---

# Chapter 3 — Conforming to Statistical Assumptions

### 3.1 Distributions and why they matter

Many models work best when features are roughly symmetric and on similar scales: linear models, KNN, SVMs, neural networks and anything using distances or regularization. Trees don't care. Look before you transform:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

diamonds = sns.load_dataset("diamonds")
num = diamonds[["carat", "depth", "table", "price", "x"]]
num.hist(bins=50, figsize=(12, 6), layout=(2, 3))
plt.tight_layout(); plt.show()
print(num.skew().round(2))
```

`price` and `carat` are strongly right-skewed; `depth` is roughly symmetric. A **box plot** adds a view of outliers:

```python
diamonds[["depth", "table"]].plot(kind="box", subplots=True, layout=(1, 2), figsize=(9, 3.5))
plt.show()
```

### 3.2 When transformation isn't needed

Don't transform out of habit:

- **Tree models** split on order, so any order-preserving transform (log, scaling) changes nothing.
- A feature that's skewed but **meaningful as is** (like counts) may work fine in a regularized model after scaling.
- Transforming the **target** changes what the model optimizes (Course 5's log-price example) — a deliberate choice, not a default.

### 3.3 Scaling: normalization and standardization

Two terms you'll see used loosely:

- **Normalization (min-max scaling)** squeezes values into 0–1: (x − min) / (max − min).
- **Standardization** centers to mean 0, standard deviation 1: (x − mean) / std.

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler

scaled = pd.DataFrame({
    "minmax": MinMaxScaler().fit_transform(diamonds[["carat"]]).ravel(),
    "standard": StandardScaler().fit_transform(diamonds[["carat"]]).ravel(),
})
print(scaled.describe().round(2))
```

Use normalization when a bounded range matters (image pixels, some neural networks) and the data has no extreme outliers. Use standardization as the general default. **Neither changes the shape** of the distribution: a skewed feature stays exactly as skewed.

### 3.4 Changing the shape: log, power and quantile transforms

To actually reduce skew:

```python
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

price = diamonds[["price"]]
versions = {
    "raw": price.to_numpy().ravel(),
    "log": np.log(price).to_numpy().ravel(),
    "Box-Cox": PowerTransformer(method="box-cox").fit_transform(price).ravel(),
    "quantile (normal)": QuantileTransformer(output_distribution="normal", random_state=0)
                         .fit_transform(price).ravel(),
}
fig, axes = plt.subplots(1, 4, figsize=(17, 3.2))
for ax, (name, v) in zip(axes, versions.items()):
    ax.hist(v, bins=60); ax.set_title(f"{name}\nskew {pd.Series(v).skew():.2f}")
plt.show()
```

- **Log:** simple and interpretable; needs positive values (or `log1p` for zeros).
- **Box-Cox / Yeo-Johnson** (`PowerTransformer`): finds the power transform that makes the data most bell-shaped. Box-Cox needs strictly positive values; Yeo-Johnson (the default) also handles zero and negative values. It standardizes the output too.
- **Quantile transform:** maps values to their rank, then onto a chosen distribution. It forces any shape into a perfect bell (or uniform) curve and is robust to outliers — but it bends distances in non-linear ways and needs plenty of data.

### 3.5 Removing outliers

Two common rules:

```python
x = diamonds["table"]

# Percentage-based: drop the most extreme 1% at each end
low, high = x.quantile([0.01, 0.99])
pct_mask = x.between(low, high)

# Statistical: drop values more than 3 standard deviations from the mean
z = (x - x.mean()) / x.std()
std_mask = z.abs() <= 3

print(f"Percentile rule keeps {pct_mask.mean():.1%}; 3-std rule keeps {std_mask.mean():.1%}")
```

- The percentile rule always removes a fixed share, even from perfectly clean data.
- The standard-deviation rule assumes a roughly bell-shaped distribution, and the outliers themselves inflate the standard deviation they're measured against.

Alternatives to deleting: **capping** (clip values at the cut-offs, so the row survives), or a robust method (a log transform, `RobustScaler`, a tree model). Delete only values you believe are **errors**; real extreme values are often the most important ones.

```python
capped = x.clip(lower=low, upper=high)
print("Max before:", x.max(), " after capping:", capped.max())
```

Diamonds also has impossible values — some stones have a width, length or depth of 0 mm. Those are errors; impossibility is the best reason to remove a value.

```python
print("Diamonds with a zero dimension:", (diamonds[["x", "y", "z"]] == 0).any(axis=1).sum())
```

### 3.6 Applying transformations to new data

Every transformation that **learns** something from data — a mean, a min and max, a power parameter, quantile cut-offs, outlier thresholds — must learn it from the **training data only**, then apply those same learned values to test and future data.

```python
from sklearn.model_selection import train_test_split

train, test = train_test_split(diamonds, test_size=0.2, random_state=0)

pt = PowerTransformer().fit(train[["price"]])
train_t = pt.transform(train[["price"]])
test_t = pt.transform(test[["price"]])
print("Lambda learned on train:", pt.lambdas_.round(3))
print("Train mean/std:", train_t.mean().round(3), train_t.std().round(3))
print("Test  mean/std:", test_t.mean().round(3), test_t.std().round(3))

cap_low, cap_high = train["table"].quantile([0.01, 0.99])          # thresholds from train
test_capped = test["table"].clip(cap_low, cap_high)                 # applied to test
```

The test set ends up *close to* but not exactly mean 0 and std 1 — correct. If you refitted on the test set, its numbers would look perfect but the test set would no longer be a fair stand-in for future data. Pipelines enforce this automatically.

### Chapter 3 exercises

**Exercise 3.1 — Which transform helps which model?** Predict diamond `price` from `carat`, `depth`, `table` and `x` with (a) KNN regression and (b) a random forest. For each model, compare 5-fold CV RMSE with `StandardScaler`, `PowerTransformer` and `QuantileTransformer(output_distribution="normal")` on the features. Use a 10,000-row sample to keep it quick.

**Exercise 3.2 — Delete, cap or keep?** Using `table` and `depth` as features plus `log(carat)`, train a linear regression on log price under three outlier strategies applied to the **training data**: keep everything, delete rows outside the 1st–99th percentiles, cap at the 1st–99th percentiles. Score all three on the **same untouched test set**. Which works best?

**Exercise 3.3 — Fit on train, not test.** Write a function `fit_caps(series, low=0.01, high=0.99)` that returns the cut-offs, and `apply_caps(series, caps)`. Using `price`, show that capping the test set with train-learned cut-offs gives slightly different results from capping it with its own quantiles. Why does that matter?

### Chapter 3 quiz

1. Does standardization change the shape of a distribution?
2. When can't you use Box-Cox, and what can you use instead?
3. Name one weakness of each outlier rule: percentile-based and standard-deviation-based.
4. What's capping, and why might it be better than deleting?
5. Why must a `PowerTransformer` be fitted on training data only?

### Chapter 3 solutions

**Exercise 3.1**

```python
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

sample = diamonds.sample(10_000, random_state=0)
Xs, ys = sample[["carat", "depth", "table", "x"]], sample["price"]
kf = KFold(n_splits=5, shuffle=True, random_state=0)
transforms = {"standard": StandardScaler(), "power": PowerTransformer(),
              "quantile": QuantileTransformer(output_distribution="normal", random_state=0)}
for model_name, model in [("KNN", KNeighborsRegressor(n_neighbors=10)),
                          ("forest", RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=0))]:
    for t_name, tr in transforms.items():
        rmse = -cross_val_score(make_pipeline(tr, model), Xs, ys, cv=kf,
                                scoring="neg_root_mean_squared_error").mean()
        print(f"{model_name:>6} + {t_name:>8}: RMSE ${rmse:,.0f}")
```

*Why:* the forest gets essentially the same score whatever the transform — order is unchanged, so splits are unchanged. KNN shifts a little (here by around 1%), because each transform changes the distances it relies on; on other data the effect can be much larger. Transforms are a tool for specific models, not a ritual.

**Exercise 3.2**

```python
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import LinearRegression

feats = ["log_carat", "depth", "table"]
tr, te = train_test_split(diamonds.assign(log_carat=np.log(diamonds["carat"])), test_size=0.2, random_state=1)
lo, hi = tr[["depth", "table"]].quantile(0.01), tr[["depth", "table"]].quantile(0.99)

keep = tr
inside = ((tr[["depth", "table"]] >= lo) & (tr[["depth", "table"]] <= hi)).all(axis=1)
delete = tr[inside]
cap = tr.assign(depth=tr["depth"].clip(lo["depth"], hi["depth"]), table=tr["table"].clip(lo["table"], hi["table"]))

te_capped = te.assign(depth=te["depth"].clip(lo["depth"], hi["depth"]), table=te["table"].clip(lo["table"], hi["table"]))
for name, data, test_frame in [("keep", keep, te), ("delete", delete, te), ("cap", cap, te_capped)]:
    m = LinearRegression().fit(data[feats], np.log(data["price"]))
    rmse = root_mean_squared_error(te["price"], np.exp(m.predict(test_frame[feats])))
    print(f"{name:>6}: test RMSE ${rmse:,.0f}  (trained on {len(data):,} rows)")
```

*Why:* the capped model applies the same caps to the test set (with training cut-offs) — otherwise it would meet values it was never trained on. The three end up within about 1% of each other here; deleting throws away about 2.5% of rows for no gain. (Using `log(carat)` matters: with raw carat, a linear model of log price predicts absurdly high prices for the biggest stones once you convert back with `exp`.) Capping is often the safe middle ground — but if a model has to handle extreme cases in production, it must also be trained on them.

**Exercise 3.3**

```python
def fit_caps(series, low=0.01, high=0.99):
    return series.quantile(low), series.quantile(high)

def apply_caps(series, caps):
    return series.clip(*caps)

caps = fit_caps(train["price"])
from_train = apply_caps(test["price"], caps)
from_test = apply_caps(test["price"], fit_caps(test["price"]))
print("Train caps:", caps, "  test's own caps:", fit_caps(test["price"]))
print("Rows that differ:", (from_train != from_test).sum())
```

*Why:* `*caps` unpacks the two cut-offs into `clip`'s lower and upper arguments. The test set's own quantiles differ a little from the training ones, so some rows end up capped differently. In production you'll score one row at a time — there's no "test set quantile" to compute. The only consistent approach is to learn the cut-offs once, from training data, and reuse them.

**Quiz answers**

1. No — it shifts and rescales, but the shape (including skew) stays the same.
2. When there are zero or negative values; use Yeo-Johnson (the `PowerTransformer` default) instead.
3. Percentile: always removes a fixed share, even from clean data. Standard deviation: assumes a bell shape, and outliers inflate the standard deviation.
4. Clipping values at cut-offs instead of removing rows; it keeps the rest of the row's information and doesn't shrink the dataset.
5. Its parameters (the power and the scaling) would otherwise include information from the test data, and future single rows couldn't be transformed the same way.

---

# Chapter 4 — Dealing with Text Data

### 4.1 Encoding text

Free text — reviews, descriptions, tickets, speeches — needs turning into numeric columns. We'll use a small set of product reviews with ratings:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re

reviews = pd.DataFrame({"text": [
    "Absolutely love this blender!!! Smoothies in 30 seconds. 5 stars.",
    "Broke after two weeks. The motor just stopped. Waste of money.",
    "Decent blender for the price, a bit loud though.",
    "LOVE IT. Easy to clean, powerful, looks great on the counter :)",
    "Terrible. Leaks from the bottom and the lid doesn't fit.",
    "Works fine. Nothing special but it does the job.",
    "Best kitchen purchase this year! Crushes ice easily.",
    "Customer service never replied after it broke. Avoid.",
    "It's OK. Loud, but smoothies come out smooth.",
    "Stopped working after a month. Very disappointed!!",
    "Great value, powerful motor, easy to clean.",
    "The lid cracked on day one. Returned it.",
], "rating": [5, 1, 3, 5, 1, 3, 5, 1, 3, 1, 5, 1]})
reviews["positive"] = (reviews["rating"] >= 4).astype(int)
```

### 4.2 Cleaning text

Common cleaning steps: lower-case everything, remove punctuation and numbers, collapse extra spaces.

```python
def clean_text(s):
    s = s.lower()
    s = re.sub(r"[^a-z\s']", " ", s)       # keep letters, spaces and apostrophes
    s = re.sub(r"\s+", " ", s).strip()    # collapse runs of spaces
    return s

reviews["clean"] = reviews["text"].apply(clean_text)
print(reviews[["text", "clean"]].head(4).to_string())
```

`[^a-z\s']` means "any character that is **not** a lower-case letter, whitespace or apostrophe".

Cleaning is a judgment call: "!!!", ":)" and ALL CAPS carry emotion. Before deleting them, consider capturing them as features — which is the next section.

### 4.3 High-level text features

Simple statistics of a text are often surprisingly useful:

```python
feats = pd.DataFrame({
    "n_chars": reviews["text"].str.len(),
    "n_words": reviews["text"].str.split().str.len(),
    "n_exclaim": reviews["text"].str.count("!"),
    "caps_share": reviews["text"].apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1)),
    "has_number": reviews["text"].str.contains(r"\d").astype(int),
})
feats["avg_word_len"] = feats["n_chars"] / feats["n_words"]
print(feats.assign(positive=reviews["positive"]).groupby("positive").mean().round(2))
```

### 4.4 Word counts

**Bag of words** counts how often each word appears in each document, ignoring order:

```python
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(stop_words="english")
counts = cv.fit_transform(reviews["clean"])
print(counts.shape)

count_df = pd.DataFrame(counts.toarray(), columns=cv.get_feature_names_out())
print(count_df.sum().sort_values(ascending=False).head(10))
```

Each word becomes a column — usually thousands on real text. The result is a **sparse** matrix: most cells are 0. `toarray()` turns it into a regular array; only do that for small data.

### 4.5 Limiting features

Vocabularies get huge. Keep them manageable:

- `max_features=1000` keeps only the 1,000 most frequent words.
- `min_df=5` drops words that appear in fewer than 5 documents (typos, rare names).
- `max_df=0.9` drops words that appear in more than 90% of documents (they don't distinguish anything).

```python
for settings in [{}, {"min_df": 2}, {"min_df": 2, "max_df": 0.5}, {"max_features": 10}]:
    v = CountVectorizer(stop_words="english", **settings).fit(reviews["clean"])
    print(f"{str(settings):>35}: {len(v.vocabulary_)} words")
```

`**settings` unpacks the dictionary into keyword arguments.

### 4.6 tf-idf

Raw counts favor words that are common everywhere. **tf-idf** (Course 2) weights each word by how frequent it is in this document **and** how rare it is across documents:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tv = TfidfVectorizer(stop_words="english")
tfidf = tv.fit_transform(reviews["clean"])
weights = pd.DataFrame(tfidf.toarray(), columns=tv.get_feature_names_out())
print(weights.iloc[1].sort_values(ascending=False).head(5).round(3))
```

For the second review ("Broke after two weeks…"), the top words are the ones most specific to it.

### 4.7 Transforming unseen text

Vectorizers **learn a vocabulary** in `fit`. New text must be `transform`ed with the same vocabulary — words never seen in training are simply ignored:

```python
new = ["The motor broke and customer service was useless", "Smooth, quiet and powerful"]
new_vec = tv.transform([clean_text(s) for s in new])
print(pd.DataFrame(new_vec.toarray(), columns=tv.get_feature_names_out())
        .loc[:, lambda d: (d > 0).any()].round(3))
```

"useless" and "quiet" aren't in the training vocabulary, so they don't appear at all. That's why training text should be varied and plentiful — and why you should check how much of new text is "out of vocabulary".

### 4.8 n-grams

Single words lose context: "not good" becomes "not" and "good". **n-grams** are sequences of n consecutive words — "not good" is a 2-gram (bigram).

```python
bi = CountVectorizer(ngram_range=(1, 2), min_df=2).fit(reviews["clean"])
grams = [g for g in bi.get_feature_names_out() if " " in g]
print("Bigrams appearing at least twice:", grams)
```

`ngram_range=(1, 2)` keeps single words and pairs. Pairs add context but multiply the number of features — use `min_df` and `max_features` to keep them in check. Note that we didn't remove stop words here, because they matter in phrases like "not good".

### 4.9 Putting text features into a model

Combine word features and hand-made features in one pipeline:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression

data = reviews[["text"]].copy()
data["n_exclaim"] = data["text"].str.count("!")
data["clean"] = data["text"].apply(clean_text)

prep = ColumnTransformer([
    ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1), "clean"),
    ("stats", StandardScaler(), ["n_exclaim"]),
])
model = make_pipeline(prep, LogisticRegression(C=10)).fit(data, reviews["positive"])

test = pd.DataFrame({"text": ["Powerful and easy to clean, love it!", "Broke in a week, leaks everywhere"]})
test["n_exclaim"] = test["text"].str.count("!")
test["clean"] = test["text"].apply(clean_text)
print(model.predict_proba(test)[:, 1].round(2))
```

Note the text column is passed as a single string, `"clean"`, not a list: text vectorizers expect a one-dimensional column. With only 12 training reviews this is a toy; the project and Course 13 use real volumes.

### Chapter 4 exercises

**Exercise 4.1 — Words that separate.** Using `CountVectorizer(stop_words="english")` on the reviews, compute for each word its average count in positive and negative reviews, and list the five words most typical of each. Then fit a logistic regression and compare with its five most positive and negative coefficients.

**Exercise 4.2 — Out-of-vocabulary rate.** Write a function `oov_rate(vectorizer, texts)` that returns the share of words in `texts` (after cleaning) that aren't in the vectorizer's vocabulary. Compute it for the two `new` reviews in 4.7, with the vectorizer fitted on all 12 reviews.

```python
def oov_rate(vectorizer, texts):
    vocab = set(vectorizer.vocabulary_)
    analyzer = vectorizer.build_analyzer()      # the same tokenizing and stop-word rules
    words = [w for t in texts for w in analyzer(clean_text(t))]
    # TODO: return the share of words not in vocab
```

**Exercise 4.3 — Negation with bigrams.** Add these reviews: "not good at all", "not bad for the price", "good but not great", "really not worth it". With word counts only, which features would treat "not good" and "good" the same? Fit `CountVectorizer(ngram_range=(1, 2))` on the extended set and print every feature containing "not".

### Chapter 4 quiz

1. Name three high-level text features.
2. What do `min_df` and `max_df` do?
3. How does tf-idf differ from raw counts?
4. What happens to a word in new text that wasn't in the training vocabulary?
5. Why might you keep stop words when using bigrams?

### Chapter 4 solutions

**Exercise 4.1**

```python
cv = CountVectorizer(stop_words="english")
X_counts = pd.DataFrame(cv.fit_transform(reviews["clean"]).toarray(), columns=cv.get_feature_names_out())
by_class = X_counts.groupby(reviews["positive"]).mean().T
by_class["diff"] = by_class[1] - by_class[0]
print("Most positive:", by_class["diff"].nlargest(5).index.tolist())
print("Most negative:", by_class["diff"].nsmallest(5).index.tolist())

lr = LogisticRegression(C=10).fit(X_counts, reviews["positive"])
coefs = pd.Series(lr.coef_[0], index=X_counts.columns)
print("LR positive:", coefs.nlargest(5).index.tolist())
print("LR negative:", coefs.nsmallest(5).index.tolist())
```

*Why:* both methods find similar words ("love", "easy", "clean", "powerful" vs. "broke", "stopped", "lid"…). The logistic regression's ranking accounts for words appearing together, so it can differ when two words always come in pairs. With 12 reviews, either list is fragile — that's the point of collecting real data.

**Exercise 4.2**

```python
def oov_rate(vectorizer, texts):
    vocab = set(vectorizer.vocabulary_)
    analyzer = vectorizer.build_analyzer()
    words = [w for t in texts for w in analyzer(clean_text(t))]
    return sum(w not in vocab for w in words) / max(len(words), 1)

print(f"OOV rate: {oov_rate(tv, new):.0%}")
```

*Why:* `build_analyzer()` returns the exact tokenizing function the vectorizer uses, so the words you count match the words it sees (lower-casing, stop-word removal). A high out-of-vocabulary rate on new data is an early warning that the model is seeing text unlike its training data — worth monitoring in production.

**Exercise 4.3**

```python
extra = pd.Series(["not good at all", "not bad for the price", "good but not great", "really not worth it"])
all_text = pd.concat([reviews["clean"], extra.apply(clean_text)], ignore_index=True)

uni = CountVectorizer(stop_words="english").fit(all_text)
print("'not' in unigram vocabulary with stop words removed?", "not" in uni.vocabulary_)

bi2 = CountVectorizer(ngram_range=(1, 2)).fit(all_text)
print([g for g in bi2.get_feature_names_out() if "not" in g.split()])
```

*Why:* with stop-word removal, "not" disappears entirely, so "not good" looks exactly like "good". Even keeping stop words, single-word counts treat "not" as a separate word with no link to what it negates. Bigrams like "not good", "not bad" and "not great" carry the meaning. Transformer models (Course 13) handle this kind of context automatically.

**Quiz answers**

1. Any three of: number of characters, number of words, average word length, number of exclamation marks, share of capital letters, presence of numbers.
2. `min_df` drops words appearing in too few documents; `max_df` drops words appearing in too many.
3. tf-idf down-weights words that appear in many documents, so distinctive words count more.
4. It's ignored — it has no column.
5. Stop words like "not" change the meaning of the word that follows; removing them destroys bigrams such as "not good".

---

# Course project — Airbnb Price Model

### The brief

A short-term rental host wants to know **what drives nightly prices** in their city, and a fair price for their own listing. Your goal is to show how much of a good price model comes from **features** rather than from the algorithm.

### Data

**Inside Airbnb** (insideairbnb.com, "Get the Data") — listing details for many cities: price, room type, neighborhood, accommodates, bedrooms, bathrooms text ("1.5 shared baths"), amenities (a list stored as text), review scores, host details, descriptions, latitude and longitude. Choose one city and use `listings.csv.gz`.

### Steps

1. **Repo and README** (`airbnb-price-features`), problem statement first.
2. **Baseline model.** Before any feature work: the numeric columns only, median-imputed, in a gradient-boosting model. Record CV RMSE on log price. This is your "no feature engineering" score.
3. **Clean.** `price` is text ("$1,250.00") — chain a clean. Remove impossible prices; decide on a cap for extreme ones.
4. **Categories.** Room type, property type (group rare types), neighborhood (group rare ones).
5. **Strings.** Parse `bathrooms_text` into a number and a "shared" flag. Parse `amenities` into flags for the 20 most common amenities (wifi, kitchen, parking…).
6. **Missing data.** Review scores are missing for listings with no reviews — that's informative. Add flags, then impute.
7. **Distributions.** Log-transform skewed counts (reviews, minimum nights); cap extreme values with training-set cut-offs.
8. **Location.** Distance to the city center (or to the most expensive neighborhood's center), plus neighborhood median price learned from training data only (a custom transformer).
9. **Text.** tf-idf on the description (`max_features=300`, bigrams, `min_df=5`), plus a few high-level text features.
10. **The feature ladder.** Add feature groups one at a time and record CV RMSE after each: baseline → cleaned categories → parsed strings → missing flags → transforms → location → text. Plot the ladder. Then compare a second algorithm on the final features. Which mattered more, features or algorithm?

### What "done" looks like

| Area | Done when… |
|---|---|
| Baseline | "No feature engineering" score recorded first |
| Cleaning | Price parsing, impossible values and caps documented |
| Feature groups | All seven groups built, inside a pipeline |
| Leakage | Neighborhood medians and caps learned from training data only |
| Feature ladder | CV RMSE after each group, plotted |
| Conclusion | Features vs. algorithm question answered with numbers |

### Stretch goals

- Explain the final model with permutation importance by **feature group** (shuffle all amenity flags together, all text features together…).
- Build the host's "fair price" tool: a function that takes one listing's raw fields and returns a predicted price with a rough range.
- Compare tf-idf on the description with an embedding model's sentence vectors (a preview of Capstone 2).

---

# Cheat sheet

```python
# Categories
pd.get_dummies(s, drop_first=True, dtype=int)
s.where(s.map(s.value_counts()) >= 10, "other")
OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")

# Binarize / bin
(s > 0).astype(int); pd.cut(s, bins=[...], labels=[...]); pd.qcut(s, q=4)
KBinsDiscretizer(n_bins=5, strategy="quantile")

# Missing values
df.isna().value_counts()                     # missingness patterns
s.fillna(df.groupby(["a", "b"])["s"].transform("median"))
SimpleImputer(strategy="median", add_indicator=True); KNNImputer(); IterativeImputer()

# Method chaining
(df.assign(col=lambda d: d["col"].str.replace(r"[$,]", "", regex=True).pipe(pd.to_numeric, errors="coerce")))

# Distributions and outliers
PowerTransformer()                 # Yeo-Johnson by default
QuantileTransformer(output_distribution="normal")
s.clip(*s_train.quantile([0.01, 0.99]))

# Text
CountVectorizer(stop_words="english", min_df=5, max_df=0.9, max_features=1000, ngram_range=(1, 2))
TfidfVectorizer(...); vec.transform(new_texts)
```

| Situation | Reach for |
|---|---|
| Unregularized linear model with categories | Dummy encoding (`drop_first=True`) |
| Many rare levels | Clean spellings, then group rare levels |
| Threshold effects | Binarize or bin |
| Missing values with meaning | Missing flag + sensible fill |
| Skewed feature, linear/distance model | Log or `PowerTransformer` |
| Impossible values | Remove; real extremes → cap or robust methods |
| Text | Cleaning → counts or tf-idf (+ n-grams) → limit vocabulary |

# Glossary

- **Feature engineering:** creating model inputs that express the patterns in the data.
- **One-hot / dummy encoding:** one 0/1 column per level / one per level minus a reference level.
- **Dummy variable trap:** one-hot columns duplicating the intercept in unregularized linear models.
- **Binarizing / binning:** turning a number into yes/no / into ranges.
- **MCAR / MAR / MNAR:** missing completely at random / at random given other columns / not at random.
- **Listwise deletion:** dropping every row with any missing value.
- **Model-based imputation:** predicting missing values from other columns.
- **Method chaining:** writing several steps as one sequence of method calls.
- **Normalization / standardization:** scaling to 0–1 / to mean 0 and std 1.
- **Power / quantile transform:** reshaping a distribution toward a bell curve.
- **Capping (winsorizing):** clipping values at chosen cut-offs.
- **Bag of words:** word counts per document, ignoring order.
- **n-gram:** a sequence of n consecutive words.
- **Out-of-vocabulary word:** a word not seen when the vectorizer was fitted.

**Next:** Course 11 — Model Validation in Python.
