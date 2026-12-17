# Course 8 — Preprocessing for Machine Learning in Python

*Part 2: Data preparation, features and validation · My version of DataCamp's "Preprocessing for Machine Learning in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1 (especially Chapter 4: pipelines) and comfortable pandas |
| You'll use | scikit-learn, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | A reusable cleaning pipeline for messy used-car listings, in its own Git repo |

---

## How to use this course

Same structure as before, with five chapters. Course 1 introduced pipelines with imputers, scalers and encoders. This course goes further into the **engineering** side of preprocessing: inspecting messy data, choosing the right scaler, extracting features from dates and strings, writing **your own transformers**, and building one pipeline that takes raw data in and gives predictions out.

### Dataset

**NYC taxi trips** (`seaborn.load_dataset("taxis")`) — 6,433 yellow and green taxi rides from March 2019, with pickup and dropoff times, passengers, distance, fare, tip, tolls, total, taxi color, payment type, and pickup/dropoff zone and borough. It has real-world problems: missing values, dates, text categories, skewed numbers — and a famous leakage trap.

Our running task: **predict whether a ride is paid by credit card or cash.**

### Learning goals

By the end of this course you can:

- Inspect a dataset for types, missing values and imbalance, and split it properly.
- Choose between **log transforms**, **standardization**, **min-max** and **robust scaling**.
- Encode binary and multi-level categories, extract **date and time features**, and pull numbers out of **messy strings**.
- Write **custom transformers** and use `FunctionTransformer`.
- Find and remove **redundant** and **leaky** features.
- Build a complete raw-data-to-prediction pipeline and save it.

---

# Chapter 1 — Introduction to Data Preprocessing

### 1.1 What preprocessing is

**Preprocessing** is everything between loading raw data and fitting a model: fixing types, handling missing values, scaling, encoding, and building and selecting features. scikit-learn models need a table of **numbers**, with **no missing values** (most models), in a sensible **scale**. Raw data rarely arrives like that.

It's also where most real projects spend most of their time — and where most bugs and leaks hide.

### 1.2 Inspect first

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

taxis = sns.load_dataset("taxis")
print(taxis.shape)
print(taxis.dtypes)
print(taxis.head(3).T)
```

`.T` flips the preview so each column is a row — easier to read with many columns.

Questions to ask of every dataset:

- **What does one row represent?** Here: one taxi ride.
- **Are the types right?** Dates should be dates, numbers numbers, categories text or `category`.
- **What's missing, and why?**
- **What's the target, and how balanced is it?**

```python
print(taxis.isna().sum())
print(taxis.describe().T.round(2))
print(taxis["payment"].value_counts(dropna=False))
```

`describe()` already reveals oddities: some rides have a distance of 0 and some a fare of 0 or less. These could be cancelled trips, data-entry errors or flat-rate trips — worth investigating before modeling.

### 1.3 Missing data

```python
print(taxis[taxis["payment"].isna()].head(3).T)
```

Strategies:

- **Drop rows** missing the **target** — you can't learn from or evaluate them.
- **Drop rows** missing a few features, when they're a small share and seem random.
- **Impute** missing features (Course 1): median for numbers, most frequent or a `"missing"` category for text.
- **Keep a missing flag** when missingness itself may carry information (Course 5).

```python
df = taxis.dropna(subset=["payment"]).copy()     # rows without a target are useless
print(len(taxis) - len(df), "rows dropped (no payment type)")

# How many rows are missing a zone, and do they look special?
missing_zone = df["pickup_zone"].isna()
print(missing_zone.sum(), "rides with no pickup zone")
print(df.loc[missing_zone, ["distance", "fare", "payment"]].describe().round(2))
```

`subset=` limits `dropna` to the columns you name; without it, any missing value anywhere would drop the row.

### 1.4 Data types

Wrong types are a silent source of bugs. Common fixes:

```python
messy = pd.DataFrame({
    "price": ["12.50", "8", "n/a", "15.75"],
    "rating": ["4", "5", "3", "4"],
    "joined": ["2024-01-15", "2024-03-02", "2024-02-28", "not recorded"],
})
print(messy.dtypes)                                  # all text

messy["price"] = pd.to_numeric(messy["price"], errors="coerce")
messy["rating"] = messy["rating"].astype(int)
messy["joined"] = pd.to_datetime(messy["joined"], errors="coerce")
print(messy.dtypes)
print(messy)
```

`errors="coerce"` turns anything that can't be converted into a missing value (`NaN` / `NaT`) instead of crashing. Always count how many values that created — a sudden flood of `NaN` means the format is different from what you expected.

In the taxi data, seaborn already parsed the dates. Low-cardinality text columns can be converted to `category`, which uses less memory and documents the allowed values:

```python
df["color"] = df["color"].astype("category")
print(df["color"].cat.categories.tolist())
```

### 1.5 Train/test split and class imbalance

Credit cards make up about 72% of the rides with a known payment type. Split with `stratify` so both sets keep that balance:

```python
from sklearn.model_selection import train_test_split

y = (df["payment"] == "credit card").astype(int)
X = df.drop(columns=["payment"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print("Train share credit:", y_train.mean().round(3), " Test share credit:", y_test.mean().round(3))
```

**Class imbalance** — one class much rarer than the other — affects everything downstream: accuracy becomes misleading (Course 1, Chapter 3), and some models need class weights or threshold tuning. A 72/28 split is mild; fraud (99.8/0.2) is severe. Note the baseline: always guessing "credit card" scores about 72%.

### Chapter 1 exercises

**Exercise 1.1 — Profile the oddities.** Count rides with (a) distance 0, (b) fare ≤ 0, (c) dropoff before or at pickup, (d) more than 6 passengers. Print a few examples of each. Which would you drop, which would you keep, and which need more investigation?

**Exercise 1.2 — A messy column.** Convert this list to numbers in miles, with every unconvertible value becoming `NaN`: `["1.2 mi", "3", "0.8 miles", "", "2,5", "unknown", "4.0mi"]`. Count how many became missing.

```python
raw = pd.Series(["1.2 mi", "3", "0.8 miles", "", "2,5", "unknown", "4.0mi"])
cleaned = (raw.str.lower()
              # TODO: remove "miles" / "mi", replace "," with ".", strip spaces
          )
numbers = pd.to_numeric(cleaned, errors="coerce")
print(numbers, numbers.isna().sum())
```

> Hint: `.str.replace(r"\s*(miles|mi)$", "", regex=True)` removes the unit at the end. Be careful with "2,5" — is it 2.5 or 25? Decide and write down why.

**Exercise 1.3 — Stratify or not?** Split the taxi data 100 times with different `random_state`s, once with `stratify=y` and once without, using a 10% test set. Plot histograms of the test set's credit-card share for both. What does stratifying buy you?

### Chapter 1 quiz

1. Name four questions to ask of any new dataset.
2. Why drop rows with a missing target, rather than impute it?
3. What does `errors="coerce"` do, and what should you always check afterwards?
4. What's the baseline accuracy for the taxi payment task?
5. What does `stratify=y` guarantee?

### Chapter 1 solutions

**Exercise 1.1**

```python
checks = {
    "distance == 0": df["distance"] == 0,
    "fare <= 0": df["fare"] <= 0,
    "dropoff <= pickup": df["dropoff"] <= df["pickup"],
    "passengers > 6": df["passengers"] > 6,
}
for name, mask in checks.items():
    print(f"{name}: {mask.sum()} rides")
    if mask.any():
        print(df.loc[mask, ["pickup", "dropoff", "distance", "fare", "total", "payment"]].head(3), "\n")
```

*Why:* zero-distance rides with a normal fare might be GPS failures — keep them but consider a flag; zero or negative fares are probably refunds or errors — drop or investigate; dropoff before pickup is a clock error — drop. Whatever you decide, write it down in the README with the counts; cleaning decisions are part of the model.

**Exercise 1.2**

```python
raw = pd.Series(["1.2 mi", "3", "0.8 miles", "", "2,5", "unknown", "4.0mi"])
cleaned = (raw.str.lower()
              .str.replace(r"\s*(miles|mi)$", "", regex=True)
              .str.replace(",", ".", regex=False)
              .str.strip())
numbers = pd.to_numeric(cleaned, errors="coerce")
print(numbers.tolist(), "missing:", numbers.isna().sum())
```

*Why:* `\s*` matches any spaces before the unit and `$` anchors to the end of the string. Treating "2,5" as 2.5 assumes a European decimal comma — reasonable for a distance in this list, but you'd confirm with whoever supplied the data. The empty string and "unknown" become missing: 2 out of 7.

**Exercise 1.3**

```python
shares = {"stratified": [], "random": []}
for seed in range(100):
    for name, strat in [("stratified", y), ("random", None)]:
        _, _, _, yt = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=strat)
        shares[name].append(yt.mean())

plt.hist(shares["random"], bins=20, alpha=0.6, label="random")
plt.hist(shares["stratified"], bins=20, alpha=0.6, label="stratified")
plt.xlabel("Credit-card share in test set"); plt.legend(); plt.show()
```

*Why:* without stratification, the test set's class share wanders by a few percentage points from split to split; with it, the share is essentially fixed. On small or very imbalanced data, that wander can be large enough to change your conclusions.

**Quiz answers**

1. Any four of: what a row is, whether types are right, what's missing and why, what the target is and how balanced it is, what odd values exist.
2. You can't learn from or evaluate a guessed target; imputing it would teach the model its own guesses.
3. Unconvertible values become missing instead of raising an error; always count the new missing values.
4. About 72% — always predicting "credit card".
5. The class proportions in the training and test sets match the full data.

---

# Chapter 2 — Standardizing Data

### 2.1 When scale matters

Scale matters for models that use **distances** or **penalize coefficient size**:

| Needs scaling | Doesn't need scaling |
|---|---|
| KNN, k-means, SVMs (especially RBF) | Decision trees, random forests |
| Linear/logistic regression **with regularization** | Gradient boosting, XGBoost |
| PCA, neural networks | Naive Bayes (mostly) |

When in doubt, scaling inside a pipeline rarely hurts.

### 2.2 Skewed features: log transforms

Money, counts and durations are often **right-skewed**: most values small, a few very large. That squashes most rows into a corner and lets the large values dominate.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

taxis = sns.load_dataset("taxis")
df = taxis.dropna(subset=["payment"]).query("fare > 0 and distance > 0").copy()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(df["fare"], bins=60); axes[0].set_title("fare (skewed)")
axes[1].hist(np.log1p(df["fare"]), bins=60); axes[1].set_title("log1p(fare)")
plt.show()

print("Skew before:", df["fare"].skew().round(2), " after:", np.log1p(df["fare"]).skew().round(2))
```

`np.log1p(x)` computes log(1 + x), which handles zeros gracefully. After the transform, the distribution is much more balanced — skewness close to 0 means roughly symmetric.

A log transform also changes what "a difference" means: going from $5 to $10 and from $50 to $100 become equal steps (both are doubling). That's often how the real world works.

### 2.3 Three scalers

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

values = df[["distance"]]
scaled = pd.DataFrame({
    "standard": StandardScaler().fit_transform(values).ravel(),
    "minmax": MinMaxScaler().fit_transform(values).ravel(),
    "robust": RobustScaler().fit_transform(values).ravel(),
})
print(scaled.describe().round(2))
```

| Scaler | What it does | Good for |
|---|---|---|
| `StandardScaler` | subtract mean, divide by standard deviation | the default; roughly symmetric data |
| `MinMaxScaler` | squeeze into 0–1 | bounded data (pixel values, percentages); some neural networks |
| `RobustScaler` | subtract median, divide by interquartile range | data with **outliers** — they don't distort the scaling |

A single extreme value stretches `StandardScaler` and `MinMaxScaler` (the mean, the standard deviation and the max all move toward it), squeezing all ordinary rows into a narrow band. `RobustScaler` uses the median and the middle 50% of values, which outliers don't affect.

### 2.4 Scaling matters: an experiment

Predict payment type from numeric features with KNN, unscaled vs. scaled:

```python
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

df["duration_min"] = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
numeric = ["passengers", "distance", "fare", "tolls", "duration_min"]
X = df[numeric]
y = (df["payment"] == "credit card").astype(int)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

for name, model in [("unscaled", KNeighborsClassifier(n_neighbors=25)),
                    ("standard", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25))),
                    ("robust", make_pipeline(RobustScaler(), KNeighborsClassifier(n_neighbors=25)))]:
    print(f"{name:>9}: CV accuracy {cross_val_score(model, X, y, cv=skf).mean():.3f}")
```

All three score about 0.715 — the same as always guessing "credit card". These numeric features carry almost no information about payment type, and **no amount of scaling can create a signal that isn't there**. (In Course 1, scaling made a clear difference to KNN on the breast cancer data, because those features did carry signal.) Keep this result in mind: Chapter 4 shows that the features which *do* seem to predict payment are a trap. We deliberately left out `tip` and `total` here.

### 2.5 Fit on training data only

Every scaler **learns** something (mean, standard deviation, median…). Learn it from the training data only, then apply it to the test data — or let a pipeline do that for you:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)          # transform only — never fit on test data

print("Train means after scaling:", X_train_s.mean(axis=0).round(3))
print("Test means after scaling: ", X_test_s.mean(axis=0).round(3))
```

The training means are exactly 0; the test means are close to 0 but not exactly — that's correct. If you fitted a new scaler on the test set, it would quietly use test-set information.

### Chapter 2 exercises

**Exercise 2.1 — Outliers vs. scalers.** Take `df["duration_min"]`, add one ride of 10,000 minutes, and scale it with all three scalers. Plot histograms of the scaled values for normal rides only (the first `len(df)` values). Which scaler keeps normal rides spread out?

**Exercise 2.2 — Log, then scale.** Build a pipeline that applies `np.log1p` to `distance`, `fare` and `duration_min`, then `StandardScaler`, then KNN. Compare its CV accuracy with the standard-scaled pipeline from 2.4.

> Hint: `from sklearn.preprocessing import FunctionTransformer`; `FunctionTransformer(np.log1p)` turns any function into a pipeline step. Make sure the column has no negative values first (`duration_min` might — check, and clip at 0).

**Exercise 2.3 — Does a tree care?** Compare a `RandomForestClassifier` on the five numeric features unscaled, standard-scaled and log-transformed. Explain the result.

### Chapter 2 quiz

1. Name two models that need scaling and two that don't.
2. Why use `log1p` instead of `log`?
3. Which scaler would you use for a feature with a few huge outliers?
4. Why are the test means not exactly 0 after scaling?
5. What does `FunctionTransformer` do?

### Chapter 2 solutions

**Exercise 2.1**

```python
dur = pd.concat([df["duration_min"], pd.Series([10_000.0])], ignore_index=True).to_frame()
n = len(df)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax, scaler in zip(axes, [StandardScaler(), MinMaxScaler(), RobustScaler()]):
    s = scaler.fit_transform(dur).ravel()[:n]
    ax.hist(s, bins=60); ax.set_title(type(scaler).__name__)
plt.show()
```

*Why:* with `MinMaxScaler`, the outlier becomes 1 and almost every normal ride is squeezed into a tiny range near 0. `StandardScaler` is stretched too, because the outlier inflates the standard deviation. `RobustScaler` keeps normal rides well spread out because the median and interquartile range ignore the outlier.

**Exercise 2.2**

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

Xc = X.copy()
Xc["duration_min"] = Xc["duration_min"].clip(lower=0)
log_cols = ["distance", "fare", "duration_min"]
other = ["passengers", "tolls"]

prep = ColumnTransformer([
    ("log", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), log_cols),
    ("plain", StandardScaler(), other),
])
pipe = make_pipeline(prep, KNeighborsClassifier(n_neighbors=25))
print("log + scale:", cross_val_score(pipe, Xc, y, cv=skf).mean().round(3))
```

*Why:* `clip(lower=0)` turns any negative durations (clock errors) into 0, since log of a negative number is undefined. Here the log version scores the same as before — still the baseline — because the features themselves carry no signal about payment. On data where they do, log transforms often help KNN, because distances are no longer dominated by a few very long rides. Building the pipeline correctly is still the skill to take away.

**Exercise 2.3**

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1)
for name, model in [("raw", rf),
                    ("scaled", make_pipeline(StandardScaler(), rf)),
                    ("log", make_pipeline(FunctionTransformer(np.log1p), rf))]:
    print(f"{name:>6}: {cross_val_score(model, Xc, y, cv=skf).mean():.3f}")
```

*Why:* the three scores are essentially identical. Trees split on thresholds of one feature at a time; any transform that keeps the order of values (scaling, log) produces exactly the same possible splits. That's a big practical advantage of tree models.

**Quiz answers**

1. Need: any two of KNN, k-means, SVMs, regularized linear models, PCA, neural nets. Don't: trees, random forests, gradient boosting.
2. `log1p` handles zero (log(1 + 0) = 0); `log(0)` is minus infinity.
3. `RobustScaler`.
4. The scaler learned the training mean and standard deviation; the test set's own mean is slightly different. That's expected and correct.
5. It wraps any function so it can be used as a step in a pipeline.

---

# Chapter 3 — Feature Engineering

### 3.1 Encoding categories

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

taxis = sns.load_dataset("taxis")
df = taxis.dropna(subset=["payment"]).query("fare > 0 and distance > 0").copy()
```

**Binary categories** (two values) become a single 0/1 column:

```python
df["is_green"] = (df["color"] == "green").astype(int)
print(df["is_green"].value_counts())
```

**Multi-level categories** become one-hot columns (Course 1). Use `OneHotEncoder` in pipelines:

```python
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
boroughs = enc.fit_transform(df[["pickup_borough"]].fillna("Unknown"))
print(enc.get_feature_names_out())
print(boroughs[:3])
```

**Ordered categories** (small < medium < large, or ratings) can use `OrdinalEncoder` with an explicit order, which keeps the ranking as one number:

```python
sizes = pd.DataFrame({"size": ["medium", "small", "large", "small"]})
ord_enc = OrdinalEncoder(categories=[["small", "medium", "large"]])
print(ord_enc.fit_transform(sizes).ravel())
```

**Many-level categories** (like the 192 pickup zones in this data — New York has about 260) explode into hundreds of one-hot columns. Options: keep only the most frequent levels and group the rest into "other" (`OneHotEncoder(min_frequency=…)` or `max_categories=…`), or use target encoding (Course 21).

```python
print("Pickup zones:", df["pickup_zone"].nunique())
enc_top = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=15, sparse_output=False)
top = enc_top.fit_transform(df[["pickup_zone"]].fillna("Unknown"))
print(top.shape, enc_top.get_feature_names_out()[-3:])
```

`max_categories=15` keeps the 14 most frequent zones and puts everything else into one `infrequent` column.

### 3.2 Engineering numeric features

Combine existing numbers into something more meaningful:

```python
df["duration_min"] = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
df["speed_mph"] = df["distance"] / (df["duration_min"] / 60).replace(0, np.nan)
df["fare_per_mile"] = df["fare"] / df["distance"]
print(df[["duration_min", "speed_mph", "fare_per_mile"]].describe().round(2))
```

`replace(0, np.nan)` avoids division by zero: a zero-minute ride gets a missing speed instead of infinity.

**Aggregations** summarize groups and attach them back to rows — for example, how a ride's fare compares with the typical fare from the same pickup zone:

```python
zone_median = df.groupby("pickup_zone")["fare"].transform("median")
df["fare_vs_zone"] = df["fare"] / zone_median
print(df[["pickup_zone", "fare", "fare_vs_zone"]].head())
```

`transform("median")` returns a value for **every row** (its group's median), so it lines up with the original table — unlike `agg`, which returns one row per group. Careful: computing group statistics on the full dataset before splitting leaks test information; inside a real pipeline, compute them from training data only (exercise 3.3 shows how).

### 3.3 Dates and times

Dates are rich sources of features: hour, day of week, month, weekend flag, holiday flag, time since an event.

```python
df["pickup_hour"] = df["pickup"].dt.hour
df["pickup_dow"] = df["pickup"].dt.dayofweek          # Monday = 0
df["is_weekend"] = (df["pickup_dow"] >= 5).astype(int)
df["is_night"] = df["pickup_hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)

print(df.groupby("pickup_hour")["payment"].apply(lambda s: (s == "cash").mean()).round(2).tail(8))
```

The share of cash rides changes through the day — the hour is informative.

**Cyclical features:** hour 23 and hour 0 are adjacent, but as numbers they're 23 apart. Encoding the hour as a point on a circle fixes that:

```python
df["hour_sin"] = np.sin(2 * np.pi * df["pickup_hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["pickup_hour"] / 24)
```

Two columns are needed because sine alone gives the same value for two different hours. Trees can usually cope with the plain hour; distance-based and linear models benefit more from the circle version.

### 3.4 Extracting from strings

Real data often hides numbers or categories inside text. `.str` methods and **regular expressions** pull them out.

```python
listings = pd.DataFrame({"title": [
    "2015 Honda Civic LX - 78,000 miles - $9,500",
    "Toyota Camry 2018, 45k miles, asking $15,200",
    "2011 Ford F-150 XLT | 120000 mi | $13,999 OBO",
    "Mint 2020 Tesla Model 3 - only 22k mi - $29,000",
]})
t = listings["title"]
listings["year"] = t.str.extract(r"\b(19\d{2}|20\d{2})\b", expand=False).astype(float)
listings["price"] = t.str.extract(r"\$([\d,]+)", expand=False).str.replace(",", "").astype(float)

miles_raw = t.str.extract(r"([\d,]+)(k?)\s*(?:miles|mi)\b")
listings["miles"] = miles_raw[0].str.replace(",", "").astype(float) * np.where(miles_raw[1] == "k", 1000, 1)
listings["obo"] = t.str.contains(r"\bOBO\b").astype(int)
print(listings)
```

Reading the patterns:

- `\b` — a word boundary; `\d{2}` — exactly two digits; `(19\d{2}|20\d{2})` — a year from 1900–2099.
- `\$([\d,]+)` — a dollar sign, then capture one or more digits or commas.
- `(k?)` — optionally capture a "k" (for "45k").
- `(?:miles|mi)` — "miles" or "mi", without capturing it.

Regular expressions are worth practicing; a site like regex101.com shows what each piece matches.

### 3.5 Custom transformers

Feature engineering done in loose pandas code is easy to forget to repeat on new data. Put it **inside the pipeline**. The quickest way is `FunctionTransformer` with your own function:

```python
from sklearn.preprocessing import FunctionTransformer

def add_time_features(frame):
    out = frame.copy()
    out["duration_min"] = (out["dropoff"] - out["pickup"]).dt.total_seconds() / 60
    out["pickup_hour"] = out["pickup"].dt.hour
    out["is_weekend"] = (out["pickup"].dt.dayofweek >= 5).astype(int)
    return out.drop(columns=["pickup", "dropoff"])

time_features = FunctionTransformer(add_time_features)
print(time_features.fit_transform(df[["pickup", "dropoff", "fare"]]).head(3))
```

When a step needs to **learn** something from training data (like zone medians), write a small class. scikit-learn transformers follow a simple contract: `fit` learns and returns `self`; `transform` applies what was learned.

```python
from sklearn.base import BaseEstimator, TransformerMixin

class GroupRatio(BaseEstimator, TransformerMixin):
    """Adds value / (median of value within its group), learned from training data."""

    def __init__(self, group_col, value_col):
        self.group_col = group_col
        self.value_col = value_col

    def fit(self, X, y=None):
        self.medians_ = X.groupby(self.group_col)[self.value_col].median()
        self.overall_ = X[self.value_col].median()
        return self

    def transform(self, X):
        out = X.copy()
        med = out[self.group_col].map(self.medians_).fillna(self.overall_)
        out[f"{self.value_col}_vs_{self.group_col}"] = out[self.value_col] / med
        return out

ratio = GroupRatio("pickup_zone", "fare").fit(df)
print(ratio.transform(df[["pickup_zone", "fare"]]).head(3))
```

- Learned values get a trailing underscore (`medians_`) by scikit-learn convention.
- `TransformerMixin` gives you `fit_transform` for free; `BaseEstimator` gives `get_params`, which lets grid search tune your settings.
- Zones never seen in training fall back to the overall median, so new data never crashes the transformer.

### Chapter 3 exercises

**Exercise 3.1 — Time patterns.** Plot the share of cash rides by pickup hour and by day of week (two bar charts). Then compute the share of cash rides for each `pickup_borough`. Which time or place features look most useful?

**Exercise 3.2 — Regex practice.** Extract from these strings (a) the number of bedrooms, (b) the area in square feet, (c) whether parking is mentioned:

```python
ads = pd.Series([
    "Sunny 2 bed, 1 bath apt, 850 sq ft, street parking",
    "Studio - 450 sqft - no parking",
    "Spacious 3BR / 2BA, 1,200 sq. ft., garage parking included",
    "1 bedroom loft 700 square feet",
])
# TODO: bedrooms (a studio = 0), square feet, mentions_parking
```

> Hint: bedrooms appear as "2 bed", "3BR" or "1 bedroom" — `r"(\d+)\s*(?:bed|br|bedroom)"` with `flags=re.IGNORECASE` (`import re`). Square feet appear as "sq ft", "sqft", "sq. ft." or "square feet".

**Exercise 3.3 — Leak-free group features.** Show that `GroupRatio` inside a pipeline learns zone medians from training folds only: fit it on `X_train` and transform `X_test`, then compare the test set's `fare_vs_pickup_zone` with the leaky version computed on all data with `groupby().transform()`. How many test rows differ?

### Chapter 3 quiz

1. How do you encode a binary category? An ordered one? One with 250 levels?
2. What's the difference between `groupby().agg()` and `groupby().transform()`?
3. Why encode the hour with sine and cosine?
4. What do `\b`, `\d+` and `(?:…)` mean in a regular expression?
5. What two methods must a custom transformer have, and what should `fit` return?

### Chapter 3 solutions

**Exercise 3.1**

```python
df["is_cash"] = (df["payment"] == "cash").astype(int)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
df.groupby(df["pickup"].dt.hour)["is_cash"].mean().plot(kind="bar", ax=axes[0], title="Cash share by hour")
df.groupby(df["pickup"].dt.dayofweek)["is_cash"].mean().plot(kind="bar", ax=axes[1], title="Cash share by day (0 = Mon)")
plt.show()
print(df.groupby("pickup_borough")["is_cash"].agg(["mean", "size"]).round(3))
```

*Why:* the borough differences are the biggest: rides starting outside Manhattan are much more often paid in cash. Hour of day shows a smaller pattern; day of week less. Always check group sizes (`size`) — a striking share from 15 rides means little.

**Exercise 3.2**

```python
import re
ads = pd.Series([
    "Sunny 2 bed, 1 bath apt, 850 sq ft, street parking",
    "Studio - 450 sqft - no parking",
    "Spacious 3BR / 2BA, 1,200 sq. ft., garage parking included",
    "1 bedroom loft 700 square feet",
])
beds = ads.str.extract(r"(\d+)\s*(?:bed|br|bedroom)", flags=re.IGNORECASE, expand=False).astype(float)
beds = beds.where(~ads.str.contains("studio", case=False), 0)
sqft = (ads.str.extract(r"([\d,]+)\s*(?:sq\.?\s*ft\.?|sqft|square feet)", flags=re.IGNORECASE, expand=False)
           .str.replace(",", "").astype(float))
parking = ads.str.contains("parking", case=False) & ~ads.str.contains("no parking", case=False)
print(pd.DataFrame({"bedrooms": beds, "sqft": sqft, "parking": parking.astype(int)}))
```

*Why:* `sq\.?\s*ft\.?` matches "sq ft", "sq. ft." and "sqft"-like spacings. "no parking" mentions the word but means the opposite — a classic text trap, which is why the parking flag checks for it explicitly. Text extraction always needs a look at real examples.

**Exercise 3.3**

```python
from sklearn.model_selection import train_test_split

X_tr, X_te = train_test_split(df, test_size=0.25, random_state=42)
honest = GroupRatio("pickup_zone", "fare").fit(X_tr).transform(X_te)["fare_vs_pickup_zone"]

leaky_all = df["fare"] / df.groupby("pickup_zone")["fare"].transform("median")
leaky = leaky_all.loc[X_te.index]

diff = ~np.isclose(honest.fillna(-1), leaky.fillna(-1))
print(f"{diff.sum()} of {len(X_te)} test rows differ")
```

*Why:* the leaky version's zone medians include the test rides themselves, so many test rows get slightly different (and slightly optimistic) values. For rare zones, a test ride can be most of its zone's data — then the "feature" is partly the ride's own fare. Learning group statistics in `fit` from training data avoids this.

**Quiz answers**

1. Binary: one 0/1 column. Ordered: `OrdinalEncoder` with the order given. 250 levels: keep the top levels and group the rest (`max_categories` / `min_frequency`), or target encoding.
2. `agg` returns one row per group; `transform` returns a value for every original row, aligned with the table.
3. So that hours next to each other on the clock (23 and 0) are next to each other as numbers.
4. A word boundary; one or more digits; a group that's matched but not captured.
5. `fit` and `transform`; `fit` returns `self`.

---

# Chapter 4 — Selecting Features for Modeling

### 4.1 Redundant features

Course 7 covered feature selection in depth. Here we focus on the checks that belong in every preprocessing pass.

```python
import numpy as np
import pandas as pd
import seaborn as sns

taxis = sns.load_dataset("taxis")
df = taxis.dropna(subset=["payment"]).query("fare > 0 and distance > 0").copy()

print((df["total"] - df["fare"] - df["tip"] - df["tolls"]).describe().round(2))
```

`total` is fare + tip + tolls plus a small surcharge (usually $3.30; between $0 and about $8). Including `total` alongside its parts adds nothing new — and creates problems for linear models, whose coefficients become unstable when one feature is a combination of others. Keep the parts or the total, not both.

Similarly, `pickup_zone` determines `pickup_borough`: knowing the zone tells you the borough. If you keep the zone, the borough is redundant — but since the zone has nearly 200 levels, the borough may be the more practical choice.

### 4.2 Correlated features

```python
df["duration_min"] = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
num = df[["distance", "fare", "tip", "tolls", "total", "duration_min", "passengers"]]
print(num.corr().round(2))
```

`distance`, `fare` and `total` are very highly correlated (fares are calculated from distance and time). For tree models this barely matters; for linear models and for interpretation, consider dropping one or combining them.

### 4.3 Leakage: the most dangerous feature

Look at tips by payment type:

```python
print(df.groupby("payment")["tip"].describe().round(2))
```

Cash rides almost always show a **tip of zero**. That's not because cash riders never tip — it's because cash tips aren't recorded by the meter. So `tip == 0` almost perfectly "predicts" cash:

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

y = (df["payment"] == "credit card").astype(int)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

with_tip = cross_val_score(DecisionTreeClassifier(max_depth=3), df[["tip", "distance", "fare"]], y, cv=skf).mean()
without_tip = cross_val_score(DecisionTreeClassifier(max_depth=3), df[["distance", "fare"]], y, cv=skf).mean()
print(f"With tip: {with_tip:.3f}   Without tip: {without_tip:.3f}")
```

With `tip`, accuracy looks spectacular. But this is **target leakage**: the tip is recorded as a *consequence* of the payment method, after the fact. If you wanted to predict payment type *before the ride ends* (for example, to tell the driver whether to expect cash), the tip wouldn't exist yet. The same goes for `total`, which contains the tip.

**The test for leakage:** for each feature, ask *"Would I know this value at the moment I need to make the prediction?"* If not, it's leakage — no matter how good it makes the score look. Suspiciously high accuracy is the most common symptom.

### 4.4 Selecting from many encoded features

After one-hot encoding many categories, you may have hundreds of sparse columns. Tree importances, L1 logistic regression or `SelectKBest` (Course 7) can trim them. A simple filter for one-hot columns: drop columns that are almost always 0 (a zone seen in five rides teaches the model nothing reliable) — which is exactly what `OneHotEncoder(min_frequency=…)` does at encoding time.

```python
from sklearn.preprocessing import OneHotEncoder

for min_freq in [1, 10, 50]:
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq)
    cols = enc.fit_transform(df[["pickup_zone"]].fillna("Unknown")).shape[1]
    print(f"min_frequency={min_freq:>2}: {cols} columns")
```

### Chapter 4 exercises

**Exercise 4.1 — Leakage hunt.** For each column in the taxi data, decide whether it's available (a) when the ride is booked, (b) when the ride starts, (c) only after it ends. Write the answer as a small table. Which features could a "predict payment at pickup" model use?

**Exercise 4.2 — How much does leakage inflate scores?** Using logistic regression in a scaled pipeline, compare CV accuracy for: (a) `tip` only, (b) all numeric columns including `tip` and `total`, (c) only features available at pickup (`passengers`, pickup hour, pickup borough one-hot, `color`). Put the three numbers side by side and write one sentence about what each would mean in production.

**Exercise 4.3 — Choose min_frequency by CV.** Build a pipeline with a `OneHotEncoder(min_frequency=…)` on `pickup_zone` followed by logistic regression, and grid-search `min_frequency` over `[1, 5, 20, 50, 100]` using only pickup-time features. Does grouping rare zones help?

### Chapter 4 quiz

1. Why are `total`, `fare`, `tip` and `tolls` together redundant?
2. Why does `tip` predict cash so well?
3. What question detects target leakage?
4. What's a common symptom of leakage?
5. What does `min_frequency` in `OneHotEncoder` do?

### Chapter 4 solutions

**Exercise 4.1**

| Column | Booked | Ride starts | After ride |
|---|---|---|---|
| color, pickup zone/borough | ✓ (usually) | ✓ | ✓ |
| pickup time | ✓ | ✓ | ✓ |
| passengers | sometimes | ✓ | ✓ |
| dropoff zone/borough | if given | if given | ✓ |
| dropoff time, distance, fare, tolls | | | ✓ |
| tip, total | | | ✓ (and caused by payment) |

*Why:* a "predict at pickup" model could use color, pickup time, pickup zone/borough and passengers, plus dropoff zone if riders state their destination. Distance and fare are only known for sure afterwards — though you could use an *estimated* distance from the stated destination.

**Exercise 4.2**

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

df["pickup_hour"] = df["pickup"].dt.hour
lr = LogisticRegression(max_iter=2000)

a = cross_val_score(make_pipeline(StandardScaler(), lr), df[["tip"]], y, cv=skf).mean()
b = cross_val_score(make_pipeline(StandardScaler(), lr),
                    df[["passengers", "distance", "fare", "tip", "tolls", "total", "duration_min"]], y, cv=skf).mean()
pickup_prep = ColumnTransformer([
    ("num", StandardScaler(), ["passengers", "pickup_hour"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["pickup_borough", "color"]),
])
pickup_X = df[["passengers", "pickup_hour", "pickup_borough", "color"]].fillna({"pickup_borough": "Unknown"})
c = cross_val_score(make_pipeline(pickup_prep, lr), pickup_X, y, cv=skf).mean()
print(f"(a) tip only: {a:.3f}   (b) all incl. leaks: {b:.3f}   (c) pickup-time only: {c:.3f}")
```

*Why:* (a) and (b) score extremely high but would collapse in production, because tip and total don't exist at prediction time. (c) is much lower — not far above the 72% baseline — and that's the **honest** answer: payment type is hard to predict at pickup. A disappointing honest score is worth more than an impressive leaky one.

**Exercise 4.3**

```python
from sklearn.model_selection import GridSearchCV

Xz = df[["pickup_zone", "pickup_hour", "color"]].fillna({"pickup_zone": "Unknown"})
prep = ColumnTransformer([
    ("zone", OneHotEncoder(handle_unknown="infrequent_if_exist"), ["pickup_zone"]),
    ("color", OneHotEncoder(handle_unknown="ignore"), ["color"]),
    ("hour", StandardScaler(), ["pickup_hour"]),
])
pipe = make_pipeline(prep, LogisticRegression(max_iter=2000))
grid = GridSearchCV(pipe, {"columntransformer__zone__min_frequency": [1, 5, 20, 50, 100]},
                    cv=skf, scoring="roc_auc").fit(Xz, y)
print(pd.Series(grid.cv_results_["mean_test_score"],
                index=[1, 5, 20, 50, 100]).round(3))
```

*Why:* the parameter path walks pipeline step → transformer → setting. Here little or no grouping (1–5) scores best and heavy grouping (50–100) hurts: even fairly rare zones carry a bit of information about cash use. On other data — fewer rows per level, or a more flexible model — moderate grouping often helps by cutting noise. That's why it's worth tuning rather than guessing.

**Quiz answers**

1. `total` is (almost exactly) the sum of the others, so it adds no new information.
2. Cash tips aren't recorded, so cash rides show $0 tips — the feature is a side-effect of the target.
3. "Would I know this value at the moment I need to make the prediction?"
4. Suspiciously high accuracy.
5. Groups categories seen fewer than that many times in training into one "infrequent" column.

---

# Chapter 5 — Putting It All Together

### 5.1 The goal

Build one pipeline that takes **raw taxi rows** — exactly as they come from the source — and returns a probability that the ride will be paid by credit card, using only information available **when the ride starts**. Then compare models, check the result honestly, and save it.

### 5.2 Clean and split

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

taxis = sns.load_dataset("taxis")
raw = taxis.dropna(subset=["payment"])
raw = raw[raw["payment"].isin(["credit card", "cash"])]

pickup_cols = ["pickup", "passengers", "color", "pickup_zone", "pickup_borough", "dropoff_borough"]
X = raw[pickup_cols]
y = (raw["payment"] == "credit card").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(X_train.shape, X_test.shape)
```

We keep `dropoff_borough` on the assumption that riders state their destination; distance, fare, tip and total are excluded as leaks.

### 5.3 The pipeline

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class PickupTimeFeatures(BaseEstimator, TransformerMixin):
    """Turns the pickup timestamp into hour (as a circle), weekday and weekend flag."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X.copy()
        hour = out["pickup"].dt.hour
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        out["dow"] = out["pickup"].dt.dayofweek
        out["is_weekend"] = (out["dow"] >= 5).astype(int)
        return out.drop(columns=["pickup"])

numeric = ["passengers", "hour_sin", "hour_cos", "dow", "is_weekend"]
categorical = ["color", "pickup_borough", "dropoff_borough"]
high_card = ["pickup_zone"]

encode = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ("zone", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20))]), high_card),
])

def make_model(estimator):
    return Pipeline([("time", PickupTimeFeatures()), ("encode", encode), ("model", estimator)])
```

Every step lives inside one object: the custom time features, imputation, scaling and encoding. New raw rows can go straight in.

### 5.4 Compare models

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
candidates = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": LogisticRegression(max_iter=3000),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=0, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, random_state=0),
}
scores = {}
for name, est in candidates.items():
    model = make_model(est)
    if name == "Gradient boosting":
        model.set_params(encode__sparse_threshold=0)    # this model needs a dense table
    s = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc")
    scores[name] = s
    print(f"{name:>20}: CV ROC AUC {s.mean():.3f} ± {s.std():.3f}")
```

- `DummyClassifier(strategy="prior")` predicts the class shares as probabilities — its AUC is 0.5.
- `ColumnTransformer` returns a sparse matrix when most values are zeros; `HistGradientBoostingClassifier` needs a regular (dense) array, which `sparse_threshold=0` forces.

### 5.5 Final check and error analysis

```python
from sklearn.metrics import roc_auc_score, classification_report

best = make_model(LogisticRegression(max_iter=3000)).fit(X_train, y_train)
prob = best.predict_proba(X_test)[:, 1]
print("Test ROC AUC:", round(roc_auc_score(y_test, prob), 3))
print(classification_report(y_test, (prob >= 0.5).astype(int), target_names=["cash", "credit"]))

results = X_test.assign(prob_credit=prob, actual=y_test.values)
print(results.groupby("pickup_borough")[["prob_credit", "actual"]].mean().round(2))
```

The model is better than chance but far from perfect — honest for pickup-time information only. Looking at predictions by borough shows where it's well **calibrated** (average predicted probability close to the actual share) and where it isn't.

Swap in whichever model scored best in 5.4; logistic regression is shown here because it's quick and its coefficients are easy to inspect.

### 5.6 Save and reuse

```python
import joblib

joblib.dump(best, "taxi_payment_pipeline.joblib")
loaded = joblib.load("taxi_payment_pipeline.joblib")

new_ride = pd.DataFrame([{
    "pickup": pd.Timestamp("2019-03-15 23:40"), "passengers": 2, "color": "green",
    "pickup_zone": "Astoria", "pickup_borough": "Queens", "dropoff_borough": "Queens",
}])
print("P(credit card):", loaded.predict_proba(new_ride)[0, 1].round(3))
```

The saved file contains every step. A custom class like `PickupTimeFeatures` must be **importable** wherever you load the file — in a real project, put it in a module (`features.py`) rather than a notebook.

### Chapter 5 exercises

**Exercise 5.1 — Add a feature.** Add a transformer that creates `same_borough` (1 when pickup and dropoff boroughs match). Put it in the pipeline, rerun the logistic regression CV, and report the change.

**Exercise 5.2 — Tune the best model.** Run a `RandomizedSearchCV` (20 iterations) on the gradient-boosting pipeline over `model__max_depth` (2–8), `model__learning_rate` (0.01–0.2) and `model__max_iter` (100–500), plus `encode__zone__onehot__min_frequency` (5–100). Report the best CV AUC and test AUC.

**Exercise 5.3 — Write the README section.** In five or six plain sentences, describe the model for an operations manager: what it predicts, what information it uses (and deliberately ignores), how good it is compared with guessing, and one way it could be used.

### Chapter 5 quiz

1. Why was `dropoff_borough` kept but `distance` excluded?
2. What does `PickupTimeFeatures.fit` learn?
3. Why might `HistGradientBoostingClassifier` need `sparse_threshold=0`?
4. What does "well calibrated" mean?
5. What must be true for a saved pipeline with a custom transformer to load elsewhere?

### Chapter 5 solutions

**Exercise 5.1**

```python
class SameBorough(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X.copy()
        out["same_borough"] = (out["pickup_borough"] == out["dropoff_borough"]).astype(int)
        return out

encode2 = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
     numeric + ["same_borough"]),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ("zone", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20))]), high_card),
])
model2 = Pipeline([("time", PickupTimeFeatures()), ("same", SameBorough()),
                   ("encode", encode2), ("model", LogisticRegression(max_iter=3000))])
s = cross_val_score(model2, X_train, y_train, cv=skf, scoring="roc_auc")
print(f"With same_borough: {s.mean():.3f} (was {scores['Logistic regression'].mean():.3f})")
```

*Why:* the change is usually small — the one-hot boroughs already carry most of the information, and a linear model just can't combine pickup and dropoff into "same" on its own, so the flag can add a little. Either way, the new feature lives inside the pipeline, so it's applied identically to new data.

**Exercise 5.2**

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

gb = make_model(HistGradientBoostingClassifier(random_state=0))
gb.set_params(encode__sparse_threshold=0)
search = RandomizedSearchCV(gb, {
    "model__max_depth": randint(2, 9),
    "model__learning_rate": uniform(0.01, 0.19),
    "model__max_iter": randint(100, 501),
    "encode__zone__onehot__min_frequency": randint(5, 101),
}, n_iter=20, cv=skf, scoring="roc_auc", random_state=0, n_jobs=-1).fit(X_train, y_train)
print("Best CV AUC:", round(search.best_score_, 3))
print("Test AUC:", round(roc_auc_score(y_test, search.predict_proba(X_test)[:, 1]), 3))
```

*Why:* tuning gains are small here, because the information available at pickup is limited. That's a useful finding in itself: to do much better you'd need new data (like the rider's payment history), not a better model.

**Exercise 5.3** — example:

> This model estimates, at the moment a ride starts, how likely the passenger is to pay by card rather than cash. It uses only what's known at pickup: time and day, taxi color, pickup zone and borough, number of passengers, and destination borough. It deliberately ignores fare, distance and tip, which are only known after the ride. It ranks rides noticeably better than guessing, but it's far from certain — it's best used for planning (for example, how much change drivers should carry in different areas and hours), not for decisions about individual riders. Its accuracy would improve most with new information, such as a rider's past payment choices.

**Quiz answers**

1. A rider can state their destination when the ride starts; distance is only known afterwards.
2. Nothing — it applies a fixed calculation, so `fit` just returns `self`.
3. It needs a dense array, and `ColumnTransformer` returns a sparse matrix when most values are zeros.
4. Predicted probabilities match actual frequencies — of rides given 70%, about 70% really are credit card.
5. The custom class must be importable (defined in a module available in the loading environment).

---

# Course project — Messy Data Cleaning Pipeline

### The brief

A used-car marketplace wants to estimate fair prices for new listings. The data comes straight from user-written listings: wrong types, missing values, impossible numbers, text categories with spelling variants, and dates. Your job is the **pipeline** as much as the model: one reusable object that turns raw listings into price predictions.

### Data

**Used Cars Dataset** (Kaggle, Austin Reese — scraped Craigslist listings, about 426,000 rows and 26 columns: price, year, manufacturer, model, condition, cylinders, fuel, odometer, title status, transmission, drive, size, type, paint color, state, posting date, description and more). Work with a random sample of 50,000 rows to keep things fast.

### Steps

1. **Repo and README** (`used-car-price-pipeline`), problem statement first.
2. **Profile.** Types, missing shares, impossible values (price $0 or $3,000,000,000; odometer of 10 million; year 1900), duplicates. Write each cleaning rule down with the number of rows it affects.
3. **Target.** Decide on a sensible price range, and model `log(price)`.
4. **Strings.** Extract numbers from `cylinders` ("6 cylinders" → 6). Standardize `model` (lower case, strip, first word). Pull a few flags from `description` with regex (for example "new tires", "salvage", "one owner").
5. **Dates.** From `posting_date`, compute listing month, and vehicle age = posting year − year.
6. **Custom transformers.** At least one that learns from training data (for example, median price by manufacturer, as in `GroupRatio`).
7. **Pipeline.** All of the above in one `Pipeline` + `ColumnTransformer`, with imputation strategies chosen per column and explained.
8. **Leakage check.** Go through every column with the question from Chapter 4 (e.g. `id`, `url`, `VIN`?).
9. **Models.** Compare ridge regression, random forest and `HistGradientBoostingRegressor` with CV on RMSE of log price; report test error in dollars and as a percentage.
10. **Save** the pipeline with `joblib`, keep custom classes in `features.py`, and include a `predict.py` that scores a CSV of new listings.

### What "done" looks like

| Area | Done when… |
|---|---|
| Cleaning rules | Every rule written down with rows affected |
| Pipeline | Raw rows in, predictions out; no manual steps outside it |
| Custom transformers | At least one learns from training data only |
| Leakage | Every column checked and the decisions recorded |
| Evaluation | CV comparison plus one final test, in dollars and percent |
| Reuse | `predict.py` works on a CSV of new raw listings |

### Stretch goals

- Write unit tests (`pytest`) for your custom transformers: known input → expected output, and unseen categories don't crash.
- Add a "price check" function that flags listings priced more than 40% above or below the prediction.
- Compare `OneHotEncoder(max_categories=…)` with `TargetEncoder` (scikit-learn 1.3+) for the `model` column.

---

# Cheat sheet

```python
# Inspect
df.dtypes; df.isna().sum(); df.describe().T; df.nunique(); y.value_counts(normalize=True)
pd.to_numeric(s, errors="coerce"); pd.to_datetime(s, errors="coerce")

# Scale
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, FunctionTransformer
FunctionTransformer(np.log1p)

# Encode
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
OrdinalEncoder(categories=[["small", "medium", "large"]])

# Dates and strings
s.dt.hour; s.dt.dayofweek; np.sin(2 * np.pi * hour / 24)
s.str.extract(r"\$([\d,]+)", expand=False); s.str.contains(r"\bOBO\b")

# Custom transformer
class MyStep(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):  ...; return self
    def transform(self, X):    ...; return X_new
```

| Situation | Reach for |
|---|---|
| Skewed money / counts | `np.log1p` (via `FunctionTransformer`) |
| Outliers | `RobustScaler` |
| Bounded values (0–255, %) | `MinMaxScaler` |
| Many rare categories | `min_frequency` / `max_categories` |
| Cyclical time | sine + cosine |
| Numbers hidden in text | `.str.extract` with a regex |
| Statistic learned from data (group medians) | Custom transformer with `fit` |
| Suspiciously good score | Check every feature for leakage |

# Glossary

- **Preprocessing:** everything between raw data and model fitting.
- **Stratified split:** a split that keeps class proportions the same.
- **Class imbalance:** one class much rarer than another.
- **Skew / log transform:** a long tail of large values / a transform that compresses it.
- **Standard / min-max / robust scaling:** mean 0 and std 1 / range 0–1 / median 0 and IQR 1.
- **One-hot / ordinal encoding:** one 0/1 column per level / one number per level in a given order.
- **Cyclical encoding:** representing values on a circle (sine and cosine).
- **Regular expression:** a pattern language for finding text.
- **Transformer:** a scikit-learn object with `fit` and `transform`.
- **Target leakage:** a feature that wouldn't be known at prediction time, often a consequence of the target.
- **Calibration:** whether predicted probabilities match actual frequencies.

**Next:** Course 9 — Machine Learning for Time Series Data in Python.
