# Course 21 — Winning a Kaggle Competition in Python

*Part 5: Big data and competitions · My version of DataCamp's "Winning a Kaggle Competition in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus ongoing time for the live competition project |
| You need | Courses 4, 5, 10, 11 and 12 (trees, XGBoost, feature engineering, validation, tuning) |
| You'll use | pandas, NumPy, scikit-learn, XGBoost, matplotlib |
| You'll finish with | A submission to a live Kaggle Playground competition, with a documented validation and ensembling workflow |

---

## How to use this course

Same structure as before, with four chapters. This is the **capstone of the modeling skills**: everything from the earlier courses, applied under competition pressure. Kaggle competitions are a strict test — you're scored on data you never see, against thousands of people — and the habits they teach (trustworthy validation, leakage paranoia, fast iteration, ensembling) are exactly what makes production models good.

### Setup

```bash
pip install pandas numpy scikit-learn xgboost matplotlib
pip install kaggle      # the Kaggle command-line tool, for the project
```

### Data: a simulated competition

Real Kaggle data needs an account and an internet download, so Chapter 1 generates a complete competition — **"Store Item Demand"** — modeled on real retail forecasting competitions:

- **`train.csv`** — daily unit sales for 30 items in 7 stores, January 2022 to December 2024 (about 230,000 rows), with promotion flags and local temperature.
- **`test.csv`** — the same columns for January–March 2025, **without sales**. You predict them.
- **`sample_submission.csv`** — the format Kaggle expects.
- **`solution.csv`** — the hidden answers, split into a **public** part (30%) and a **private** part (70%), exactly like a real leaderboard. You'll use it only to score submissions, through a `score_submission` function, never to train.

The metric is **RMSLE** (root mean squared logarithmic error), used by many sales competitions.

### Learning goals

By the end of this course you can:

- Explain how competitions work: public vs. private leaderboards, submissions, and overfitting to the public board.
- Understand a competition's **metric** and optimize for it directly.
- Build **local validation** you can trust: K-fold, stratified, group and time-based splits.
- Engineer features for tabular data: arithmetic, dates, lags, categorical encodings including **out-of-fold target encoding**, and missing values.
- Build baselines, tune XGBoost, and combine models with **blending** and **stacking**.
- Choose your final submissions wisely.

---

# Chapter 1 — Kaggle competitions process

### 1.1 How a competition works

1. The host publishes **training data** (with the target), **test data** (without it) and a **metric**.
2. You build models and **submit** predictions for the test set — usually a few submissions per day.
3. Kaggle scores each submission on part of the test set and shows the result on the **public leaderboard**.
4. When the competition ends, the final ranking uses the **private leaderboard** — the rest of the test set, never shown during the competition. You pick (usually two) final submissions to be scored there.

The private leaderboard exists to punish **overfitting to the public board**: people who tweak models to climb the public ranking often fall ("shake-up") when the private scores appear.

### 1.2 Generate the competition

Run once:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(2024)
dates = pd.date_range("2022-01-01", "2025-03-31", freq="D")
n_stores, n_items = 7, 30
store_level = rng.uniform(0.6, 1.4, n_stores)
item_level = rng.lognormal(0, 0.5, n_items)
item_season = rng.uniform(0, 0.5, n_items)              # how seasonal each item is
item_peak = rng.uniform(0, 2 * np.pi, n_items)          # when in the year it peaks
weekday_effect = np.array([0.85, 0.8, 0.85, 0.9, 1.05, 1.3, 1.25])   # Mon..Sun

grid = pd.MultiIndex.from_product([dates, range(1, n_stores + 1), range(1, n_items + 1)],
                                  names=["date", "store", "item"]).to_frame(index=False)
d, s, i = grid["date"], grid["store"].to_numpy() - 1, grid["item"].to_numpy() - 1
doy = d.dt.dayofyear.to_numpy()
years = ((d - dates[0]).dt.days / 365.25).to_numpy()

grid["onpromotion"] = (rng.random(len(grid)) < 0.06).astype(int)
store_temp_base = rng.uniform(50, 75, n_stores)
temp = store_temp_base[s] - 20 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 6, len(grid))
grid["temperature"] = temp.round(1)

mean = (18 * store_level[s] * item_level[i]
        * weekday_effect[d.dt.dayofweek.to_numpy()]
        * (1 + item_season[i] * np.sin(2 * np.pi * doy / 365 + item_peak[i]))
        * (1 + 0.12 * years)                                  # growth
        * np.where(grid["onpromotion"] == 1, 1.6, 1.0)
        * (1 + 0.004 * np.clip(temp - 70, 0, None) * (i % 3 == 0))   # some items sell more when hot
        * np.where((d.dt.month == 12) & (d.dt.day.between(15, 24)), 1.35, 1.0))  # pre-holiday rush
# slow-drifting local demand (a competitor opens, a neighborhood grows): AR(1) on the log scale per store-item
shock = np.zeros((len(dates), n_stores * n_items))
eps = rng.normal(0, 0.02, shock.shape)
for day in range(1, len(dates)):
    shock[day] = 0.99 * shock[day - 1] + eps[day]
mean = mean * np.exp(shock.ravel())             # rows are ordered date → store → item, matching the grid
grid["sales"] = rng.poisson(mean)

missing = rng.random(len(grid)) < 0.04                      # broken weather feed on some days
grid.loc[missing, "temperature"] = np.nan
grid.insert(0, "id", np.arange(len(grid)))

train = grid[grid["date"] < "2025-01-01"].copy()
test = grid[grid["date"] >= "2025-01-01"].copy()
solution = test[["id", "sales"]].copy()
solution["Usage"] = np.where(rng.random(len(solution)) < 0.3, "Public", "Private")

train.to_csv("train.csv", index=False)
test.drop(columns="sales").to_csv("test.csv", index=False)
test[["id"]].assign(sales=0).to_csv("sample_submission.csv", index=False)
solution.to_csv("solution.csv", index=False)
print("train", train.shape, " test", test.shape)
```

The sales are simulated with patterns real retail data has: store and item size, weekday rhythm, item-specific yearly seasonality, growth, promotions, a hot-weather effect for some items, a pre-holiday rush, and slow local drifts in demand that make recent sales informative.

### 1.3 Explore train and test

```python
train = pd.read_csv("train.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])
print(train.head(3)); print(test.head(3))
print("train dates:", train["date"].min().date(), "→", train["date"].max().date())
print("test dates: ", test["date"].min().date(), "→", test["date"].max().date())
print("columns only in train:", set(train.columns) - set(test.columns))
print(train["sales"].describe().round(1))
```

First questions in any competition: What's the target? Which columns exist in test? How are train and test split — randomly, or by time, store or customer? Here the test set is the **future** — three months after the training data ends. That one fact shapes the whole validation strategy (Chapter 2).

### 1.4 The scorer

Kaggle scores submissions on its servers. Here, this function plays that role:

```python
def rmsle(y_true, y_pred):
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

def score_submission(path):
    sub = pd.read_csv(path)
    sol = pd.read_csv("solution.csv")
    assert len(sub) == len(sol) and set(sub["id"]) == set(sol["id"]), "wrong ids or row count"
    assert (sub["sales"] >= 0).all(), "negative predictions"
    m = sol.merge(sub, on="id", suffixes=("_true", "_pred"))
    pub = m[m["Usage"] == "Public"]; prv = m[m["Usage"] == "Private"]
    return round(rmsle(pub["sales_true"], pub["sales_pred"]), 5), round(rmsle(prv["sales_true"], prv["sales_pred"]), 5)
```

It checks the format like Kaggle does and returns (public, private) scores. **Discipline:** during the course, act as if you can only see the public number.

### 1.5 A first submission

Always start with the simplest possible submission — it tests your whole pipeline end to end:

```python
sub = pd.read_csv("sample_submission.csv")
sub["sales"] = train["sales"].mean()
sub.to_csv("sub_mean.csv", index=False)
print("global mean  public/private:", score_submission("sub_mean.csv"))

means = train.groupby(["store", "item"])["sales"].mean().rename("sales").reset_index()
sub2 = test[["id", "store", "item"]].merge(means, on=["store", "item"], how="left")[["id", "sales"]]
sub2.to_csv("sub_store_item_mean.csv", index=False)
print("store-item mean public/private:", score_submission("sub_store_item_mean.csv"))
```

Merging on keys (not relying on row order) and checking row counts prevents the most common submission bug: predictions attached to the wrong rows.

### 1.6 Overfitting to the public leaderboard

Imagine 20 competitors all submitting essentially the same model plus small random differences — like tweaking random seeds and keeping whatever scores best publicly:

```python
base = sub2.copy()
scores = []
for k in range(20):
    noisy = base.copy()
    noisy["sales"] = base["sales"] * np.exp(np.random.default_rng(k).normal(0, 0.15, len(base)))
    noisy.to_csv("sub_noisy.csv", index=False)
    scores.append((k, *score_submission("sub_noisy.csv")))
board = pd.DataFrame(scores, columns=["seed", "public", "private"])
board["public_rank"] = board["public"].rank().astype(int)
board["private_rank"] = board["private"].rank().astype(int)
print(board.sort_values("public").head(6))
print("rank correlation:", round(board["public_rank"].corr(board["private_rank"], method="spearman"), 2))
```

All 20 submissions are equally good by construction, yet the public board ranks them — and the private board reshuffles them. In my run the public winner came 9th of 20 privately, and the rank correlation between the boards was slightly *negative* (about −0.2). Differences in the 4th decimal place of a public score are often noise. That's why you trust **local validation** over small public-board gains.

### Chapter 1 exercises

**Exercise 1.1 — Train vs. test distributions.** Compare train and test: date ranges, store and item sets, promotion rate, temperature distribution and missing-temperature rate. Is anything in test unseen in train?

**Exercise 1.2 — Weekday-aware baseline.** Improve the baseline: predict each store-item-weekday's mean sales over **2024 only**. Score it. Why might using only recent data help?

```python
recent = train[train["date"] >= "2024-01-01"].assign(weekday=lambda d: d["date"].dt.dayofweek)
# TODO: group means by store, item, weekday; merge onto test (with a weekday column); score
```

**Exercise 1.3 — The metric matters.** The metric is RMSLE. For a store-item with daily sales of 2, 5, 40 (say), which constant minimizes RMSE — and which minimizes RMSLE? Compute both numerically, then explain why RMSLE favors the geometric-mean-like value.

### Chapter 1 quiz

1. What's the difference between the public and private leaderboards?
2. Why make a trivial first submission?
3. Why merge predictions onto the test ids rather than relying on row order?
4. What's "shake-up", and what causes it?
5. What does the test-set date range tell you about how to validate?

### Chapter 1 solutions

**Exercise 1.1**

```python
for name, df in [("train", train), ("test", test)]:
    print(f"{name}: stores {df['store'].nunique()}, "
          f"items {df['item'].nunique()}, promo rate {df['onpromotion'].mean():.3f}, "
          f"temp mean {df['temperature'].mean():.1f}, temp missing {df['temperature'].isna().mean():.3f}")
print("unseen store-items in test:",
      len(set(zip(test["store"], test["item"])) - set(zip(train["store"], train["item"]))))
```

*Why:* the same stores and items appear in both, promotions and missing-data rates match, but test temperatures are lower — it's winter (January–March), while train averages over full years. A model must learn seasonal effects from previous winters. Checking these things early catches nasty surprises, such as new stores in test that no model has seen.

**Exercise 1.2**

```python
recent = train[train["date"] >= "2024-01-01"].assign(weekday=lambda d: d["date"].dt.dayofweek)
wmeans = recent.groupby(["store", "item", "weekday"])["sales"].mean().rename("sales").reset_index()
t = test.assign(weekday=test["date"].dt.dayofweek)
sub3 = t[["id", "store", "item", "weekday"]].merge(wmeans, on=["store", "item", "weekday"], how="left")[["id", "sales"]]
sub3.to_csv("sub_weekday_2024.csv", index=False)
print("public/private:", score_submission("sub_weekday_2024.csv"))
```

*Why:* it scores about 0.33 against 0.38 for the plain store-item mean. The weekday rhythm is strong, so splitting by weekday removes a lot of error. Using only 2024 adapts to growth: three-year averages are dragged down by 2022, when sales were lower. Simple, well-reasoned baselines like this are hard to beat by much — and they're your safety net.

**Exercise 1.3**

```python
vals = np.array([2, 5, 40])
cands = np.linspace(0.5, 40, 4000)
rmse_best = cands[np.argmin([np.sqrt(np.mean((vals - c) ** 2)) for c in cands])]
rmsle_best = cands[np.argmin([np.sqrt(np.mean((np.log1p(vals) - np.log1p(c)) ** 2)) for c in cands])]
print(f"RMSE-optimal {rmse_best:.2f} (mean {vals.mean():.2f})   RMSLE-optimal {rmsle_best:.2f} "
      f"(exp(mean(log1p))-1 = {np.expm1(np.log1p(vals).mean()):.2f})")
```

*Why:* RMSE is minimized by the arithmetic mean (about 15.7), which is pulled up by the 40. RMSLE works on log1p values, so it's minimized by `expm1(mean(log1p(y)))` — about 8.0 — half as much. RMSLE penalizes relative errors, so it cares as much about predicting 2 vs. 4 as 20 vs. 40. The practical trick: **train on `log1p(sales)` with ordinary squared error**, then `expm1` the predictions — that optimizes RMSLE directly.

**Quiz answers**

1. The public board scores part of the test set during the competition; the private board scores the rest at the end and decides the final ranking.
2. It tests the whole pipeline — reading, predicting, file format, submission — and gives a baseline score.
3. Row order can change during merges and sorting; joining on ids guarantees each prediction belongs to the right row.
4. Big rank changes between public and private boards, caused by people overfitting to the noisy public score.
5. The test is the future, so validation must also predict a later period from an earlier one.

---

# Chapter 2 — Dive into the competition

### 2.1 Understand the metric

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

train = pd.read_csv("train.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])

def rmsle(y_true, y_pred):
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

print("RMSLE of predicting 10 when truth is 5:  ", round(rmsle(np.array([5]), np.array([10])), 3))
print("RMSLE of predicting 110 when truth is 105:", round(rmsle(np.array([105]), np.array([110])), 3))
print("RMSLE of predicting 2 when truth is 1:   ", round(rmsle(np.array([1]), np.array([2])), 3))
```

The same 5-unit error costs far more on a small item than on a big one. So errors on slow-moving items dominate the score — models must get the small numbers right.

### 2.2 Exploratory data analysis

EDA for a competition is targeted: find structure the model should capture, and anything odd.

```python
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
train.groupby("date")["sales"].sum().rolling(7).mean().plot(ax=ax[0, 0], title="total daily sales (7-day avg)")
train.groupby(train["date"].dt.dayofweek)["sales"].mean().plot.bar(ax=ax[0, 1], title="mean sales by weekday (0=Mon)")
train.groupby("onpromotion")["sales"].mean().plot.bar(ax=ax[1, 0], title="mean sales: promo vs not")
np.log1p(train["sales"]).hist(bins=50, ax=ax[1, 1]); ax[1, 1].set_title("log1p(sales)")
plt.tight_layout(); plt.show()

print("promo lift:", round(train.loc[train.onpromotion == 1, "sales"].mean() / train.loc[train.onpromotion == 0, "sales"].mean(), 2))
yearly = train.groupby(train["date"].dt.year)["sales"].mean()
print("mean sales by year:", yearly.round(2).to_dict())
```

What you should see: an upward trend, a strong weekend effect, a big promotion lift, a December spike, and a log-sales distribution that's much better behaved than raw sales. Each is a feature idea.

### 2.3 Local validation

Your local validation score must **predict the private leaderboard**. If it does, you can iterate quickly and ignore the noisy public board. The rule: **make validation mimic how train and test were split.**

| How test differs from train | Validation scheme |
|---|---|
| Random rows | `KFold` |
| Random rows, imbalanced classification | `StratifiedKFold` |
| Different groups (customers, patients, stores) | `GroupKFold` |
| Later in time | Time-based split: train on the past, validate on the following period |

Here the test is the three months after training ends. So: hold out the **last three months of the training data** (October–December 2024) and train on everything before.

```python
cut = pd.Timestamp("2024-10-01")
tr = train[train["date"] < cut]
va = train[train["date"] >= cut]
print(f"train {len(tr):,} rows to {tr['date'].max().date()}, validate {len(va):,} rows {va['date'].min().date()} → {va['date'].max().date()}")
```

A single holdout is noisy, so add more **time folds** — each predicting a later three-month window from everything before it:

```python
def time_folds(df, starts=("2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"), months=3):
    for s in starts:
        s = pd.Timestamp(s); e = s + pd.DateOffset(months=months)
        yield df.index[df["date"] < s], df.index[(df["date"] >= s) & (df["date"] < e)]

for k, (tr_idx, va_idx) in enumerate(time_folds(train)):
    print(f"fold {k}: train to {train.loc[tr_idx, 'date'].max().date()}, "
          f"validate {train.loc[va_idx, 'date'].min().date()} → {train.loc[va_idx, 'date'].max().date()}")
```

This is scikit-learn's `TimeSeriesSplit` idea (Course 11) with folds aligned to calendar quarters and the test horizon.

### 2.4 Why random K-fold would lie

Compare a model validated the wrong way (random K-fold) and the right way:

```python
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

def basic_features(df):
    out = pd.DataFrame({"store": df["store"], "item": df["item"], "onpromotion": df["onpromotion"],
                        "dayofweek": df["date"].dt.dayofweek, "dayofyear": df["date"].dt.dayofyear,
                        "year": df["date"].dt.year})
    return out

X, y = basic_features(train), np.log1p(train["sales"])
params = dict(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8, n_jobs=2, random_state=0)

random_scores = []
for tr_idx, va_idx in KFold(4, shuffle=True, random_state=0).split(X):
    m = XGBRegressor(**params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
    random_scores.append(rmsle(train["sales"].iloc[va_idx], np.expm1(m.predict(X.iloc[va_idx])).clip(0)))

time_scores = []
for tr_idx, va_idx in time_folds(train):
    m = XGBRegressor(**params).fit(X.loc[tr_idx], y.loc[tr_idx])
    time_scores.append(rmsle(train.loc[va_idx, "sales"], np.expm1(m.predict(X.loc[va_idx])).clip(0)))

print("random K-fold RMSLE:", np.round(random_scores, 4), " mean", round(np.mean(random_scores), 4))
print("time folds RMSLE:   ", np.round(time_scores, 4), " mean", round(np.mean(time_scores), 4))
```

Random folds score about 0.255; time folds about 0.284 (with the earliest fold, trained on just two years, the worst). Random folds let the model see days **on both sides** of each validation day — including the slow local demand drift around that day — so it interpolates; the test set asks it to **extrapolate** into the future. In Exercise 2.3 you'll check which estimate is closer to the real leaderboard.

Note `y = log1p(sales)`: training with squared error on log sales optimizes RMSLE (Chapter 1's exercise), and `expm1(...).clip(0)` converts back and removes impossible negative values.

### Chapter 2 exercises

**Exercise 2.1 — Where does the error come from?** Using the last time fold, compute RMSLE separately for slow items (the slowest third of items by mean daily sales) and the rest. Which group contributes more error per row?

**Exercise 2.2 — GroupKFold.** Suppose the test set were instead **new stores** that never appear in train. Write a validation loop with `GroupKFold(n_splits=7)` grouped by store, using `basic_features`. How does the score compare with the time folds — and should `store` stay a feature in that scenario?

```python
from sklearn.model_selection import GroupKFold
# TODO: GroupKFold by train["store"]; same params; collect RMSLE per fold
```

**Exercise 2.3 — Does validation predict the leaderboard?** Train the basic model on all of `train`, predict `test`, write a submission and score it. Which local score — random K-fold or time folds — was closer to the private score?

### Chapter 2 quiz

1. Why does RMSLE punish errors on small values more than on large ones?
2. What's the main rule for choosing a validation scheme?
3. When should you use `GroupKFold`?
4. Why does random K-fold give an optimistic score on this data?
5. Why train on `log1p(sales)`?

### Chapter 2 solutions

**Exercise 2.1**

```python
tr_idx, va_idx = list(time_folds(train))[-1]
m = XGBRegressor(**params).fit(X.loc[tr_idx], y.loc[tr_idx])
va = train.loc[va_idx].assign(pred=np.expm1(m.predict(X.loc[va_idx])).clip(0))
item_mean = train.groupby("item")["sales"].mean()
va["slow"] = va["item"].map(item_mean < item_mean.quantile(1 / 3))      # slowest third of items
for slow, g in va.groupby("slow"):
    sq = ((np.log1p(g["pred"]) - np.log1p(g["sales"])) ** 2)
    print(f"{'slow' if slow else 'fast'} items: rows {len(g):>6}, RMSLE {np.sqrt(sq.mean()):.4f}, "
          f"share of total squared log error {sq.sum() / ((np.log1p(va['pred']) - np.log1p(va['sales'])) ** 2).sum():.2f}")
```

*Why:* the slowest third of items has an RMSLE of about 0.32 against 0.26 for the rest: they're a third of the rows but about 44% of the squared log error. Their sales are small counts with lots of relative noise (selling 1 instead of 3 is a big log error), so they contribute more error per row than their share of rows. Some of that noise is unavoidable — Poisson randomness — so don't chase it endlessly.

**Exercise 2.2**

```python
from sklearn.model_selection import GroupKFold
group_scores = []
for tr_idx, va_idx in GroupKFold(n_splits=7).split(X, y, groups=train["store"]):
    m = XGBRegressor(**params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
    group_scores.append(rmsle(train["sales"].iloc[va_idx], np.expm1(m.predict(X.iloc[va_idx])).clip(0)))
print("GroupKFold by store:", np.round(group_scores, 3), " mean", round(np.mean(group_scores), 4))
```

*Why:* each fold holds out one whole store. The model has never seen that store's sales level, so errors are much larger — a mean around 0.43, with one store above 0.7 (its sales level is furthest from the others) — and the `store` feature becomes useless (an unseen ID tells the model nothing; it just applies some other store's split). In a new-store scenario you'd replace the ID with store **characteristics** (size, location, type). The validation scheme follows the problem, and so does the feature set.

**Exercise 2.3**

```python
def score_submission(path):
    sub = pd.read_csv(path); sol = pd.read_csv("solution.csv")
    m = sol.merge(sub, on="id", suffixes=("_true", "_pred"))
    pub, prv = m[m["Usage"] == "Public"], m[m["Usage"] == "Private"]
    return round(rmsle(pub["sales_true"], pub["sales_pred"]), 5), round(rmsle(prv["sales_true"], prv["sales_pred"]), 5)

full = XGBRegressor(**params).fit(X, y)
pd.DataFrame({"id": test["id"], "sales": np.expm1(full.predict(basic_features(test))).clip(0)}) \
  .to_csv("sub_basic_xgb.csv", index=False)
print("public/private:", score_submission("sub_basic_xgb.csv"))
print("random K-fold estimate:", round(np.mean(random_scores), 4), "  time-fold estimate:", round(np.mean(time_scores), 4))
```

*Why:* the private score is about 0.297. The time-fold estimate (0.284) is close; random K-fold (0.255) was far too optimistic. The private score is even a little worse than the time folds because the final model forecasts 90 days past the last known sales, and the local drift has three months to wander. A competitor trusting random K-fold would think every tweak that improves interpolation helps — and get a nasty surprise at the end. Validation that matches the leaderboard is the single most valuable thing in a competition.

**Quiz answers**

1. It compares logs, so it measures relative error: 5 vs. 10 is a doubling; 105 vs. 110 is under 5%.
2. Mimic the way train and test were split.
3. When test rows come from groups (customers, stores, patients) not seen in training, or when rows within a group are strongly related.
4. Validation days are surrounded by training days, so the model interpolates instead of forecasting.
5. Squared error on log1p values is exactly what RMSLE measures, so the model optimizes the competition metric.

---

# Chapter 3 — Feature engineering

### 3.1 The feature workflow

Feature engineering is where most competitions are won. The loop: idea → feature → **validate** → keep or drop. Every feature is judged by the time-fold score, not by intuition. To keep it fast, use one strong fold (the last quarter) for quick checks and all folds for decisions.

```python
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

train = pd.read_csv("train.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])
full = pd.concat([train, test], ignore_index=True)        # engineer train and test features together
is_test = full["sales"].isna()

def rmsle(y_true, y_pred):
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

params = dict(n_estimators=400, max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
              n_jobs=2, random_state=0)

def quick_score(features):
    """Train on data before 2024-10-01, validate on Oct–Dec 2024."""
    tr = full[~is_test & (full["date"] < "2024-10-01")]
    va = full[~is_test & (full["date"] >= "2024-10-01")]
    m = XGBRegressor(**params).fit(tr[features], np.log1p(tr["sales"]))
    return rmsle(va["sales"], np.expm1(m.predict(va[features])).clip(0))
```

Concatenating train and test means every feature is computed the same way for both — a frequent source of bugs otherwise. It's safe for features that don't use the target; target-based features need care (section 3.5).

### 3.2 Date features

```python
full["dayofweek"] = full["date"].dt.dayofweek
full["dayofyear"] = full["date"].dt.dayofyear
full["month"] = full["date"].dt.month
full["year"] = full["date"].dt.year
full["is_weekend"] = (full["dayofweek"] >= 5).astype(int)
full["days_since_start"] = (full["date"] - full["date"].min()).dt.days
full["doy_sin"] = np.sin(2 * np.pi * full["dayofyear"] / 365.25)
full["doy_cos"] = np.cos(2 * np.pi * full["dayofyear"] / 365.25)
full["pre_holiday"] = ((full["month"] == 12) & full["date"].dt.day.between(15, 24)).astype(int)

base = ["store", "item", "onpromotion", "dayofweek", "dayofyear", "year"]
dated = base + ["month", "is_weekend", "days_since_start", "doy_sin", "doy_cos", "pre_holiday"]
print(f"basic date parts: {quick_score(base):.4f}   richer date features: {quick_score(dated):.4f}")
```

- `days_since_start` lets the model see the trend as a smooth number rather than three year values. Trees can't extrapolate beyond the training range (Course 4), though, so trend handling also needs the lag features below.
- Sine/cosine of the day of the year make December 31 and January 1 neighbors (Course 9).
- `pre_holiday` encodes domain knowledge directly — the model would otherwise need many splits to find a 10-day window.

### 3.3 Lag and aggregate features — and the horizon trap

In forecasting, the strongest features are usually **past sales**: last week, last year. But the test covers January–March 2025 and training ends December 31, 2024. Sales from 7 days before March 15 **don't exist** at prediction time. Any lag shorter than the forecast horizon (90 days) is leakage that will vanish in the test set.

A lag of **364 days** (52 weeks — same weekday last year) is safe:

```python
full = full.sort_values(["store", "item", "date"]).reset_index(drop=True)
is_test = full["sales"].isna()
g = full.groupby(["store", "item"])["sales"]
full["lag_364"] = g.shift(364)
full["lag_364_roll28"] = g.transform(lambda s: s.shift(364).rolling(28, min_periods=7).mean())
full["lag_91_roll91"] = g.transform(lambda s: s.shift(91).rolling(91, min_periods=30).mean())   # recent level, still ≥ horizon

lagged = dated + ["lag_364", "lag_364_roll28", "lag_91_roll91"]
print(f"with safe lags: {quick_score(lagged):.4f}")
print("test rows missing lag_91_roll91:", int(full.loc[is_test, "lag_91_roll91"].isna().sum()))
```

- `shift(364)` takes the value from 364 rows earlier **within each store-item** — rows are one per day, so that's 364 days.
- `lag_91_roll91` is the average of the 91 days ending 91 days before each row. The test period is exactly 90 days, so even the last test day (March 31) only needs sales up to December 31 — always available.
- The first year of training has no `lag_364`; XGBoost handles missing values natively (Course 5).

The result is a surprise: the quick score gets **worse** (about 0.269 → 0.280). Why? Demand in each store-item drifts slowly (Chapter 1's simulation has a local drift that stays correlated for months but not for a year). Last year's level is a misleading guide to this year's, and the trees happily split on it. `lag_91_roll91` is closer in time but still about three months stale. Reasonable-sounding features can hurt — only validation decides. We'll keep them in the lists for now so Exercise 3.1 can measure their effect alongside the others, and drop them from the final feature set in section 3.7.

### 3.4 Categorical encoding

`store` and `item` are numbers, but they're **categories** — item 30 isn't "more" than item 2. Options (Courses 8 and 10):

- **Label encoding** (what we have): fine for trees, which can isolate any ID with enough splits.
- **One-hot encoding**: one column per category — good for linear models, wasteful for trees with many categories.
- **Frequency encoding**: replace a category with how often it appears.
- **Target (mean) encoding**: replace a category with the average target for that category. Very powerful — and dangerous.

```python
full["store_item"] = full["store"] * 100 + full["item"]                     # interaction ID: 210 combinations
full["store_item_freq"] = full.groupby("store_item")["store_item"].transform("count")
print(full[["store", "item", "store_item", "store_item_freq"]].drop_duplicates("store_item").head(3))
```

### 3.5 Target encoding without leakage

If you compute each store-item's mean log sales on the full training data and use it as a feature, every training row's own target is included in its feature value — the model sees a blurred version of the answer. **Out-of-fold (OOF)** target encoding fixes that: each row's encoding is computed from other folds only.

For forecasting, the natural "other fold" is the **past**: encode each row using data from before its validation period. Here's a general OOF encoder, then its time-aware use:

```python
def target_encode(train_part, apply_part, col, target, smoothing=20):
    """Mean of target per category in train_part, smoothed toward the global mean, mapped onto apply_part."""
    global_mean = train_part[target].mean()
    stats = train_part.groupby(col)[target].agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + global_mean * smoothing) / (stats["count"] + smoothing)
    return apply_part[col].map(smooth).fillna(global_mean)

full["log_sales"] = np.log1p(full["sales"])
cut = pd.Timestamp("2024-10-01")
full["si_dow"] = full["store_item"] * 10 + full["dayofweek"]          # store-item-weekday: 1,470 categories
full["te_store_item_dow"] = np.nan
before = full[~is_test & (full["date"] < cut)]

# validation rows: encode from data before the cut; training rows: from earlier data within train (expanding)
from sklearn.model_selection import KFold
tr_mask = ~is_test & (full["date"] < cut)
oof = pd.Series(np.nan, index=full.index)
for a, b in KFold(5, shuffle=True, random_state=0).split(full[tr_mask]):
    ia, ib = full[tr_mask].index[a], full[tr_mask].index[b]
    oof.loc[ib] = target_encode(full.loc[ia], full.loc[ib], "si_dow", "log_sales")
full.loc[tr_mask, "te_store_item_dow"] = oof[tr_mask]
full.loc[~tr_mask, "te_store_item_dow"] = target_encode(before, full[~tr_mask], "si_dow", "log_sales")

encoded = lagged + ["store_item", "store_item_freq", "te_store_item_dow"]
print(f"with OOF target encoding: {quick_score(encoded):.4f}")
```

On this single fold the encoding barely changes the score (it's about 0.280 with or without) — trees can already isolate each store-item from the IDs. Target encoding pays off most with **many** categories (thousands of products or customers), where trees would need too many splits. Differences of a few thousandths on one fold are within noise; confirm on all folds before deciding.

- **Smoothing** blends each category's mean with the global mean, weighted by how many rows the category has — rare categories get pulled toward the global mean, so their noisy averages don't mislead the model.
- Inside the training period, K-fold OOF encoding means no row's own target is used for its own feature.
- Rows after the cut (validation and test) are encoded from training-period data only.
- For the final model (trained on all of 2022–2024), you recompute the same way with the cut at 2025-01-01 — the helper in section 3.7 does that.

In Exercise 3.2 you'll see what happens with the naive, leaky version.

### 3.6 Missing data

```python
print("missing temperature:", round(full["temperature"].isna().mean(), 3))
full["temp_missing"] = full["temperature"].isna().astype(int)
full["temp_filled"] = full.groupby(["store", "month"])["temperature"].transform(lambda s: s.fillna(s.median()))
full["hot"] = np.clip(full["temp_filled"] - 70, 0, None)

with_temp = encoded + ["temperature", "temp_missing", "hot"]
print(f"with temperature features: {quick_score(with_temp):.4f}")
```

Options for missing values (Course 10):

- **Leave them** — XGBoost and LightGBM learn which way to send missing values at each split.
- **Fill** with a group statistic (here: the store's median temperature for that month — much better than a global mean).
- **Flag** them with an indicator column — sometimes missingness itself is informative (a broken sensor on storm days, for example).

The `hot` feature encodes the idea from EDA that some items sell more above 70°F — a hinge feature a linear model could use, and a hint for the trees.

### 3.7 Save the final feature set

Package everything for Chapter 4, recomputing the target encoding with the cut at the test start so the final model can use all training data:

```python
def add_target_encoding(df, cut, col="si_dow", n_splits=5):
    df = df.copy()
    is_tr = df["sales"].notna() & (df["date"] < cut)
    te = pd.Series(np.nan, index=df.index)
    for a, b in KFold(n_splits, shuffle=True, random_state=0).split(df[is_tr]):
        ia, ib = df[is_tr].index[a], df[is_tr].index[b]
        te.loc[ib] = target_encode(df.loc[ia], df.loc[ib], col, "log_sales")
    te.loc[~is_tr] = target_encode(df[is_tr], df[~is_tr], col, "log_sales")
    return te

full["te_final"] = add_target_encoding(full, pd.Timestamp("2025-01-01"))
full["te_valid"] = full["te_store_item_dow"]
LAGS = ["lag_364", "lag_364_roll28", "lag_91_roll91"]
FEATURES = [f for f in with_temp if f != "te_store_item_dow" and f not in LAGS]   # lags hurt: see 3.3 and Exercise 3.1
full.to_parquet("features.parquet", index=False)
pd.Series(FEATURES).to_csv("feature_list.csv", index=False)
print(len(FEATURES), "features + target encoding saved")
```

The lag columns stay in the file (the linear model in Chapter 4 can use them) but not in `FEATURES`. Two encodings are saved: `te_valid` (cut at 2024-10-01) for validation experiments, and `te_final` (cut at 2025-01-01) for the final model. Mixing them up is exactly the kind of leak that inflates validation scores.

### Chapter 3 exercises

**Exercise 3.1 — Feature ablation.** Starting from `with_temp`, drop one group at a time — date extras, lags, encodings, temperature — and record the quick score. Which group matters most?

```python
groups = {"date extras": ["month", "is_weekend", "days_since_start", "doy_sin", "doy_cos", "pre_holiday"],
          "lags": ["lag_364", "lag_364_roll28", "lag_91_roll91"],
          "encodings": ["store_item", "store_item_freq", "te_store_item_dow"],
          "temperature": ["temperature", "temp_missing", "hot"]}
# TODO: for each group, quick_score(with_temp minus that group)
```

**Exercise 3.2 — Leaky target encoding.** Compute the target encoding naively — the mean log sales per `si_dow` over **all** rows before the cut, including each row's own target, with no smoothing — and use it instead of the OOF version. Compare: (a) training-set RMSLE, (b) quick validation score. Explain what you see.

**Exercise 3.3 — The horizon trap.** Add `lag_7` (sales 7 days earlier) and compute the quick score. Then count how many **test** rows have a non-missing `lag_7`. Why is the validation improvement fake — and how would you make the validation honest?

### Chapter 3 quiz

1. Why concatenate train and test for feature engineering, and when is that unsafe?
2. Why can't you use a 7-day lag here?
3. What does smoothing do in target encoding?
4. What's out-of-fold target encoding, and why is it needed?
5. Name three ways to handle missing values.

### Chapter 3 solutions

**Exercise 3.1**

```python
groups = {"date extras": ["month", "is_weekend", "days_since_start", "doy_sin", "doy_cos", "pre_holiday"],
          "lags": ["lag_364", "lag_364_roll28", "lag_91_roll91"],
          "encodings": ["store_item", "store_item_freq", "te_store_item_dow"],
          "temperature": ["temperature", "temp_missing", "hot"]}
print(f"all features: {quick_score(with_temp):.4f}")
for name, cols in groups.items():
    print(f"without {name:<12}: {quick_score([f for f in with_temp if f not in cols]):.4f}")
```

*Why:* you'll see roughly: all features 0.278; without date extras 0.288; without encodings 0.282; without temperature 0.280; without lags **0.272**. The date extras matter most (seasonality, holidays, trend). Removing the lags **improves** the score — confirming section 3.3 — so they're out. Encodings and temperature help by a few thousandths, which on one fold is close to noise; on all four time folds you'd keep a feature only if it helps consistently. Ablation also reveals interactions: a feature's value depends on what else is in the model.

**Exercise 3.2**

```python
naive = full[~is_test & (full["date"] < cut)].groupby("si_dow")["log_sales"].mean()
full["te_naive"] = full["si_dow"].map(naive)
leaky = [f for f in with_temp if f != "te_store_item_dow"] + ["te_naive"]
tr = full[~is_test & (full["date"] < cut)]
for name, feats in [("OOF", with_temp), ("naive", leaky)]:
    m = XGBRegressor(**params).fit(tr[feats], np.log1p(tr["sales"]))
    train_score = rmsle(tr["sales"], np.expm1(m.predict(tr[feats])).clip(0))
    print(f"{name:>5}: train RMSLE {train_score:.4f}   validation {quick_score(feats):.4f}")
```

*Why:* the naive version fits the training data slightly better (train RMSLE about 0.2225 vs 0.2240) and validates worse (about 0.281 vs 0.278) — the signature of leakage, though mild. Each `si_dow` group has around 140 training rows, so including one row's own target shifts its mean only slightly. With **rare** categories (a customer with 3 rows, say), the naive encoding nearly contains the answer: training error collapses while validation gets worse. OOF encoding with smoothing is the safe default because you rarely know in advance how bad the leak will be.

**Exercise 3.3**

```python
full["lag_7"] = full.groupby(["store", "item"])["sales"].shift(7)
print(f"with lag_7: {quick_score(with_temp + ['lag_7']):.4f}   without: {quick_score(with_temp):.4f}")
print("test rows with lag_7 available:", int(full.loc[is_test, "lag_7"].notna().sum()), "of", int(is_test.sum()))
```

*Why:* `lag_7` improves the quick score from about 0.278 to 0.269 — the best single improvement in the chapter, because last week's sales track the slow local drift that a year-old lag misses. But in the test set only 1,470 of 18,900 rows (the first 7 days of January, using late-December sales) have it; after that it's missing, because the sales it would use are the very thing you're predicting. The validation was dishonest because it gave the model information the test won't have. The fix: in validation, **mask** any feature that uses data after the validation start (compute lags from data truncated at the cut), so validation sees exactly what the test sees.

**Quiz answers**

1. It guarantees identical feature computation for both; it's unsafe for features that use the target, which must be computed from training data only (out of fold).
2. The test covers 90 days with no known sales, so a 7-day lag would be missing for almost all test rows.
3. Blends each category's mean with the global mean, weighting by row count, so small categories don't get extreme, noisy values.
4. Each row's encoding is computed from other folds' rows, so its own target never leaks into its feature.
5. Leave them for the model (XGBoost handles them), fill with a statistic (ideally per group), add a missing-indicator flag.

---

# Chapter 4 — Modeling

### 4.1 Load the features and set up validation

```python
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

full = pd.read_parquet("features.parquet")
FEATURES = pd.read_csv("feature_list.csv").iloc[:, 0].tolist()
is_test = full["sales"].isna()

def rmsle(y_true, y_pred):
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

def score_submission(path):
    sub = pd.read_csv(path); sol = pd.read_csv("solution.csv")
    m = sol.merge(sub, on="id", suffixes=("_true", "_pred"))
    pub, prv = m[m["Usage"] == "Public"], m[m["Usage"] == "Private"]
    return round(rmsle(pub["sales_true"], pub["sales_pred"]), 5), round(rmsle(prv["sales_true"], prv["sales_pred"]), 5)

cut = pd.Timestamp("2024-10-01")
tr = full[~is_test & (full["date"] < cut)].copy(); tr["te"] = tr["te_valid"]
va = full[~is_test & (full["date"] >= cut)].copy(); va["te"] = va["te_valid"]
X_cols = FEATURES + ["te"]
print(f"train {len(tr):,}  validation {len(va):,}  features {len(X_cols)}")
```

For speed, this chapter uses the single last-quarter holdout. For real decisions, confirm on all time folds.

### 4.2 Baselines first

```python
recent = tr[tr["date"] >= "2024-01-01"]
wmeans = recent.groupby(["store", "item", "dayofweek"])["sales"].mean().rename("pred")
va_base = va.join(wmeans, on=["store", "item", "dayofweek"])
print(f"weekday-mean baseline: {rmsle(va_base['sales'], va_base['pred']):.4f}")

xgb = XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                   n_jobs=2, random_state=0)
xgb.fit(tr[X_cols], np.log1p(tr["sales"]))
p_xgb = np.expm1(xgb.predict(va[X_cols])).clip(0)
print(f"XGBoost with all features: {rmsle(va['sales'], p_xgb):.4f}")
```

XGBoost scores about 0.272 against 0.379 for the baseline on this quarter (the baseline suffers from the December rush, which a weekday mean can't see). Always know how much your complex model beats a simple one. If the gap is tiny, the complexity may not be worth it — and in competitions, the baseline often reveals a bug in a fancy pipeline.

### 4.3 Hyperparameter tuning

Tune with early stopping (Course 5) and a small search (Course 12). With limited time, tuning helps less than features — so tune late and lightly:

```python
import time
results = []
for depth in [6, 8, 10]:
    for lr in [0.05, 0.1]:
        t0 = time.perf_counter()
        m = XGBRegressor(n_estimators=2000, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, early_stopping_rounds=50, eval_metric="rmse", n_jobs=2, random_state=0)
        m.fit(tr[X_cols], np.log1p(tr["sales"]), eval_set=[(va[X_cols], np.log1p(va["sales"]))], verbose=False)
        score = rmsle(va["sales"], np.expm1(m.predict(va[X_cols])).clip(0))
        results.append((depth, lr, m.best_iteration, round(score, 4), round(time.perf_counter() - t0)))
tuned = pd.DataFrame(results, columns=["max_depth", "learning_rate", "best_iteration", "RMSLE", "seconds"])
print(tuned.sort_values("RMSLE"))
```

In my run the best configuration was the shallowest and slowest — `max_depth=6`, `learning_rate=0.05`, about 870 trees, RMSLE 0.266 — and every configuration landed within 0.007 of it. That's typical: tuning moves the score a little; features move it a lot.

- `eval_metric="rmse"` on log targets **is** RMSLE, so early stopping optimizes the competition metric.
- Early stopping on the validation set slightly overfits it (the stopping point is chosen using validation data). For the final model, train on all data with about `best_iteration × 1.1` trees — more data supports a few more trees.

### 4.4 A second, different model

Ensembles work best when models make **different** mistakes. A linear model on one-hot categories sees the data very differently from trees:

```python
cat_cols = ["store_item", "dayofweek", "month"]
num_cols = ["onpromotion", "days_since_start", "doy_sin", "doy_cos", "pre_holiday", "lag_364_roll28",
            "lag_91_roll91", "hot", "te"]
for c in ["lag_364_roll28", "lag_91_roll91"]:
    tr[c + "_log"] = np.log1p(tr[c]); va[c + "_log"] = np.log1p(va[c])
num_cols = [c + "_log" if c in ("lag_364_roll28", "lag_91_roll91") else c for c in num_cols]

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
])
ridge = make_pipeline(prep, Ridge(alpha=1.0))
ridge.fit(tr, np.log1p(tr["sales"]))
p_ridge = np.expm1(ridge.predict(va)).clip(0)
print(f"ridge: {rmsle(va['sales'], p_ridge):.4f}   XGBoost: {rmsle(va['sales'], p_xgb):.4f}")
print("prediction correlation (log scale):", round(np.corrcoef(np.log1p(p_ridge), np.log1p(p_xgb))[0, 1], 3))
```

The ridge model gets the lag features the trees dropped — a linear model uses a stale level more gently than trees do, and a different feature set adds diversity. Lagged sales go in as logs, matching the log target. The ridge model is weaker on its own (about 0.298 vs 0.272) — but its predictions aren't perfectly correlated with XGBoost's (about 0.97 on the log scale), so combining them can help.

### 4.5 Blending

**Blending**: a weighted average of models' predictions. For RMSLE, average on the **log** scale:

```python
weights = np.linspace(0, 1, 11)
blend_scores = [rmsle(va["sales"], np.expm1(w * np.log1p(p_xgb) + (1 - w) * np.log1p(p_ridge))) for w in weights]
best_w = weights[int(np.argmin(blend_scores))]
for w, s in zip(weights, blend_scores):
    print(f"weight on XGBoost {w:.1f}: {s:.4f}")
print("best weight:", best_w)
```

The best weight is 0.8 on XGBoost, scoring about 0.269 — better than either model alone (0.272 and 0.298). A model that's clearly worse on its own still improves the blend because it errs differently. Choosing the weight on the same validation set you report is slightly optimistic. With one weight it hardly matters; with many models and weights, use cross-validation or keep a separate holdout.

### 4.6 Stacking

**Stacking**: train a second-level model that learns how to combine first-level predictions. The second level must be trained on predictions the first-level models made on data they **didn't** train on — otherwise it learns to trust overfitted predictions. Here, the validation-period predictions qualify:

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict, KFold

level1 = pd.DataFrame({"xgb": np.log1p(p_xgb), "ridge": np.log1p(p_ridge),
                       "promo": va["onpromotion"].to_numpy(), "weekend": va["is_weekend"].to_numpy()})
target = np.log1p(va["sales"].to_numpy())
stack_pred = cross_val_predict(LinearRegression(), level1, target, cv=KFold(5, shuffle=True, random_state=0))
print(f"stacked (CV within validation): {rmsle(va['sales'], np.expm1(stack_pred).clip(0)):.4f}")
print("level-2 weights:", {c: round(float(w), 3) for c, w in zip(level1.columns, LinearRegression().fit(level1, target).coef_)})
```

- The level-2 model gets the level-1 predictions plus a couple of raw features, so it can learn, say, to trust ridge more on promotion days.
- `cross_val_predict` scores the level-2 model honestly, without testing on rows it was fitted on.
- Keep level 2 **simple** (linear regression or a small tree model) — it has few inputs and little data.

Here the stack scores about 0.267, a hair better than the blend (0.269), with level-2 weights of about 0.84 on XGBoost and 0.19 on ridge — almost the blend's 0.8/0.2 — and near-zero weights on the raw features. In practice, a well-tuned blend often matches stacking; stacking shines when you have many diverse models.

### 4.7 The final submission

```python
final_tr = full[~is_test].copy(); final_tr["te"] = final_tr["te_final"]
final_te = full[is_test].copy(); final_te["te"] = final_te["te_final"]
best_row = tuned.sort_values("RMSLE").iloc[0]
n_trees = int(best_row["best_iteration"] * 1.1) + 1

final_xgb = XGBRegressor(n_estimators=n_trees, max_depth=int(best_row["max_depth"]),
                         learning_rate=float(best_row["learning_rate"]), subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, n_jobs=2, random_state=0)
final_xgb.fit(final_tr[X_cols], np.log1p(final_tr["sales"]))
for df in (final_tr, final_te):
    for c in ["lag_364_roll28", "lag_91_roll91"]:
        df[c + "_log"] = np.log1p(df[c])
final_ridge = make_pipeline(prep, Ridge(alpha=1.0)).fit(final_tr, np.log1p(final_tr["sales"]))

log_xgb, log_ridge = final_xgb.predict(final_te[X_cols]), final_ridge.predict(final_te)
for name, logp in [("xgb", log_xgb), ("ridge", log_ridge), ("blend", best_w * log_xgb + (1 - best_w) * log_ridge)]:
    pd.DataFrame({"id": final_te["id"].astype(int), "sales": np.expm1(logp).clip(0)}) \
      .sort_values("id").to_csv(f"sub_final_{name}.csv", index=False)
    print(f"{name:>5}  public/private:", score_submission(f"sub_final_{name}.csv"))
print("weekday baseline public/private:", score_submission("sub_weekday_2024.csv"))
```

The final models train on **all** the labeled data with the parameters found in validation, and use `te_final` — the encoding computed with the test start as the cut. Expected results: XGBoost about 0.273 public / 0.275 private, ridge about 0.292 / 0.294, the blend about 0.268 / 0.271 — and the weekday baseline 0.332 / 0.331. The blend wins on both boards, and the ranking matches local validation: the workflow works.

### 4.8 Choosing final submissions

Kaggle lets you pick (usually) two submissions for the private leaderboard. A robust strategy:

1. Your **best local-validation** submission — the one your validation trusts most.
2. A **different, robust** one — such as a blend that's slightly worse locally but more diverse, or one that hedges a risky assumption.

Don't choose by public score alone, unless the public set is large and agrees with your validation. Keep a log of every submission: features, parameters, local score, public score.

### Chapter 4 exercises

**Exercise 4.1 — Seed averaging.** Train the best XGBoost configuration with 5 different `random_state` values (with `subsample` and `colsample_bytree` below 1, seeds change the model). Average their log predictions. Does the average beat the individual models on validation?

**Exercise 4.2 — A third model.** Add a `RandomForestRegressor` (`n_estimators=100, max_depth=14, min_samples_leaf=20, n_jobs=2`), with missing values filled. Score it alone, then blend all three models with weights found by a simple grid (weights summing to 1, steps of 0.1). Is the third model worth it?

```python
from sklearn.ensemble import RandomForestRegressor
# TODO: impute NaNs (e.g. fillna(-1)), fit on tr[X_cols], predict va; grid-search 3 weights
```

**Exercise 4.3 — A submission log.** Write a function `log_submission(name, local_score, path)` that scores the file and appends a row (time, name, local, public, private) to `submissions.csv`. Log the baselines and final submissions. Then look at the log as Kaggle would show it — local and public only — and pick your two finals. Finally, reveal the private column. Did you pick well?

### Chapter 4 quiz

1. Why build a baseline before a complex model?
2. Why does early stopping on the validation set make the validation score slightly optimistic?
3. Why average predictions on the log scale here?
4. What must be true of the predictions a stacking model trains on?
5. How should you choose your two final submissions?

### Chapter 4 solutions

**Exercise 4.1**

```python
best = tuned.sort_values("RMSLE").iloc[0]
seed_preds = []
for seed in range(5):
    m = XGBRegressor(n_estimators=int(best["best_iteration"]) + 1, max_depth=int(best["max_depth"]),
                     learning_rate=float(best["learning_rate"]), subsample=0.8, colsample_bytree=0.8,
                     min_child_weight=5, n_jobs=2, random_state=seed)
    m.fit(tr[X_cols], np.log1p(tr["sales"]))
    seed_preds.append(m.predict(va[X_cols]))
    print(f"seed {seed}: {rmsle(va['sales'], np.expm1(seed_preds[-1]).clip(0)):.4f}")
print(f"seed average: {rmsle(va['sales'], np.expm1(np.mean(seed_preds, axis=0)).clip(0)):.4f}")
```

*Why:* individual seeds score between about 0.2664 and 0.2681; the average scores about 0.2659 — better than every single seed. Each seed samples different rows and columns, so the models differ slightly; averaging cancels some of that randomness. The gain is small but almost free — a standard last step in competitions.

**Exercise 4.2**

```python
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=20, n_jobs=2, random_state=0)
rf.fit(tr[X_cols].fillna(-1), np.log1p(tr["sales"]))
p_rf = np.expm1(rf.predict(va[X_cols].fillna(-1))).clip(0)
print(f"random forest alone: {rmsle(va['sales'], p_rf):.4f}")

logs = {"xgb": np.log1p(p_xgb), "ridge": np.log1p(p_ridge), "rf": np.log1p(p_rf)}
best_combo = None
for w1 in np.arange(0, 1.01, 0.1):
    for w2 in np.arange(0, 1.01 - w1, 0.1):
        w3 = 1 - w1 - w2
        s = rmsle(va["sales"], np.expm1(w1 * logs["xgb"] + w2 * logs["ridge"] + w3 * logs["rf"]))
        if best_combo is None or s < best_combo[0]:
            best_combo = (round(s, 4), round(float(w1), 1), round(float(w2), 1), round(abs(float(w3)), 1))
print("best 3-model blend (RMSLE, w_xgb, w_ridge, w_rf):", best_combo)
```

*Why:* the random forest scores about 0.309 alone and gets a weight of **zero** in the best blend (0.8 XGBoost, 0.2 ridge, 0 forest). It's a tree model like XGBoost, so its errors are highly correlated with XGBoost's, and it's weaker. Diversity matters more than individual strength — a weaker but *different* model (ridge) adds more than another tree ensemble.

**Exercise 4.3**

```python
import os, datetime

def log_submission(name, local_score, path, log_path="submissions.csv"):
    pub, prv = score_submission(path)
    row = pd.DataFrame([{"time": datetime.datetime.now().isoformat(timespec="seconds"), "name": name,
                         "local": round(local_score, 5), "public": pub, "private": prv}])
    row.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

if os.path.exists("submissions.csv"):
    os.remove("submissions.csv")
log_submission("weekday baseline", rmsle(va_base["sales"], va_base["pred"]), "sub_weekday_2024.csv")
log_submission("final xgb", rmsle(va["sales"], p_xgb), "sub_final_xgb.csv")
log_submission("final ridge", rmsle(va["sales"], p_ridge), "sub_final_ridge.csv")
log_submission("final blend", min(blend_scores), "sub_final_blend.csv")
log = pd.read_csv("submissions.csv")
print(log[["name", "local", "public"]])
print(log[["name", "local", "public", "private"]])
```

*Why:* a log makes your decisions reproducible and shows whether local and public scores move together. Choose by local validation first, using the public score as a sanity check. Pick the blend (best locally) plus the best single model (a hedge). When the private column is revealed, the ranking holds exactly — blend, XGBoost, ridge, baseline — evidence that the validation scheme was right. (The baseline's local score, 0.379, is worse than its leaderboard score, 0.332, because October–December contains the pre-holiday rush the baseline can't model; January–March doesn't.)

**Quiz answers**

1. It shows how much complexity actually buys and catches pipeline bugs.
2. The number of trees was chosen by looking at validation performance, so the validation data influenced the model.
3. The metric works on log values, so averaging logs (a geometric mean) matches how errors are measured.
4. They must be out-of-fold — made by models that didn't train on those rows.
5. By local validation that you've confirmed tracks the leaderboard: your best validated submission plus a robust, different hedge.

---

# Course project — A live Kaggle Playground entry

### The brief

Enter a **live Kaggle Playground Series** competition (a new tabular competition runs most months, ending after 3–4 weeks) and finish in the top half — with a workflow you'd be proud to show an employer.

### Data

Whatever the current Playground competition provides: create a Kaggle account, accept the competition rules, create an API token, and download with `kaggle competitions download -c <competition-name>`.

### Steps

1. **Repo and README** (`kaggle-<competition>`): problem, metric, timeline, and your submission-log table.
2. **Understand the metric** — write it as a function and test it against the sample submission.
3. **Explore**: train vs. test distributions (adversarial validation stretch goal), target, key features. Playground data is synthetic data generated from a real dataset — check whether adding the original dataset helps.
4. **Validation**: choose the scheme that mimics the train/test split; use 5-fold out-of-fold predictions for every model.
5. **Baseline submission** on day one.
6. **Features**: one idea at a time, judged by CV, logged in the README.
7. **Models**: XGBoost, LightGBM or CatBoost, plus at least one different model family (linear or neural). Tune with Optuna (Course 12).
8. **Ensemble**: blend and stack out-of-fold predictions; seed averaging.
9. **Submissions**: log every one; check that CV and public scores move together.
10. **Final choice and write-up**: pick two submissions by your rules; after the deadline, compare with the private board and write a short post-mortem — what worked, what didn't, and what the winners did (read the top solution write-ups in the Discussion tab).

### What "done" looks like

| Area | Done when… |
|---|---|
| Validation | CV scheme justified; CV and leaderboard scores correlate |
| Features | Each kept feature backed by a CV improvement |
| Models | At least two model families, tuned |
| Ensemble | Blend or stack beats the best single model in CV |
| Log | Every submission recorded with CV and public scores |
| Post-mortem | Private-board result and lessons from top solutions |

### Stretch goals

- **Adversarial validation**: train a classifier to tell train rows from test rows. If it can, your train and test differ, and you'll want validation rows that look like test.
- Package your pipeline so a new Playground competition takes one config change.
- Publish a public notebook on Kaggle explaining one useful insight.

---

# Cheat sheet

```python
def rmsle(y, p): return np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))
model.fit(X, np.log1p(y)); pred = np.expm1(model.predict(X_test)).clip(0)      # optimize RMSLE directly

# validation: mimic the train/test split
KFold(5, shuffle=True); StratifiedKFold(5, shuffle=True); GroupKFold(5).split(X, y, groups)
# time: train on data before each window, validate on the window (align with the test horizon)

# features
full = pd.concat([train, test])                                # same computation for both
g = full.groupby(keys)["y"]; full["lag_h"] = g.shift(h)          # h ≥ forecast horizon!
smooth_mean = (mean * n + global_mean * k) / (n + k)             # target encoding, computed out of fold

# models and ensembles
XGBRegressor(n_estimators=2000, early_stopping_rounds=50).fit(X, y, eval_set=[(Xv, yv)])
blend = w * log_p1 + (1 - w) * log_p2                             # tune w on validation
stack = LinearRegression().fit(oof_predictions, y)                # level 2 on out-of-fold predictions only
```

| Situation | Reach for |
|---|---|
| Test is the future | Time-based validation; lags ≥ horizon |
| Test is new groups | GroupKFold; replace IDs with group characteristics |
| Imbalanced classes | StratifiedKFold |
| High-cardinality category | OOF target encoding with smoothing |
| Public score disagrees with CV | Trust CV (if it's built right) |
| Last few points | Seed averaging, blending diverse models |

# Glossary

- **Public / private leaderboard:** scores on the visible / hidden part of the test set.
- **Shake-up:** rank changes between the public and private boards.
- **RMSLE:** root mean squared logarithmic error — measures relative error.
- **Local validation / CV:** your own estimate of the leaderboard score.
- **Time-based split / GroupKFold / StratifiedKFold:** validation schemes for future, new-group, and imbalanced test sets.
- **Forecast horizon:** how far ahead you predict; lags shorter than it leak.
- **Lag feature:** a past value of the target.
- **Target (mean) encoding / OOF:** category → average target / computed from other folds only.
- **Smoothing:** pulling small categories' statistics toward the global mean.
- **Adversarial validation:** checking whether a model can tell train from test.
- **Blending / stacking:** weighted average of models / a model trained on other models' out-of-fold predictions.
- **Seed averaging:** averaging the same model trained with different random seeds.
- **Submission log:** a record of every submission with local and public scores.

**Next:** the track's capstones — see the projects plan in the track guide.
