# Course 9 — Machine Learning for Time Series Data in Python

*Part 2: Data preparation, features and validation · My version of DataCamp's "Machine Learning for Time Series Data in Python"*

| | |
|---|---|
| Time | 8–10 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Courses 1 and 8. Comfortable with pandas dates (`pd.to_datetime`, `.dt`, `resample`) |
| You'll use | scikit-learn, pandas, NumPy, SciPy, matplotlib, seaborn |
| You'll finish with | An electricity load forecast in its own Git repo |

---

## How to use this course

Same structure as before. Time series data breaks one assumption every earlier course made quietly: **that rows are independent and can be shuffled.** In a time series, order matters, neighboring rows are related, and the future must never leak into the past. This course covers two kinds of problem:

- **Time series as inputs:** each example *is* a series (a sound clip, a sensor recording), and you classify it. You turn each series into features.
- **Predicting a time series:** you forecast future values of a series from its past.

### Datasets

- **Sensor signals** — simulated vibration recordings from healthy and faulty machines (generated in code), standing in for audio such as heartbeats.
- **Arctic sea ice** (`seaborn.load_dataset("seaice")`) — daily sea-ice extent in millions of km², 1980–2019.
- **Air passengers** (`seaborn.load_dataset("flights")`) — monthly airline passengers, 1949–1960.

### Learning goals

By the end of this course you can:

- Explain what makes time series data different, and plot and inspect it.
- Turn raw signals into features: **summary statistics**, the **envelope**, **autocorrelation** and **spectral** features from a **spectrogram**.
- Build forecasting features: **lags**, **rolling windows**, **percentiles** and **calendar** features.
- Handle **missing timestamps** and **outliers** in time series.
- Validate correctly with **time-ordered splits** and `TimeSeriesSplit`, and explain why shuffling is wrong.
- Recognize **non-stationarity**, and estimate uncertainty with the **bootstrap**.

---

# Chapter 1 — Time Series and Machine Learning Primer

### 1.1 What a time series is

A **time series** is a sequence of measurements taken in time order: stock prices every minute, temperature every hour, heartbeats every millisecond, sales every month. Two things make it special:

- **Order carries information.** Today's value is usually related to yesterday's.
- **The sampling rate matters.** How often values are recorded decides what patterns you can see (you can't see daily cycles in monthly data).

In pandas, a time series is usually a column of values with a **DatetimeIndex**:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

flights = sns.load_dataset("flights")
flights["date"] = pd.to_datetime(flights["year"].astype(str) + "-" + flights["month"].astype(str), format="%Y-%b")
passengers = flights.set_index("date")["passengers"]

passengers.plot(title="Monthly airline passengers (thousands)", figsize=(10, 3.5))
plt.show()
print(passengers.index[:3])
```

`format="%Y-%b"` tells pandas the text is a year and a short month name ("1949-Jan"). Setting the date as the index unlocks time-aware tools like `resample` and date-based slicing.

Three patterns to look for in any series:

- **Trend:** long-term rise or fall (passengers grow steadily).
- **Seasonality:** a pattern that repeats on a fixed calendar cycle (summer peaks every year).
- **Noise:** irregular variation left over.

```python
print(passengers["1955"].head())                     # slice by year
print(passengers.resample("YE").sum().head())         # yearly totals
```

`resample("YE")` groups by year-end; `"ME"` is month-end, `"W"` weekly, `"D"` daily.

### 1.2 Two kinds of machine-learning problem

| | Time series as **inputs** | **Predicting** a time series |
|---|---|---|
| Each example is | a whole series (a clip, a recording) | one time point |
| Target | a label for the series ("faulty machine") | a future value ("ice extent next week") |
| Features come from | the shape of each series | the series' own past, plus calendar and outside data |
| Typical models | any classifier, on engineered features | regression with lag and window features |

### 1.3 Classification with raw time series

Simulate vibration recordings: healthy machines hum at a steady frequency; faulty ones add irregular high-frequency bursts.

```python
rng = np.random.default_rng(0)
rate = 1000                          # samples per second
t = np.arange(0, 2, 1 / rate)        # 2-second recordings

def make_signal(faulty):
    base = np.sin(2 * np.pi * 50 * t) * rng.uniform(0.8, 1.2)
    noise = rng.normal(0, 0.3, len(t))
    if faulty:
        bursts = np.zeros(len(t))
        for start in rng.choice(len(t) - 100, size=rng.integers(3, 7), replace=False):
            bursts[start:start + 100] = np.sin(2 * np.pi * 220 * t[:100]) * rng.uniform(0.8, 1.6)
        return base + noise + bursts
    return base + noise

labels = np.array([0] * 60 + [1] * 60)
signals = np.array([make_signal(lab) for lab in labels])
print(signals.shape)        # 120 recordings x 2,000 samples

fig, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
axes[0].plot(t, signals[0]); axes[0].set_title("Healthy")
axes[1].plot(t, signals[-1]); axes[1].set_title("Faulty")
plt.xlabel("seconds"); plt.show()
```

Could you just feed the 2,000 raw values to a classifier?

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
raw_score = cross_val_score(LogisticRegression(max_iter=2000), signals, labels, cv=skf).mean()
print(f"Raw samples as features: CV accuracy {raw_score:.3f}")
```

It does poorly — about 0.63 accuracy, not far above the 0.5 you'd get by guessing. Sample number 731 means something different in every recording, because bursts happen at random times. The model needs features that describe the **shape** of each signal regardless of *when* things happen. That's Chapter 2.

Here we *can* shuffle examples in CV: each recording is a separate, independent example. Shuffling becomes a problem when predicting one series over time (Chapter 4).

### 1.4 Regression on a time series

Daily Arctic sea-ice extent:

```python
ice = sns.load_dataset("seaice").set_index("Date")["Extent"]
ice.plot(figsize=(10, 3.5), title="Arctic sea-ice extent (million km²)")
plt.show()
print(ice.index.to_series().diff().value_counts().head(3))
```

The last line counts the gaps between consecutive dates. Early data was recorded every **two** days, later data daily — a common real-world irregularity that Chapter 3 deals with.

A first regression: predict the extent from the calendar alone — the day of the year captures the seasonal cycle, the year captures the trend.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

frame = pd.DataFrame({"extent": ice, "doy": ice.index.dayofyear, "year": ice.index.year})
train = frame[frame.index < "2015-01-01"]
test = frame[frame.index >= "2015-01-01"]

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0)
rf.fit(train[["doy", "year"]], train["extent"])
pred = rf.predict(test[["doy", "year"]])
print("Test RMSE:", round(root_mean_squared_error(test["extent"], pred), 3), "million km²")

plt.figure(figsize=(10, 3.5))
plt.plot(test.index, test["extent"], label="actual")
plt.plot(test.index, pred, label="predicted")
plt.legend(); plt.title("Calendar-only model, 2015–2019"); plt.show()
```

The split is **by date**: train on the past, test on the future. The seasonal shape is captured well, but notice the forest can't extend the downward trend into years it has never seen — trees don't extrapolate (Course 4). Every 2015–2019 prediction behaves as if it were 2014.

### Chapter 1 exercises

**Exercise 1.1 — Trend and seasonality.** For the flights data, plot (a) the yearly mean of passengers, (b) the average for each calendar month across all years (`passengers.groupby(passengers.index.month).mean()`), and (c) each year as its own line, month on the x-axis. Describe the trend and the seasonality in two sentences.

**Exercise 1.2 — Gaps.** Using the sea-ice data, find the date when recording switched from every 2 days to daily, and count any gaps longer than 2 days.

```python
gaps = ice.index.to_series().diff()
# TODO: first date where the gap becomes 1 day and stays mostly 1 day
# TODO: list gaps longer than 2 days
```

**Exercise 1.3 — Linear vs. trees for the trend.** Repeat the calendar-only sea-ice model with `LinearRegression` on `year`, `sin(2π·doy/365.25)` and `cos(2π·doy/365.25)`. Compare its test RMSE with the random forest. Which handles the trend better, and why?

### Chapter 1 quiz

1. What two properties make time series different from ordinary tabular data?
2. Name the three patterns to look for in a series.
3. Why did raw samples make poor features for classifying recordings?
4. When is it fine to shuffle examples in cross-validation with time series data?
5. Why can't a random forest continue a downward trend?

### Chapter 1 solutions

**Exercise 1.1**

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 3.5))
passengers.resample("YE").mean().plot(ax=axes[0], title="Yearly mean")
passengers.groupby(passengers.index.month).mean().plot(kind="bar", ax=axes[1], title="Average by month")
pivot = passengers.groupby([passengers.index.year, passengers.index.month]).sum().unstack(0)
pivot.plot(ax=axes[2], legend=False, title="Each year, by month")
plt.show()
```

*Why:* passengers roughly triple over the 12 years (a strong upward trend), and every year peaks in July–August with a smaller bump in spring (seasonality). The third plot also shows the seasonal swings growing as the series grows — a hint that a log transform would make the pattern more regular.

**Exercise 1.2**

```python
gaps = ice.index.to_series().diff()
daily = gaps == pd.Timedelta(days=1)
switch = daily[daily].index[0]
print("First 1-day gap at:", switch.date())
print("Share of daily gaps after switch:", round(daily[switch:].mean(), 3))
print(gaps[gaps > pd.Timedelta(days=2)])
```

*Why:* the switch to daily recording happens in the late 1980s. There are also some long gaps (including a well-known satellite outage in late 1987 to early 1988). Always check gaps before computing anything "per day" — a rolling 7-row window means 14 days in the early data and 7 later.

**Exercise 1.3**

```python
from sklearn.linear_model import LinearRegression

def cal_features(df):
    return pd.DataFrame({"year": df["year"],
                         "sin": np.sin(2 * np.pi * df["doy"] / 365.25),
                         "cos": np.cos(2 * np.pi * df["doy"] / 365.25)}, index=df.index)

lin = LinearRegression().fit(cal_features(train), train["extent"])
lin_pred = lin.predict(cal_features(test))
print("Linear RMSE:", round(root_mean_squared_error(test["extent"], lin_pred), 3))
print("Forest RMSE:", round(root_mean_squared_error(test["extent"], pred), 3))
```

*Why:* the linear model can continue the downward trend because "year" has a slope, so it extrapolates into 2015–2019. But one sine/cosine pair only approximates the seasonal shape, which isn't a perfect wave. Compare the two numbers: whichever weakness costs more wins on this test period. A common fix combines both: a linear trend plus a flexible model for the seasonal part.

**Quiz answers**

1. Order carries information (neighbors are related), and the sampling rate determines what can be seen.
2. Trend, seasonality, noise.
3. Events happen at different times in each recording, so the same sample position means different things across examples.
4. When each example is a separate, independent series (like separate recordings), not points from one series.
5. Trees predict averages of training targets in each leaf, so they can't produce values beyond the training range.

---

# Chapter 2 — Time Series as Inputs to a Model

### 2.1 Summary statistics

The simplest features describe each signal's overall distribution:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
rate = 1000
t = np.arange(0, 2, 1 / rate)

def make_signal(faulty):
    base = np.sin(2 * np.pi * 50 * t) * rng.uniform(0.8, 1.2)
    noise = rng.normal(0, 0.3, len(t))
    if faulty:
        bursts = np.zeros(len(t))
        for start in rng.choice(len(t) - 100, size=rng.integers(3, 7), replace=False):
            bursts[start:start + 100] = np.sin(2 * np.pi * 220 * t[:100]) * rng.uniform(0.8, 1.6)
        return base + noise + bursts
    return base + noise

labels = np.array([0] * 60 + [1] * 60)
signals = np.array([make_signal(lab) for lab in labels])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

stats = pd.DataFrame({
    "mean": signals.mean(axis=1),
    "std": signals.std(axis=1),
    "max": signals.max(axis=1),
    "min": signals.min(axis=1),
    "abs_mean": np.abs(signals).mean(axis=1),
})
print(stats.groupby(labels).mean().round(3))
print("Summary stats: CV accuracy", cross_val_score(model, stats, labels, cv=skf).mean().round(3))
```

`axis=1` computes each statistic across the samples of each recording (one value per row). Faulty signals have larger maximums and spread, so even these crude features help a lot.

### 2.2 The envelope

The **envelope** is a smoothed outline of how loud a signal is over time. Compute it by taking absolute values (so negative swings count as loudness) and smoothing with a rolling mean:

```python
def envelope(sig, window=50):
    return pd.Series(np.abs(sig)).rolling(window, center=True, min_periods=1).mean().to_numpy()

fig, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
for ax, idx, title in [(axes[0], 0, "Healthy"), (axes[1], -1, "Faulty")]:
    ax.plot(t, signals[idx], alpha=0.4)
    ax.plot(t, envelope(signals[idx]), color="red", linewidth=2)
    ax.set_title(title)
plt.show()
```

The faulty envelope spikes wherever a burst occurs. Features of the envelope capture "how bursty" a signal is:

```python
env = np.array([envelope(s) for s in signals])
env_feats = pd.DataFrame({
    "env_mean": env.mean(axis=1),
    "env_std": env.std(axis=1),
    "env_max": env.max(axis=1),
    "env_p95": np.percentile(env, 95, axis=1),
})
print("Envelope features: CV accuracy", cross_val_score(model, env_feats, labels, cv=skf).mean().round(3))
```

### 2.3 Repetition: autocorrelation

Many signals have a rhythm: a heartbeat, a rotating part, a daily cycle. **Autocorrelation** measures how similar a signal is to a shifted copy of itself. A peak at lag k means "the signal tends to repeat every k samples".

```python
def autocorr(sig, max_lag=60):
    s = sig - sig.mean()
    full = np.correlate(s, s, mode="full")[len(s) - 1:]
    return full[:max_lag] / full[0]

ac_h, ac_f = autocorr(signals[0]), autocorr(signals[-1])
plt.plot(ac_h, label="healthy"); plt.plot(ac_f, label="faulty")
plt.xlabel("lag (samples)"); plt.ylabel("autocorrelation"); plt.legend()
plt.title("Autocorrelation"); plt.show()
```

Both show the 50 Hz hum: a peak every 20 samples (1,000 samples per second ÷ 50 cycles per second). The faulty signal's peaks are lower, because the bursts break the regular rhythm. The height of the first peak is a useful "regularity" feature.

### 2.4 Frequency content: the spectrogram

A signal can be described not only by values over time but by **which frequencies it contains** — low hums, high whines. The **Fourier transform** splits a signal into frequencies. Doing that on short overlapping windows gives a **spectrogram**: frequency content over time.

```python
from scipy.signal import spectrogram

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, idx, title in [(axes[0], 0, "Healthy"), (axes[1], -1, "Faulty")]:
    f, times, Sxx = spectrogram(signals[idx], fs=rate, nperseg=128)
    ax.pcolormesh(times, f, 10 * np.log10(Sxx + 1e-12), shading="auto")
    ax.set_ylim(0, 400); ax.set_title(title)
    ax.set_xlabel("seconds"); ax.set_ylabel("frequency (Hz)")
plt.show()
```

- `fs=rate` gives the sampling rate, so frequencies come out in hertz.
- `nperseg=128` is the window length: longer windows show frequency more precisely but time less precisely.
- `10 * log10(...)` converts power to decibels, so quiet and loud parts are both visible.

The healthy spectrogram is a steady line at 50 Hz. The faulty one adds bright patches at 220 Hz exactly when the bursts happen.

### 2.5 Spectral features

Turn the spectrogram into numbers:

- **Band energy:** the share of power in a frequency band (here, 180–260 Hz).
- **Spectral centroid:** the power-weighted average frequency — the signal's "brightness".
- **Spectral bandwidth:** how spread out the power is around the centroid.

```python
def spectral_features(sig):
    f, _, Sxx = spectrogram(sig, fs=rate, nperseg=128)
    power = Sxx.mean(axis=1)                         # average power per frequency
    share = power / power.sum()
    centroid = (f * share).sum()
    bandwidth = np.sqrt(((f - centroid) ** 2 * share).sum())
    band = share[(f >= 180) & (f <= 260)].sum()
    peak_time_band = Sxx[(f >= 180) & (f <= 260)].sum(axis=0).max()
    return {"centroid": centroid, "bandwidth": bandwidth, "band_180_260": band, "band_peak": peak_time_band}

spec_feats = pd.DataFrame([spectral_features(s) for s in signals])
print(spec_feats.groupby(labels).mean().round(3))
print("Spectral features: CV accuracy", cross_val_score(model, spec_feats, labels, cv=skf).mean().round(3))
```

### 2.6 Combining features

Combine everything into one table:

```python
ac_peak = pd.Series([autocorr(s)[15:25].max() for s in signals], name="ac_peak")
all_feats = pd.concat([stats, env_feats, spec_feats, ac_peak], axis=1)
print("All features: CV accuracy", cross_val_score(model, all_feats, labels, cv=skf).mean().round(3))

coefs = pd.Series(model.fit(all_feats, labels)[-1].coef_[0], index=all_feats.columns).sort_values()
coefs.plot(kind="barh"); plt.title("Logistic regression coefficients (scaled features)"); plt.show()
```

`autocorr(s)[15:25].max()` takes the autocorrelation peak near lag 20, where the 50 Hz rhythm repeats.

This is the general recipe for classifying signals with classic ML: **turn each series into a row of descriptive features, then use any model.** Deep learning (Course 17) can learn such features automatically from raw signals — but it needs far more data, and hand-made features are easier to explain.

### Chapter 2 exercises

**Exercise 2.1 — Envelope window.** Try envelope windows of 10, 50, 200 and 500 samples. For each, compute the four envelope features and the CV accuracy. Plot one faulty envelope for each window. What's the trade-off?

**Exercise 2.2 — Harder data.** Regenerate the faulty signals with weaker bursts (multiply the burst amplitude by 0.3) and rerun 2.1–2.6. Which feature family still works best? Why might spectral features hold up better than summary statistics?

> Hint: change the `rng.uniform(0.8, 1.6)` inside `make_signal` to `rng.uniform(0.25, 0.5)`, regenerate `signals`, and rerun each block.

**Exercise 2.3 — Rolling features.** Write a function that splits each signal into 20 equal chunks, computes the standard deviation of each chunk, and returns the max, min and standard deviation of those 20 values. Add them to `all_feats` and check whether CV accuracy changes.

### Chapter 2 quiz

1. Why take absolute values before smoothing to get the envelope?
2. What does a peak at lag 20 in the autocorrelation mean?
3. What does a spectrogram show that a plain line plot doesn't?
4. What's the trade-off when choosing the spectrogram window length?
5. What's the general recipe for classifying time series with classic ML?

### Chapter 2 solutions

**Exercise 2.1**

```python
fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
for ax, w in zip(axes, [10, 50, 200, 500]):
    env_w = np.array([envelope(s, w) for s in signals])
    f_w = pd.DataFrame({"m": env_w.mean(1), "s": env_w.std(1), "x": env_w.max(1),
                        "p": np.percentile(env_w, 95, axis=1)})
    acc = cross_val_score(model, f_w, labels, cv=skf).mean()
    ax.plot(t, env_w[-1]); ax.set_title(f"window={w}: CV accuracy {acc:.3f}", fontsize=9)
plt.show()
```

*Why:* tiny windows follow every wiggle of the signal (the envelope is noisy); huge windows blur bursts into the background (they disappear). The best window is roughly the length of the events you want to detect — here the 100-sample bursts.

**Exercise 2.2**

```python
def make_signal_weak(faulty):
    base = np.sin(2 * np.pi * 50 * t) * rng.uniform(0.8, 1.2)
    noise = rng.normal(0, 0.3, len(t))
    if faulty:
        bursts = np.zeros(len(t))
        for start in rng.choice(len(t) - 100, size=rng.integers(3, 7), replace=False):
            bursts[start:start + 100] = np.sin(2 * np.pi * 220 * t[:100]) * rng.uniform(0.25, 0.5)
        return base + noise + bursts
    return base + noise

weak = np.array([make_signal_weak(lab) for lab in labels])
w_stats = pd.DataFrame({"std": weak.std(1), "max": weak.max(1), "abs_mean": np.abs(weak).mean(1)})
w_spec = pd.DataFrame([spectral_features(s) for s in weak])
for name, feats in [("summary stats", w_stats), ("spectral", w_spec)]:
    print(f"{name}: CV accuracy {cross_val_score(model, feats, labels, cv=skf).mean():.3f}")
```

*Why:* weak bursts barely change the overall maximum or spread, which are dominated by the hum and noise, so summary statistics drop toward guessing. Spectral features look specifically at the 220 Hz band, where the hum contributes almost nothing — so even weak bursts stand out. Features that focus on *where* the difference lives beat generic ones.

**Exercise 2.3**

```python
def chunk_features(sig, n_chunks=20):
    chunk_std = np.array([c.std() for c in np.array_split(sig, n_chunks)])
    return {"chunk_std_max": chunk_std.max(), "chunk_std_min": chunk_std.min(),
            "chunk_std_std": chunk_std.std()}

chunks = pd.DataFrame([chunk_features(s) for s in signals])
combined = pd.concat([all_feats, chunks], axis=1)
print("With chunk features:", cross_val_score(model, combined, labels, cv=skf).mean().round(3))
```

*Why:* `np.array_split` splits an array into roughly equal parts. The spread of chunk-level variability is another way to describe burstiness. On this easy dataset accuracy is already near perfect, so new features can't add much — on harder data, comparing feature families like this is how you find what helps.

**Quiz answers**

1. So downward swings count as loudness too; without it, positive and negative values would cancel out to near zero.
2. The signal tends to repeat every 20 samples.
3. Which frequencies are present, and how that changes over time.
4. Longer windows give more precise frequencies but blur timing; shorter windows show timing precisely but frequency coarsely.
5. Turn each series into a row of descriptive features (statistics, envelope, rhythm, spectrum), then use any classifier.

---

# Chapter 3 — Predicting Time Series Data

### 3.1 Explore before modeling

We'll forecast **sea-ice extent one week ahead**. First, make the series regular and look at it closely.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

ice = sns.load_dataset("seaice").set_index("Date")["Extent"]
ice = ice["1989":]                                    # daily recording from here on
daily = ice.resample("D").mean()                      # one row per calendar day
print("Missing days after resampling:", daily.isna().sum())
```

`resample("D").mean()` creates a row for **every** day; days with no measurement become missing. Never assume a time series has no gaps.

### 3.2 Messy data: gaps and outliers

**Filling gaps.** For a smooth, slowly changing series like ice extent, **interpolation** (drawing a straight line between the neighbors) is sensible:

```python
filled = daily.interpolate(method="time", limit=5)
print("Still missing (gaps longer than 5 days):", filled.isna().sum())
filled = filled.dropna()
```

`limit=5` fills at most 5 consecutive missing days; longer gaps stay missing, because inventing weeks of data is risky. `method="time"` takes the actual time gaps into account.

Other options: forward fill (`ffill`, carry the last value forward — good for things like prices that stay put until they change), or seasonal filling (use the same day last year).

**Outliers.** A common approach is to compare each value with a rolling median and flag large deviations:

```python
rolling_median = filled.rolling(15, center=True, min_periods=1).median()
deviation = (filled - rolling_median).abs()
threshold = deviation.mean() + 5 * deviation.std()
outliers = deviation > threshold
print("Flagged points:", outliers.sum())

ax = filled["2016"].plot(figsize=(10, 3.5), label="extent")
filled["2016"][outliers["2016"]].plot(ax=ax, style="ro", label="flagged")
plt.legend(); plt.show()

clean = filled.where(~outliers, rolling_median)      # replace outliers with the local median
```

`where(condition, other)` keeps values where the condition is True and uses `other` elsewhere. A rolling median is used as the reference because, unlike a mean, a single bad value doesn't drag it around. The threshold here is "more than 5 standard deviations above the typical deviation". (A popular alternative is a multiple of the *median* deviation, but on this series values are rounded, so the median deviation is exactly 0 and that rule would flag thousands of normal days — always check how many points a rule flags.) Always look at flagged points before replacing them — some "outliers" are real events.

### 3.3 A naive forecast — the baseline

Every forecast needs a baseline. The simplest: **next week's value equals today's value** (the "persistence" forecast).

```python
horizon = 7
target = clean.shift(-horizon)             # the value 7 days later, lined up with today
data = pd.DataFrame({"today": clean, "target": target}).dropna()

split = "2016-01-01"
test = data[data.index >= split]
naive_rmse = root_mean_squared_error(test["target"], test["today"])
print(f"Naive forecast RMSE: {naive_rmse:.3f} million km²")
```

`shift(-7)` moves values **up** by 7 rows, so each row's target is the value 7 days in the future. Rows at the very end have no future value and are dropped.

The naive forecast is surprisingly hard to beat for slow-moving series. If a model can't beat it, the model isn't useful.

### 3.4 Lag and rolling features

Features come from the series' own past — **only values available on the day the forecast is made**:

```python
def make_features(series):
    f = pd.DataFrame(index=series.index)
    f["today"] = series
    for lag in [1, 2, 3, 7, 14, 28]:
        f[f"lag_{lag}"] = series.shift(lag)              # value `lag` days ago
    f["change_7d"] = series - series.shift(7)            # recent direction
    f["roll_mean_7"] = series.rolling(7).mean()
    f["roll_std_7"] = series.rolling(7).std()
    f["roll_mean_30"] = series.rolling(30).mean()
    f["roll_p10_30"] = series.rolling(30).quantile(0.1)
    f["roll_p90_30"] = series.rolling(30).quantile(0.9)
    f["same_day_last_year"] = series.shift(365)
    doy = series.index.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f

features = make_features(clean)
dataset = features.assign(target=clean.shift(-horizon)).dropna()
print(dataset.shape)
print(dataset.columns.tolist())
```

- `shift(lag)` with a positive number looks **back** in time.
- `rolling(7)` uses the current day and the 6 before it — so it's available today. A `center=True` window would peek into the future: never use centered windows for forecasting features.
- `change_7d` tells the model whether ice is currently growing or melting, which matters a lot for the next week.

### 3.5 Fit and compare

```python
train = dataset[dataset.index < split]
test = dataset[dataset.index >= split]
X_cols = [c for c in dataset.columns if c != "target"]

models = {
    "Ridge": Ridge(alpha=1.0),
    "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0),
}
preds = {}
for name, m in models.items():
    m.fit(train[X_cols], train["target"])
    preds[name] = m.predict(test[X_cols])
    print(f"{name:>13}: RMSE {root_mean_squared_error(test['target'], preds[name]):.3f}   "
          f"(naive {naive_rmse:.3f})")

window = test.index[(test.index >= "2017-02-01") & (test.index < "2017-06-01")]
plt.figure(figsize=(10, 3.5))
plt.plot(window, test.loc[window, "target"], label="actual (7 days ahead)")
for name, p in preds.items():
    plt.plot(window, pd.Series(p, index=test.index).loc[window], label=name)
plt.legend(); plt.title("One-week-ahead forecasts, spring 2017"); plt.show()
```

Both models beat the naive forecast clearly. They learn that the series keeps moving in its current direction, at a speed that depends on the time of year.

### 3.6 Forecasting the change instead of the level

A useful trick: predict the **change** over the next week, then add it to today's value. The model no longer has to "remember" the level of the series — only how it moves — which often works better, especially for trees, which can't extrapolate levels they haven't seen.

```python
change_target = train["target"] - train["today"]
rf_change = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0)
rf_change.fit(train[X_cols], change_target)
pred_level = test["today"] + rf_change.predict(test[X_cols])
print("Forest predicting change: RMSE", round(root_mean_squared_error(test["target"], pred_level), 3))
```

### Chapter 3 exercises

**Exercise 3.1 — Compare filling methods.** Take 2017 of the clean series, delete a random 10% of days plus one 10-day block, then fill with (a) forward fill, (b) time interpolation, (c) the 7-day rolling mean of the values before. Compare each with the true values (RMSE on the deleted days only).

```python
true = clean["2017"]
rng = np.random.default_rng(0)
holes = true.copy()
holes.iloc[rng.choice(np.arange(1, len(holes)), size=len(holes) // 10, replace=False)] = np.nan
holes["2017-07-01":"2017-07-10"] = np.nan
missing = holes.isna()
# TODO: (a) holes.ffill(); (b) holes.interpolate(method="time"); (c) your rolling-mean fill
# TODO: RMSE against `true` on missing days only
```

**Exercise 3.2 — Which features matter?** Compute permutation importance (Course 4) for the random forest from 3.5 on the test set. Which features matter most? Do the lags 14 and 28 add anything?

**Exercise 3.3 — Longer horizons.** Repeat the whole pipeline for horizons of 1, 7, 14 and 30 days. For each, report naive RMSE and forest RMSE, and plot both against the horizon. How does the model's advantage change?

### Chapter 3 quiz

1. Why resample to a regular frequency before building features?
2. When is interpolation a good way to fill gaps, and when is forward fill better?
3. What's the naive (persistence) forecast, and why compute it?
4. Why must forecasting features never use `rolling(..., center=True)`?
5. Why can predicting the change work better than predicting the level?

### Chapter 3 solutions

**Exercise 3.1**

```python
true = clean["2017"]
rng = np.random.default_rng(0)
holes = true.copy()
holes.iloc[rng.choice(np.arange(1, len(holes)), size=len(holes) // 10, replace=False)] = np.nan   # keep day 1 so every method has a starting value
holes["2017-07-01":"2017-07-10"] = np.nan
missing = holes.isna()

fills = {
    "forward fill": holes.ffill(),
    "interpolate": holes.interpolate(method="time"),
    "rolling mean": holes.fillna(holes.rolling(7, min_periods=1).mean().shift(1)).ffill().bfill(),
}
for name, f in fills.items():
    print(f"{name:>13}: RMSE {root_mean_squared_error(true[missing], f[missing]):.4f}")
```

*Why:* interpolation wins clearly for a smooth series because it uses the values on both sides of the gap. Forward fill lags behind — especially across the 10-day block, while ice is changing fast in July. Note that interpolation uses *future* values, which is fine for cleaning historical data, but not for filling gaps in data you're predicting from in real time.

**Exercise 3.2**

```python
from sklearn.inspection import permutation_importance

rf = models["Random forest"]
imp = permutation_importance(rf, test[X_cols], test["target"], n_repeats=10, random_state=0,
                             scoring="neg_root_mean_squared_error")
print(pd.Series(imp.importances_mean, index=X_cols).sort_values(ascending=False).round(4))
```

*Why:* today's value dominates by far, followed by the time of year (`doy_cos`) and the recent change. Close relatives of today — lag 1, the 7-day mean — score almost nothing. That doesn't mean they're useless: they're so **correlated** with today's value that shuffling one barely hurts while the others remain (Course 4). Test by dropping a feature and re-scoring before deleting it for good.

**Exercise 3.3**

```python
rows = []
for h in [1, 7, 14, 30]:
    ds = make_features(clean).assign(target=clean.shift(-h)).dropna()
    tr, te = ds[ds.index < split], ds[ds.index >= split]
    naive = root_mean_squared_error(te["target"], te["today"])
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
    m.fit(tr[X_cols], tr["target"] - tr["today"])
    model_rmse = root_mean_squared_error(te["target"], te["today"] + m.predict(te[X_cols]))
    rows.append((h, naive, model_rmse))

res = pd.DataFrame(rows, columns=["horizon", "naive", "forest"]).set_index("horizon")
print(res.round(3))
res.plot(marker="o"); plt.ylabel("RMSE (million km²)"); plt.show()
```

*Why:* both errors grow with the horizon — the future is harder to see the further ahead you look. The naive forecast gets much worse, because the series moves a lot in 30 days, while the model knows *which way* it usually moves at each time of year. So the model's advantage grows with the horizon here. At 1 day, the naive forecast is already very good and the gap is small.

**Quiz answers**

1. Lags and rolling windows count rows; with irregular spacing, "7 rows ago" would mean different amounts of time.
2. Interpolation for smooth, continuous series in historical data; forward fill for values that stay constant until they change (prices, statuses), or when you can't use future values.
3. "The future value equals the latest value"; it's the baseline a useful model must beat.
4. A centered window includes values after the current day — information you wouldn't have when forecasting.
5. The model only needs to learn how the series moves, not its level — and trees can't extrapolate levels they haven't seen.

---

# Chapter 4 — Validating and Inspecting Time Series Models

### 4.1 Why shuffled cross-validation is wrong

With normal K-fold CV, rows are shuffled into folds. For a time series, that means training on days **after** the days you validate on — and since neighboring days are almost identical, the model effectively sees the answers. Scores come out far too optimistic.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

ice = sns.load_dataset("seaice").set_index("Date")["Extent"]["1989":]
clean = ice.resample("D").mean().interpolate(method="time", limit=5).dropna()

def make_features(series):
    f = pd.DataFrame(index=series.index)
    f["today"] = series
    for lag in [1, 7, 14]:
        f[f"lag_{lag}"] = series.shift(lag)
    f["change_7d"] = series - series.shift(7)
    f["roll_mean_7"] = series.rolling(7).mean()
    doy = series.index.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f

horizon = 7
data = make_features(clean).assign(target=clean.shift(-horizon)).dropna()
X, y = data.drop(columns="target"), data["target"]

rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=0)
shuffled = cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=0),
                           scoring="neg_root_mean_squared_error")
ordered = cross_val_score(rf, X, y, cv=TimeSeriesSplit(n_splits=5),
                          scoring="neg_root_mean_squared_error")
print(f"Shuffled K-fold RMSE:  {-shuffled.mean():.3f}")
print(f"TimeSeriesSplit RMSE:  {-ordered.mean():.3f}")
```

The shuffled estimate is far more optimistic. `TimeSeriesSplit` always trains on the past and validates on the period right after it:

```python
tscv = TimeSeriesSplit(n_splits=5)
fig, ax = plt.subplots(figsize=(10, 2.8))
for i, (tr, va) in enumerate(tscv.split(X)):
    ax.plot(X.index[tr], [i] * len(tr), color="tab:blue", linewidth=6)
    ax.plot(X.index[va], [i] * len(va), color="tab:orange", linewidth=6)
ax.set_yticks(range(5)); ax.set_ylabel("fold"); ax.set_title("TimeSeriesSplit: blue = train, orange = validate")
plt.show()
```

Each fold uses all data up to a point for training and the next block for validation — exactly how a forecast is used in real life.

A subtle extra issue: with a 7-day target, a training row near the end of a training block has a target that falls **inside** the validation block. `TimeSeriesSplit(gap=7)` leaves a gap between train and validation rows to remove that overlap.

### 4.2 Auto-regression and its coefficients

A model that predicts a series from its own past values is called **auto-regressive**. A linear one is easy to inspect:

```python
lags = pd.concat({f"lag_{k}": clean.shift(k) for k in range(0, 15)}, axis=1)
ar = lags.assign(target=clean.shift(-1)).dropna()             # predict tomorrow
ar_model = Ridge(alpha=1.0).fit(ar.drop(columns="target"), ar["target"])

coefs = pd.Series(ar_model.coef_, index=ar.columns[:-1])
coefs.plot(kind="bar", figsize=(9, 3)); plt.title("Auto-regressive coefficients (predicting tomorrow)")
plt.show()
print(coefs.round(3).head(4))
```

`lag_0` is today. Most of the weight is on today, with smaller, alternating weights on the last few days: the model is essentially saying "tomorrow ≈ today + recent trend". For a **smoother** series (rolling averages), the weights would spread out more — exercise 4.2 explores that.

### 4.3 Stationarity

A series is **stationary** when its statistical properties — mean, variance, how values relate to their past — don't change over time. Many models implicitly assume this. Real series often aren't:

- **Trends** change the mean (passengers keep growing; sea ice keeps shrinking).
- **Changing variance** (passenger swings grow as the series grows).
- **Structural breaks** (a pandemic, a new policy, a sensor replacement).

Why it matters: a model learns relationships from the past. If those relationships drift, the model's errors grow over time — and a single overall test score hides that.

Common fixes:

- **Differencing:** model the change (`series.diff()`) instead of the level — as in Chapter 3.
- **Percent change / log difference** when the size of moves scales with the level.
- **Removing seasonality:** subtract each month's (or day's) average.

```python
flights = sns.load_dataset("flights")
flights["date"] = pd.to_datetime(flights["year"].astype(str) + "-" + flights["month"].astype(str), format="%Y-%b")
p = flights.set_index("date")["passengers"]

fig, axes = plt.subplots(1, 3, figsize=(16, 3.3))
p.plot(ax=axes[0], title="Level (trend + growing swings)")
np.log(p).diff().plot(ax=axes[1], title="Log difference (trend removed)")
np.log(p).diff(12).plot(ax=axes[2], title="12-month log difference (season removed)")
plt.show()
```

The last version — year-over-year change in log passengers — is much closer to stationary: no trend, roughly constant spread.

### 4.4 Do the model's errors change over time?

Fit once on early data, then check errors **year by year**:

```python
train = data[data.index < "2005-01-01"]
later = data[data.index >= "2005-01-01"]
model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
model.fit(train.drop(columns="target"), train["target"])
err = (later["target"] - model.predict(later.drop(columns="target")))

yearly = pd.DataFrame({"rmse": err.pow(2).groupby(err.index.year).mean().pow(0.5),
                       "mean_error": err.groupby(err.index.year).mean()})
print(yearly.round(3))
yearly.plot(subplots=True, marker="o", figsize=(9, 5)); plt.show()
```

The mean error (actual minus predicted) is negative every year and tends to grow more negative over time: the model, trained on a world with more ice, keeps predicting too much. That's non-stationarity showing up as growing bias. The practical fixes: predict changes rather than levels, retrain regularly on recent data, or weight recent data more heavily.

### 4.5 Uncertainty with the bootstrap

A single score or coefficient hides how uncertain it is. The **bootstrap** estimates uncertainty by resampling: draw many random samples **with replacement** from your results, recompute the statistic on each, and look at the spread.

```python
rng = np.random.default_rng(0)
sq_err = err.pow(2).to_numpy()
boot = [np.sqrt(rng.choice(sq_err, size=len(sq_err), replace=True).mean()) for _ in range(2000)]
low, high = np.percentile(boot, [2.5, 97.5])
print(f"RMSE {np.sqrt(sq_err.mean()):.3f}, 95% interval {low:.3f} – {high:.3f}")
```

For time series, resampling single days ignores that neighboring errors are related, which makes the interval too narrow. A **block bootstrap** resamples whole chunks (say, months) instead:

```python
monthly_sq = err.pow(2).groupby(err.index.to_period("M")).apply(list)
blocks = monthly_sq.to_list()
boot_blocks = []
for _ in range(2000):
    pick = rng.integers(0, len(blocks), size=len(blocks))
    sample = np.concatenate([blocks[i] for i in pick])
    boot_blocks.append(np.sqrt(sample.mean()))
print("Block bootstrap 95% interval:", np.percentile(boot_blocks, [2.5, 97.5]).round(3))
```

The block interval is wider — and more honest.

### Chapter 4 exercises

**Exercise 4.1 — The gap parameter.** Compare `TimeSeriesSplit(n_splits=5)` and `TimeSeriesSplit(n_splits=5, gap=7)` for the 7-day-ahead model, and also a 30-day horizon with `gap=0` vs. `gap=30`. When does the gap make a visible difference, and why?

**Exercise 4.2 — Smoother series, different coefficients.** Fit the auto-regressive Ridge model from 4.2 on (a) the raw series and (b) its 30-day rolling mean. Plot both coefficient sets side by side. Why do they differ?

**Exercise 4.3 — Bootstrap the coefficients.** For the Ridge AR model on the raw series, bootstrap the coefficients by refitting on 300 block-resampled versions of the training rows (blocks of 90 days). Plot the 95% interval for each lag's coefficient. Which lags are reliably non-zero?

```python
rows = ar.reset_index(drop=True)
block = 90
starts = np.arange(0, len(rows) - block, block)
coef_samples = []
for _ in range(300):
    chosen = rng.choice(starts, size=len(starts), replace=True)
    idx = np.concatenate([np.arange(s, s + block) for s in chosen])
    sample = rows.iloc[idx]
    # TODO: fit Ridge(alpha=1.0) on sample and append its coef_
# TODO: percentiles 2.5 and 97.5 per lag; plot as error bars
```

### Chapter 4 quiz

1. Why does shuffled K-fold give over-optimistic scores for time series?
2. What does `TimeSeriesSplit`'s `gap` protect against?
3. What does it mean for a series to be stationary?
4. Name two ways to make a series more stationary.
5. Why is a block bootstrap better than a plain bootstrap for time series errors?

### Chapter 4 solutions

**Exercise 4.1**

```python
for h, gaps in [(7, [0, 7]), (30, [0, 30])]:
    d = make_features(clean).assign(target=clean.shift(-h)).dropna()
    Xh, yh = d.drop(columns="target"), d["target"]
    for g in gaps:
        s = cross_val_score(rf, Xh, yh, cv=TimeSeriesSplit(n_splits=5, gap=g),
                            scoring="neg_root_mean_squared_error")
        print(f"horizon {h:>2}, gap {g:>2}: RMSE {-s.mean():.3f}")
```

*Why:* the gap removes training rows whose targets overlap the validation period. With validation blocks of a few years, removing 7 or 30 rows barely changes anything, so the difference is small here. It matters more with short validation windows, long horizons, or slowly changing series — and it's free, so use it.

**Exercise 4.2**

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.3), sharey=False)
for ax, (name, s) in zip(axes, [("raw", clean), ("30-day mean", clean.rolling(30).mean())]):
    lg = pd.concat({f"lag_{k}": s.shift(k) for k in range(0, 15)}, axis=1)
    d = lg.assign(target=s.shift(-1)).dropna()
    c = Ridge(alpha=1.0).fit(d.drop(columns="target"), d["target"]).coef_
    ax.bar(range(15), c); ax.set_title(name); ax.set_xlabel("lag")
plt.show()
```

*Why:* the raw series is noisy from day to day, so the best predictor leans on today and a recent difference. A rolling mean is extremely smooth and changes by a fixed amount when one day enters and one leaves the window, so its auto-regressive weights show a different, more structured pattern. Smoothing before modeling changes what the model can learn — and it also makes the target easier, which can look like a better model when it isn't.

**Exercise 4.3**

```python
rows = ar.reset_index(drop=True)
block = 90
starts = np.arange(0, len(rows) - block, block)
coef_samples = []
for _ in range(300):
    chosen = rng.choice(starts, size=len(starts), replace=True)
    idx = np.concatenate([np.arange(s, s + block) for s in chosen])
    sample = rows.iloc[idx]
    coef_samples.append(Ridge(alpha=1.0).fit(sample.drop(columns="target"), sample["target"]).coef_)

cs = pd.DataFrame(coef_samples, columns=rows.columns[:-1])
mid, lo, hi = cs.median(), cs.quantile(0.025), cs.quantile(0.975)
plt.errorbar(range(len(mid)), mid, yerr=[mid - lo, hi - mid], fmt="o", capsize=3)
plt.axhline(0, color="k", linewidth=0.6); plt.xlabel("lag"); plt.title("Bootstrapped AR coefficients")
plt.show()
print("Intervals excluding zero:", ((lo > 0) | (hi < 0)).sum(), "of", len(mid))
```

*Why:* today's coefficient is large with a narrow interval — reliably important. Many later lags have intervals that cross zero, meaning their exact values are mostly noise. Without the bootstrap, you'd have no way to tell a real small effect from an accidental one.

**Quiz answers**

1. Training folds contain days after (and right next to) validation days, so the model effectively sees the answers.
2. Training rows whose targets fall inside the validation period, which would leak future information.
3. Its mean, variance and relationships with its own past don't change over time.
4. Any two of: differencing, percent change / log difference, removing seasonality.
5. Neighboring errors are related; resampling whole blocks keeps that structure, giving more honest (wider) intervals.

---

# Course project — Electricity Load Forecast

### The brief

A regional power company must schedule generation a day ahead. Over-forecasting wastes fuel; under-forecasting forces them to buy expensive power at short notice. They want **hourly forecasts for the next 24 hours**, made at noon each day.

### Data

**PJM Hourly Energy Consumption** (Kaggle, Rob Mulla) — hourly power use in megawatts for several U.S. regions from around 2002 to 2018. Pick one region (for example `PJME_hourly.csv`).

### Steps

1. **Repo and README** (`electricity-load-forecast`), problem statement first — including exactly what's known at noon when the forecast is made.
2. **Explore.** Plot the full series, a week, and a year. Average load by hour of day, day of week and month. Note holidays.
3. **Clean.** Check for duplicate timestamps (daylight-saving changes) and missing hours; resample to a regular hourly series; flag outliers with a rolling median.
4. **Baselines.** (a) Same hour yesterday; (b) same hour one week ago. Report both.
5. **Features** available at noon for each target hour in the next day: calendar (hour, weekday, month, holiday flag, all with cyclical encodings where sensible), lags at least 24 hours old (e.g. same hour 1, 2 and 7 days earlier), rolling means of the last 24 hours and 7 days, and yesterday's peak.
6. **Validate** with `TimeSeriesSplit` (with a gap), never shuffled. Hold out the final year as the test set.
7. **Models.** Ridge, random forest and gradient boosting (HistGradientBoosting or XGBoost). Try predicting the level and predicting the difference from the same hour last week.
8. **Inspect.** Errors by hour of day, by month and by year (non-stationarity?). Plot two test weeks, including one with a holiday.
9. **Uncertainty.** Block-bootstrap a 95% interval for test RMSE. Optionally, train quantile models for an 80% prediction band.
10. **README** for the operations team: typical error in MW and as a percentage, when the forecast is least reliable, and how often to retrain.

### What "done" looks like

| Area | Done when… |
|---|---|
| Forecast setup | Every feature is available at noon the day before; documented |
| Cleaning | Duplicates, gaps and outliers handled and counted |
| Baselines | Yesterday and last week reported and beaten |
| Validation | Time-ordered splits with a gap; final year held out |
| Inspection | Errors by hour, month and year; holiday week examined |
| Uncertainty | Block bootstrap interval for test RMSE |

### Stretch goals

- Add weather: daily temperature for a major city in the region (NOAA), using the **forecast** you'd have had — or, more simply, the actual temperature, noting that this overstates accuracy.
- Build a single model that predicts all 24 hours at once versus 24 separate models. Compare.
- Write `forecast.py` that, given data up to noon, outputs the next day's 24 hourly predictions.

---

# Cheat sheet

```python
# pandas time tools
s = df.set_index("date")["value"]
s.resample("D").mean(); s["2019"]; s.index.to_series().diff()
s.interpolate(method="time", limit=5); s.ffill()
s.shift(1)        # yesterday (past)       s.shift(-7)   # 7 days ahead (target)
s.rolling(7).mean()    # never center=True for forecasting features
s.diff(); np.log(s).diff(12)

# Signal features
pd.Series(np.abs(sig)).rolling(50).mean()   # envelope: rolling mean of |signal|
np.correlate(s, s, mode="full")          # autocorrelation
from scipy.signal import spectrogram
f, t, Sxx = spectrogram(sig, fs=rate, nperseg=128)

# Validation
from sklearn.model_selection import TimeSeriesSplit
TimeSeriesSplit(n_splits=5, gap=horizon)
```

| Situation | Reach for |
|---|---|
| Classify recordings | Summary, envelope, autocorrelation and spectral features per series |
| Forecast a series | Lags, rolling windows, calendar features; beat the naive forecast |
| Gaps in history | Resample, then interpolate (smooth series) or forward fill (step-like series) |
| Spiky errors | Rolling-median outlier check |
| Trend / drift | Predict change instead of level; retrain on recent data |
| Validation | `TimeSeriesSplit` with a gap — never shuffled K-fold |
| How sure am I? | Block bootstrap |

# Glossary

- **Time series:** measurements in time order.
- **Sampling rate:** how many measurements per unit of time.
- **Trend / seasonality / noise:** long-term direction / repeating calendar pattern / leftover variation.
- **Resampling:** changing the frequency of a series (e.g. to daily).
- **Envelope:** a smoothed outline of a signal's loudness.
- **Autocorrelation:** similarity of a series to a lagged copy of itself.
- **Fourier transform / spectrogram:** splitting a signal into frequencies / frequency content over time.
- **Spectral centroid / bandwidth:** power-weighted average frequency / spread around it.
- **Lag feature:** a past value of the series used as a feature.
- **Rolling window:** a statistic computed over the last N points.
- **Naive (persistence) forecast:** "the future equals the latest value".
- **Horizon:** how far ahead you forecast.
- **Auto-regressive model:** predicts a series from its own past values.
- **Stationarity:** statistical properties that don't change over time.
- **Differencing:** modeling changes instead of levels.
- **`TimeSeriesSplit`:** cross-validation that always trains on the past.
- **Block bootstrap:** resampling whole chunks to estimate uncertainty with related observations.

**Next:** Course 10 — Feature Engineering for Machine Learning in Python.
