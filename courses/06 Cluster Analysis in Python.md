# Course 6 — Cluster Analysis in Python

*Part 1: Core supervised and unsupervised learning · My version of DataCamp's "Cluster Analysis in Python"*

| | |
|---|---|
| Time | 6–8 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Intermediate Python and pandas. Course 2 helps but isn't required |
| You'll use | SciPy, scikit-learn, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | A city climate clustering project in its own Git repo |

---

## How to use this course

Same structure as before. Course 2 introduced clustering with scikit-learn. This course goes **deeper and more practical** with SciPy's clustering tools, and spends more time on the questions that decide whether a clustering project succeeds: how to prepare the data, how many clusters to use, how to check the result, and how to apply clustering to images and documents.

### Learning goals

By the end of this course you can:

- Prepare data for clustering by **normalizing** it, and explain why.
- Run **hierarchical clustering** in SciPy, compare **linkage methods**, read a **dendrogram**, and know its runtime limits.
- Run **k-means** in SciPy, choose k with the **elbow method** and **silhouette score**, and recognize data that has no real clusters.
- Apply clustering to real problems: **dominant colors** in images and **grouping documents**.
- Run **basic checks** on any clustering result before trusting it.

---

# Chapter 1 — Introduction to Clustering

### 1.1 What clustering is for

Clustering groups rows so that rows in the same group are similar and rows in different groups aren't. There's no target to predict — the groups emerge from the data. Common uses:

- **Customer segmentation:** groups of customers who behave alike, for targeted marketing.
- **Grouping documents or news stories** by topic (Google News groups thousands of articles about the same event).
- **Image compression and color analysis:** reducing an image to a handful of colors.
- **Anomaly detection:** rows that don't fit any cluster well.
- **Exploring new data:** "what kinds of things are in here?"

Two families you'll use:

- **Hierarchical clustering** builds a tree of nested groups; you decide afterwards where to cut it.
- **k-means** splits data into exactly k groups around k centers.

### 1.2 A first look with SciPy

Imagine sightings of a rare animal recorded as map coordinates. Are there a few hotspots?

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.cluster.vq import kmeans, vq

rng = np.random.default_rng(42)
hotspots = [(2, 3), (8, 8), (9, 2)]
sightings = pd.DataFrame(np.vstack([rng.normal(c, 0.8, size=(40, 2)) for c in hotspots]),
                         columns=["x", "y"])

plt.scatter(sightings["x"], sightings["y"], s=15)
plt.title("Sightings")
plt.show()
```

**Hierarchical clustering** in two lines — build the tree, then cut it into 3 groups:

```python
merges = linkage(sightings[["x", "y"]], method="ward")
sightings["hier"] = fcluster(merges, t=3, criterion="maxclust")
```

**k-means** in SciPy: `kmeans` finds the centers, `vq` ("vector quantization") assigns each row to its nearest center:

```python
centers, distortion = kmeans(sightings[["x", "y"]].values, 3, seed=42)
sightings["kmeans"], _ = vq(sightings[["x", "y"]].values, centers)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.scatterplot(data=sightings, x="x", y="y", hue="hier", palette="deep", ax=axes[0])
axes[0].set_title("Hierarchical (ward)")
sns.scatterplot(data=sightings, x="x", y="y", hue="kmeans", palette="deep", ax=axes[1])
axes[1].plot(centers[:, 0], centers[:, 1], "kD", markersize=9)
axes[1].set_title("k-means (diamonds = centers)")
plt.show()
```

On clean, well-separated data like this, both methods find the same three hotspots. Real data is rarely this clean — the rest of the course is about what to do when it isn't.

`kmeans` also returns the **distortion**: the average distance from each row to its center. Lower means tighter clusters. (scikit-learn's "inertia" from Course 2 is a close cousin: the *sum of squared* distances.)

### 1.3 Preparing data: normalization

Clustering works with **distances**, so a feature with large numbers dominates one with small numbers. Before clustering, put features on a comparable scale. SciPy's `whiten` divides each column by its standard deviation, so every feature has a spread of 1:

```python
from scipy.cluster.vq import whiten

goals = np.array([4, 3, 2, 3, 1, 1, 2, 0, 1, 4], dtype=float)
wages = np.array([3000, 4500, 2500, 6000, 1200, 1500, 1800, 1000, 2000, 7000], dtype=float)

scaled_goals = whiten(goals)
print("Original std:", goals.std().round(2), " → after whiten:", scaled_goals.std().round(2))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].scatter(goals, wages); axes[0].set_title("Raw: wages dwarf goals")
axes[0].set_xlabel("goals"); axes[0].set_ylabel("weekly wage")
axes[1].scatter(whiten(goals), whiten(wages)); axes[1].set_title("Whitened: comparable spread")
axes[1].set_xlabel("goals (scaled)"); axes[1].set_ylabel("wage (scaled)")
plt.show()
```

Unscaled, a difference of 1,000 in wages would count a thousand times more than a difference of 1 goal. After whitening, one standard deviation of goals counts the same as one standard deviation of wages.

Two notes:

- `whiten` divides by the standard deviation but doesn't subtract the mean. That's fine for clustering, because shifting every value by the same amount doesn't change any distance. scikit-learn's `StandardScaler` does both.
- Be careful with **tiny numbers**: if a column's standard deviation is near zero (an almost-constant feature), whitening blows small noise up into big differences. Check `df.std()` first and drop near-constant columns.

### Chapter 1 exercises

**Exercise 1.1 — Normalize a table.** Create a DataFrame of 200 made-up football players with columns `goals` (Poisson with mean 3), `assists` (Poisson with mean 2), `minutes` (normal around 2,000, sd 600) and `wage` (normal around 40,000, sd 15,000). Whiten every column into new columns with a `scaled_` prefix, and check that each scaled column has a standard deviation of 1.

```python
rng = np.random.default_rng(0)
players = pd.DataFrame({
    "goals": rng.poisson(3, 200),
    # TODO: assists, minutes, wage
})
for col in list(players.columns):
    # TODO: players["scaled_" + col] = ...
    pass
# TODO: print the standard deviation of the scaled columns
```

> Hint: `whiten` uses the population standard deviation (`ddof=0`), so compare with `players[col].std(ddof=0)`.

**Exercise 1.2 — See the damage.** Cluster the players into 3 groups with k-means using the **raw** `goals` and `wage` columns, and again with the **whitened** columns. Plot both side by side, colored by cluster. What did the raw clustering actually split on?

**Exercise 1.3 — Normalizing tiny values.** Make an array of conversion rates like `[0.0012, 0.0031, 0.0007, 0.0025, 0.0009]`. Whiten it and look at the result. Then explain in one sentence why whitening is still correct here — and one situation where it would be dangerous.

### Chapter 1 quiz

1. Name three real uses of clustering.
2. What do SciPy's `kmeans` and `vq` each do?
3. What does `whiten` do to a column, and what doesn't it do?
4. Why doesn't skipping the mean-centering step matter for clustering?
5. Why can whitening a near-constant column be harmful?

### Chapter 1 solutions

**Exercise 1.1**

```python
rng = np.random.default_rng(0)
players = pd.DataFrame({
    "goals": rng.poisson(3, 200),
    "assists": rng.poisson(2, 200),
    "minutes": rng.normal(2000, 600, 200).clip(0),
    "wage": rng.normal(40000, 15000, 200).clip(5000),
}).astype(float)

for col in list(players.columns):
    players["scaled_" + col] = whiten(players[col])

print(players.filter(like="scaled_").std(ddof=0).round(3))
```

*Why:* `list(players.columns)` makes a copy of the column names before the loop adds new ones — looping over the live column list while adding columns would go wrong. `.clip()` keeps minutes and wages from going negative. Every scaled column has a standard deviation of exactly 1.

**Exercise 1.2**

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, cols, title in [(axes[0], ["goals", "wage"], "Raw"),
                        (axes[1], ["scaled_goals", "scaled_wage"], "Whitened")]:
    data = players[cols].values
    c, _ = kmeans(data, 3, seed=1)
    labels, _ = vq(data, c)
    ax.scatter(players["goals"], players["wage"], c=labels, cmap="viridis", s=15)
    ax.set_title(f"{title} features"); ax.set_xlabel("goals"); ax.set_ylabel("wage")
plt.show()
```

*Why:* both plots use the original axes so you can compare. The raw clustering makes three horizontal bands — it split on wage alone, because wage differences (thousands) swamp goal differences (single digits). The whitened version uses both features.

**Exercise 1.3**

```python
rates = np.array([0.0012, 0.0031, 0.0007, 0.0025, 0.0009])
print(whiten(rates).round(2))
```

*Why:* whitening turns them into values around 0.7–3.3, because it divides by their (tiny) standard deviation. That's correct when the differences are real — a 0.0031 rate is genuinely four times a 0.0007 rate. It's dangerous when a column is nearly constant and its small differences are just **measurement noise**: whitening would give that noise the same weight as real features.

**Quiz answers**

1. Any three of: customer segmentation, grouping documents or news, image color reduction, anomaly detection, exploring new data.
2. `kmeans` finds the cluster centers (and the distortion); `vq` assigns each row to its nearest center.
3. It divides each column by its standard deviation; it doesn't subtract the mean.
4. Distances between rows don't change when every row is shifted by the same amount.
5. It scales tiny noise up to the same importance as meaningful features.

---

# Chapter 2 — Hierarchical Clustering

### 2.1 Linkage methods in practice

`linkage` builds the tree by repeatedly merging the two closest clusters. The **method** defines "closest":

| Method | Cluster distance | Behavior |
|---|---|---|
| `single` | closest pair of points | follows chains; good for odd, connected shapes; sensitive to noise |
| `complete` | farthest pair of points | compact clusters; sensitive to outliers |
| `average` | average of all pairs | in between |
| `centroid` | distance between cluster means | can produce odd inversions in the tree |
| `ward` | increase in within-cluster variance | compact, even-sized clusters; good default |

Different methods can give very different answers on data with unusual shapes. Here's a classic test — two interlocking half-moons:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.cluster.vq import whiten
from sklearn.datasets import make_moons

moons, _ = make_moons(n_samples=300, noise=0.05, random_state=0)
moons = whiten(moons)

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, method in zip(axes, ["single", "complete", "average", "ward"]):
    labels = fcluster(linkage(moons, method=method), t=2, criterion="maxclust")
    ax.scatter(moons[:, 0], moons[:, 1], c=labels, cmap="coolwarm", s=10)
    ax.set_title(method)
plt.show()
```

Only `single` linkage traces each moon correctly: it joins points through chains of near neighbors. The others cut straight across because they prefer round, compact clusters. On blob-shaped data (the common case), `ward` is usually best; when clusters are long or curved, `single` can win — as long as there's little noise bridging the groups.

### 2.2 Visualizing clusters

A colored scatter plot is the quickest check. seaborn's `hue` colors by cluster and adds a legend:

```python
rng = np.random.default_rng(7)
comic_con = pd.DataFrame(np.vstack([
    rng.normal((30, 20), (6, 4), size=(80, 2)),     # one group of attendees
    rng.normal((60, 45), (8, 5), size=(60, 2)),     # another
]), columns=["x_coordinate", "y_coordinate"])
comic_con["x_scaled"] = whiten(comic_con["x_coordinate"])
comic_con["y_scaled"] = whiten(comic_con["y_coordinate"])

merges = linkage(comic_con[["x_scaled", "y_scaled"]], method="ward")
comic_con["cluster"] = fcluster(merges, t=2, criterion="maxclust")

sns.scatterplot(data=comic_con, x="x_coordinate", y="y_coordinate", hue="cluster", palette="deep")
plt.title("Comic-con attendee positions, 2 clusters")
plt.show()
```

Plot with the **original** columns even though you clustered on scaled ones — people understand real units.

### 2.3 How many clusters? Reading the dendrogram

```python
plt.figure(figsize=(10, 4))
dendrogram(merges, no_labels=True)
plt.axhline(10, color="red", linestyle="--")
plt.ylabel("Merge distance")
plt.title("Dendrogram")
plt.show()
```

Look for the **longest vertical lines that no horizontal merge crosses**: a horizontal cut through that stretch is stable — you could move it up or down a lot without changing the number of clusters. Here there's a huge gap above the final merges, so 2 clusters is clearly right.

To cut at a height rather than a count:

```python
labels_at_10 = fcluster(merges, t=10, criterion="distance")
print("Clusters when cutting at height 10:", len(np.unique(labels_at_10)))
```

When the dendrogram shows no clear gap, the data may not have strong cluster structure — or the right number depends on how you'll use the clusters. That's a business question as much as a statistical one.

### 2.4 The cost of hierarchical clustering

Hierarchical clustering compares every pair of points. Time and memory grow roughly with the **square** of the number of rows — double the data, four times the work (or worse). Measure it:

```python
import time

sizes = [500, 1000, 2000, 4000]
times = []
for n in sizes:
    pts = rng.normal(size=(n, 2))
    t0 = time.perf_counter()
    linkage(pts, method="ward")
    times.append(time.perf_counter() - t0)
    print(f"{n:>5} points: {times[-1]:.3f}s")

plt.plot(sizes, times, "o-")
plt.xlabel("Number of points"); plt.ylabel("Seconds")
plt.title("linkage() runtime grows faster than the data")
plt.show()
```

The memory side is often what stops you first: the pairwise distances for 100,000 rows need about 40 GB. For large data, cluster a **random sample** hierarchically to understand the structure and choose k, then run k-means on everything.

### Chapter 2 exercises

**Exercise 2.1 — Linkage on blobs with an outlier group.** Make three blobs with `make_blobs(n_samples=[150, 150, 8], centers=[(0, 0), (6, 0), (3, 12)], cluster_std=[1, 1, 0.5], random_state=2)` — two big groups and a tiny far-away one. Cluster into 3 with `single`, `complete` and `ward`, and plot each. Which methods find the tiny group?

**Exercise 2.2 — Choose a cut.** For the comic-con merges, compute the number of clusters at every cut height from 0.5 to 15 in steps of 0.5, and plot clusters against height. The long flat stretches are stable choices. Which counts are most stable?

```python
heights = np.arange(0.5, 15.5, 0.5)
counts = [___ for h in heights]   # TODO: number of clusters when cutting at height h
# TODO: plot heights against counts with plt.step
```

**Exercise 2.3 — Sample, then assign.** Generate 50,000 points from 4 blobs. Run `ward` hierarchical clustering on a random sample of 2,000, cut into 4 clusters, compute each cluster's mean (its centroid), then assign all 50,000 points to the nearest centroid with SciPy's `vq`. Time the whole thing.

### Chapter 2 quiz

1. Which linkage method can follow long, curved clusters?
2. Why plot clusters using the original units rather than the scaled ones?
3. On a dendrogram, what makes a cut height a good choice?
4. Roughly how does hierarchical clustering's run time grow with the number of rows?
5. How can you use hierarchical clustering on a dataset too big for it?

### Chapter 2 solutions

**Exercise 2.1**

```python
from sklearn.datasets import make_blobs

pts, _ = make_blobs(n_samples=[150, 150, 8], centers=[(0, 0), (6, 0), (3, 12)],
                    cluster_std=[1, 1, 0.5], random_state=2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, method in zip(axes, ["single", "complete", "ward"]):
    labels = fcluster(linkage(pts, method=method), t=3, criterion="maxclust")
    ax.scatter(pts[:, 0], pts[:, 1], c=labels, cmap="viridis", s=10)
    ax.set_title(f"{method}: sizes {np.bincount(labels)[1:].tolist()}")
plt.show()
```

*Why:* the tiny group is far from everything, so most methods separate it. The interesting differences are in the two big blobs: `single` may chain them together if a few points bridge the gap, while `ward` keeps them as two compact groups. Because ward favors even-sized clusters, on some data it will rather split a big blob than isolate a tiny group — always check the cluster sizes.

**Exercise 2.2**

```python
heights = np.arange(0.5, 15.5, 0.5)
counts = [len(np.unique(fcluster(merges, t=h, criterion="distance"))) for h in heights]
plt.step(heights, counts, where="post")
plt.xlabel("Cut height"); plt.ylabel("Number of clusters")
plt.show()
```

*Why:* the curve drops quickly at low heights (many tiny clusters merging) and then sits flat at 2 for a long stretch — the most stable choice, matching the two groups we generated. A long flat stretch at a count means that clustering doesn't depend on exactly where you cut.

**Exercise 2.3**

```python
import time
from scipy.cluster.vq import vq

big, _ = make_blobs(n_samples=50_000, centers=4, cluster_std=1.2, random_state=5)
t0 = time.perf_counter()
idx = rng.choice(len(big), 2000, replace=False)
sample = big[idx]
sample_labels = fcluster(linkage(sample, method="ward"), t=4, criterion="maxclust")
centroids = np.array([sample[sample_labels == k].mean(axis=0) for k in range(1, 5)])
all_labels, _ = vq(big, centroids)
print(f"Done in {time.perf_counter() - t0:.2f}s; cluster sizes: {np.bincount(all_labels).tolist()}")
```

*Why:* the hierarchical part only touches 2,000 rows, so it's fast; assigning 50,000 rows to 4 centroids is trivial. Running `linkage` on all 50,000 would need around 10 GB of memory for the distances. This "sample, cluster, assign" pattern is how you use hierarchical insight on big data.

**Quiz answers**

1. `single` linkage.
2. People understand real units; scaled values are only for the algorithm.
3. It sits in a long stretch where no merges happen, so the number of clusters is stable over a wide range of heights.
4. Roughly with the square of the number of rows (or worse), in both time and memory.
5. Cluster a random sample, compute the cluster centroids, then assign every row to its nearest centroid.

---

# Chapter 3 — k-means Clustering

### 3.1 k-means in SciPy

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.vq import kmeans, vq, whiten

rng = np.random.default_rng(3)
df = pd.DataFrame(np.vstack([
    rng.normal((2, 2), 0.6, size=(100, 2)),
    rng.normal((6, 3), 0.8, size=(100, 2)),
    rng.normal((4, 7), 0.7, size=(100, 2)),
]), columns=["x", "y"])
df["x_scaled"] = whiten(df["x"])
df["y_scaled"] = whiten(df["y"])
X = df[["x_scaled", "y_scaled"]].values

centers, distortion = kmeans(X, 3, seed=1)
df["cluster"], _ = vq(X, centers)

sns.scatterplot(data=df, x="x", y="y", hue="cluster", palette="deep")
plt.title(f"k-means, k=3 (distortion {distortion:.3f})")
plt.show()
```

SciPy's `kmeans` runs the algorithm several times from different starts (`iter=20` by default) and keeps the result with the lowest distortion — like scikit-learn's `n_init`.

k-means is **much faster** than hierarchical clustering: each round only compares every point with k centers, so time grows roughly in proportion to the number of rows.

### 3.2 Choosing k: the elbow method

Distortion always falls as k increases, so look for the bend:

```python
ks = range(1, 9)
distortions = [kmeans(X, k, seed=1)[1] for k in ks]

plt.plot(ks, distortions, "o-")
plt.xlabel("k"); plt.ylabel("Distortion")
plt.title("Elbow plot")
plt.show()
```

The curve drops steeply to k = 3 and then flattens: 3 is the elbow.

### 3.3 Choosing k: the silhouette score

The elbow is a judgment by eye. The **silhouette score** gives a number. For each row:

- **a** = average distance to the other rows in its own cluster,
- **b** = average distance to the rows of the nearest *other* cluster,
- silhouette = (b − a) / max(a, b).

It ranges from −1 to 1: near 1 means the row sits snugly in its cluster and far from others; near 0 means it's on a border; negative means it's probably in the wrong cluster. Average it over all rows and pick the k with the highest average.

```python
from sklearn.metrics import silhouette_score

for k in range(2, 8):
    c, _ = kmeans(X, k, seed=1)
    labels, _ = vq(X, c)
    print(f"k={k}: silhouette {silhouette_score(X, labels):.3f}")
```

k = 3 scores highest. Use the elbow and silhouette together; when they disagree, look at the clusters and think about what's useful.

### 3.4 When there are no clusters

k-means will always return k clusters, **even when the data has no grouping at all**. Uniform data is the extreme case:

```python
uniform = rng.uniform(0, 10, size=(300, 2))
uni_dist = [kmeans(uniform, k, seed=1)[1] for k in ks]
uni_sil = []
for k in range(2, 9):
    c, _ = kmeans(uniform, k, seed=1)
    uni_sil.append(silhouette_score(uniform, vq(uniform, c)[0]))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
c4, _ = kmeans(uniform, 4, seed=1)
axes[0].scatter(uniform[:, 0], uniform[:, 1], c=vq(uniform, c4)[0], cmap="viridis", s=10)
axes[0].set_title("k-means happily makes 4 'clusters'")
axes[1].plot(ks, uni_dist, "o-"); axes[1].set_title("No clear elbow"); axes[1].set_xlabel("k")
axes[2].plot(range(2, 9), uni_sil, "o-"); axes[2].set_title("Flat, middling silhouettes"); axes[2].set_xlabel("k")
plt.show()
```

The clusters look neat but mean nothing — they're just slices of an even spread. Warning signs: **a smooth elbow curve with no bend, and silhouette scores that are low and similar across k.** When you see those, the honest answer may be "there are no natural groups here" — though slicing can still be *useful* (for example, splitting a delivery area into regions).

### 3.5 Limitations of k-means

- **You must choose k.**
- **It assumes round, similarly-sized clusters.** It struggles with long, curved or very unequal clusters (try it on the half-moons from Chapter 2).
- **Results depend on the random start**; multiple restarts help, and fixing the seed makes results repeatable.
- **Outliers pull centers** toward them, because centers are means.
- **It needs numeric features**, and distances only make sense after scaling.

See the seed effect — with a single start per run, results can differ:

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, seed in zip(axes, [0, 1, 2]):
    c, d = kmeans(X, 5, iter=1, seed=seed)
    ax.scatter(df["x"], df["y"], c=vq(X, c)[0], cmap="tab10", s=10)
    ax.set_title(f"k=5, seed {seed}, one start: distortion {d:.3f}")
plt.show()
```

With k = 5 on three real groups, the algorithm must split some groups, and *which* ones it splits depends on where it started. That's another hint that 5 is the wrong k.

### Chapter 3 exercises

**Exercise 3.1 — Elbow and silhouette together.** Generate 5 blobs with `make_blobs(n_samples=500, centers=5, cluster_std=1.5, random_state=8)`, whiten them, and plot the elbow and silhouette scores side by side for k = 2–10. Do they agree?

**Exercise 3.2 — Unequal clusters.** Make one big blob (500 points, std 2) and two small ones (30 points each, std 0.4) placed near its edge. Run k-means with k = 3 and plot the result. What goes wrong, and which method from Chapter 2 does better?

```python
rng = np.random.default_rng(4)
data = np.vstack([
    rng.normal((0, 0), 2.0, size=(500, 2)),
    # TODO: two small blobs of 30 points, std 0.4, near (4, 4) and (4, -4)
])
# TODO: k-means with k=3, plot; then try hierarchical "ward" and "single"
```

**Exercise 3.3 — Outliers pull centers.** Add 10 extreme points at around (40, 40) to the three-blob data from 3.1 (the `df` data, before whitening). Run k-means with k = 3 on whitened data with and without the outliers, and compare the centers. Then find a way to detect the outliers from the clustering result itself, remove them, and refit.

> Hint: look at how many rows each cluster has (`np.bincount(labels)`).

### Chapter 3 quiz

1. Why is k-means faster than hierarchical clustering on large data?
2. What does a silhouette score near 0 mean for a row?
3. You get a smooth elbow curve and silhouettes around 0.35 for every k. What does that suggest?
4. Name two kinds of cluster shape k-means handles badly.
5. Why do outliers affect k-means centers?

### Chapter 3 solutions

**Exercise 3.1**

```python
from sklearn.datasets import make_blobs

pts, _ = make_blobs(n_samples=500, centers=5, cluster_std=1.5, random_state=8)
pts = whiten(pts)
ks2 = range(2, 11)
dist, sil = [], []
for k in ks2:
    c, d = kmeans(pts, k, seed=1)
    dist.append(d)
    sil.append(silhouette_score(pts, vq(pts, c)[0]))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ks2, dist, "o-"); axes[0].set_title("Elbow"); axes[0].set_xlabel("k")
axes[1].plot(ks2, sil, "o-"); axes[1].set_title("Silhouette"); axes[1].set_xlabel("k")
plt.show()
print("Best k by silhouette:", list(ks2)[int(np.argmax(sil))])
```

*Why:* with overlapping blobs, the elbow is softer, and the silhouette may peak at 4 or 5 — two blobs that sit close together can look like one. When the methods disagree by one, plot both options and decide which grouping is more useful.

**Exercise 3.2**

```python
from scipy.cluster.hierarchy import linkage, fcluster

rng = np.random.default_rng(4)
data = np.vstack([
    rng.normal((0, 0), 2.0, size=(500, 2)),
    rng.normal((4, 4), 0.4, size=(30, 2)),
    rng.normal((4, -4), 0.4, size=(30, 2)),
])
w = whiten(data)
c, _ = kmeans(w, 3, seed=1)
results = {"k-means": vq(w, c)[0],
           "ward": fcluster(linkage(w, "ward"), 3, "maxclust"),
           "single": fcluster(linkage(w, "single"), 3, "maxclust")}

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (name, labels) in zip(axes, results.items()):
    ax.scatter(data[:, 0], data[:, 1], c=labels, cmap="viridis", s=8)
    ax.set_title(name)
plt.show()
```

*Why:* k-means tends to slice the big blob into pieces and lump the small blobs in with parts of it, because it prefers clusters of similar size and spread. Ward has a similar bias. Single linkage may isolate the tight small blobs — but it's fragile when the gaps are bridged by noise points. For clusters of very different sizes and densities, density-based methods like **DBSCAN** (`sklearn.cluster.DBSCAN`) are often the better tool.

**Exercise 3.3**

```python
raw = df[["x", "y"]].values
with_outliers = np.vstack([raw, rng.normal((40, 40), 1, size=(10, 2))])

for name, data in [("clean", raw), ("with outliers", with_outliers)]:
    sd = data.std(axis=0)
    c, _ = kmeans(data / sd, 3, seed=1)
    print(name, "centers (original units):\n", (c * sd).round(2))

w = with_outliers / with_outliers.std(axis=0)
c, _ = kmeans(w, 3, seed=1)
labels, dists = vq(w, c)
sizes = np.bincount(labels)
print("Cluster sizes:", sizes.tolist())

small = np.where(sizes < 0.05 * len(w))[0]           # clusters holding < 5% of rows
keep = ~np.isin(labels, small)
c2, _ = kmeans(w[keep], 3, seed=1)
print("After dropping the tiny cluster:\n", (c2 * with_outliers.std(axis=0)).round(2))
```

*Why:* dividing by `sd` is what `whiten` does, and multiplying centers by `sd` converts them back to original units. With the outliers, one center moves off to the outliers and two real groups get merged into one. The outliers here form their own tight group, so they aren't far from *their* center — trimming the most distant points wouldn't remove them. Checking **cluster sizes** catches it: one cluster holds only 10 rows. Dropping that cluster and refitting gets the three real centers back. In real projects, look at the trimmed points — they may be errors, or the most interesting rows in the data.

**Quiz answers**

1. Each round compares every point only with k centers, not with every other point.
2. It sits on the border between two clusters.
3. The data probably has no strong natural clusters.
4. Any two of: long or curved clusters, clusters of very different sizes, clusters of very different densities.
5. Centers are means, and means are pulled toward extreme values.

---

# Chapter 4 — Clustering in the Real World

### 4.1 Dominant colors in an image

A color image is a grid of pixels, each with three numbers: red, green and blue (RGB), from 0 to 255. Treat every pixel as a row with three features and cluster them: the cluster centers are the image's **dominant colors**.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans, vq, whiten
from sklearn.datasets import load_sample_image

image = load_sample_image("china.jpg")       # 427 x 640 pixels, ships with scikit-learn
plt.imshow(image); plt.axis("off"); plt.title("Original"); plt.show()

pixels = image.reshape(-1, 3).astype(float)  # one row per pixel: R, G, B
print(pixels.shape)
```

`reshape(-1, 3)` flattens the 2D grid into a list of 273,280 pixels; `-1` means "work out this size yourself".

Whiten, choose k with an elbow plot on a sample of pixels, then find the colors:

```python
rng = np.random.default_rng(0)
sample = pixels[rng.choice(len(pixels), 10_000, replace=False)]
std = sample.std(axis=0)
sample_w = sample / std

distortions = [kmeans(sample_w, k, seed=1)[1] for k in range(1, 9)]
plt.plot(range(1, 9), distortions, "o-"); plt.xlabel("k"); plt.ylabel("Distortion")
plt.title("How many dominant colors?"); plt.show()
```

The bend is soft — images rarely have crisp clusters. Pick k = 5, then convert the centers back to real RGB values by multiplying by the standard deviations:

```python
k = 5
centers_w, _ = kmeans(sample_w, k, seed=1)
colors = (centers_w * std).clip(0, 255) / 255     # back to RGB, scaled 0–1 for plotting

labels, _ = vq(pixels / std, centers_w)
shares = np.bincount(labels, minlength=k) / len(labels)

order = np.argsort(shares)[::-1]
plt.figure(figsize=(8, 1.5))
plt.imshow([colors[order]])
plt.xticks(range(k), [f"{s:.0%}" for s in shares[order]]); plt.yticks([])
plt.title("Dominant colors and share of the image")
plt.show()
```

You can also **recolor** the image using only those 5 colors — a form of compression:

```python
posterized = colors[labels].reshape(image.shape)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].imshow(image); axes[0].set_title("Original"); axes[0].axis("off")
axes[1].imshow(posterized); axes[1].set_title(f"{k} colors"); axes[1].axis("off")
plt.show()
```

`colors[labels]` looks up each pixel's center color — a neat NumPy trick called fancy indexing.

### 4.2 Grouping documents

Documents need to become numbers first. As in Course 2, **tf-idf** gives each word a weight that's high when it's frequent in this document but rare overall. Here are 15 short (made-up) film plots in three genres:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

plots = [
    "A detective hunts a killer after a murder in the city",
    "Police detectives investigate a murder and a missing witness",
    "A retired police detective returns to solve one last murder case",
    "An undercover police officer hunts the killer behind a string of murders",
    "A detective and a lawyer search for the killer before the trial",
    "Astronauts travel through space to an alien planet",
    "Robots and astronauts fight for control of a space station near the planet Mars",
    "An alien signal from deep space reaches a planet on the edge of the galaxy",
    "A pilot crash lands on an alien planet and must repair her spaceship to return to space",
    "Robots from the future travel through space to an alien planet",
    "Two strangers fall in love during a summer romance in Paris",
    "A bride falls in love with the wedding photographer before her wedding",
    "Childhood friends fall in love again at a school reunion",
    "A busy chef finds love and romance with a food critic",
    "A widower learns to love again after a romance with a musician",
]
tfidf = TfidfVectorizer(stop_words="english")
matrix = tfidf.fit_transform(plots)
words = tfidf.get_feature_names_out()
print(matrix.shape)
```

SciPy's `kmeans` needs a regular (dense) array, and documents of different length should compare by **direction** rather than size, so normalize each row to length 1:

```python
from sklearn.preprocessing import normalize

dense = normalize(matrix).toarray()
centers, _ = kmeans(dense, 3, seed=2)
doc_labels, _ = vq(dense, centers)

for c in range(3):
    top = centers[c].argsort()[::-1][:6]
    print(f"Cluster {c}: {[words[i] for i in top]}")
    for plot, lab in zip(plots, doc_labels):
        if lab == c:
            print("   -", plot[:60])
```

The top words per center name each cluster, and each cluster lines up with one genre: crime, science fiction and romance. That works here because plots within a genre share words (detective, murder; space, planet; love, romance). Real plot summaries share far fewer exact words, so on real collections you'd usually cluster after reducing dimensions with `TruncatedSVD` (Course 2, Chapter 3), which groups related words together.

For big collections, `toarray()` would use too much memory; then use scikit-learn's `KMeans`, which accepts sparse matrices directly.

### 4.3 Clustering with many features

Real tables have many features. The steps are the same, but you can't eyeball the result in one scatter plot, so you need other checks. Cluster the penguins by their four body measurements:

```python
import seaborn as sns

penguins = sns.load_dataset("penguins").dropna()
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
Xp = whiten(penguins[features].values)

sil = {}
from sklearn.metrics import silhouette_score
for k in range(2, 7):
    c, _ = kmeans(Xp, k, seed=3)
    sil[k] = silhouette_score(Xp, vq(Xp, c)[0])
print({k: round(v, 3) for k, v in sil.items()})

centers, _ = kmeans(Xp, 3, seed=3)
penguins["cluster"], _ = vq(Xp, centers)
```

### 4.4 Basic checks before you trust clusters

**1. Cluster sizes.** A cluster with 2% of the rows might be outliers; one with 90% means the clustering found little.

```python
print(penguins["cluster"].value_counts().sort_index())
```

**2. Cluster profiles.** Mean of each feature by cluster, in original units. Can you describe each cluster in a sentence?

```python
print(penguins.groupby("cluster")[features].mean().round(1))
```

**3. Compare with anything you know.** Here we know the species — the clusters weren't trained on it:

```python
print(pd.crosstab(penguins["cluster"], penguins["species"]))
print(pd.crosstab(penguins["cluster"], penguins["sex"]))
```

**4. Look at pairs of features.** `pairplot` draws every pair of features, colored by cluster:

```python
sns.pairplot(penguins, vars=features, hue="cluster", palette="deep", plot_kws={"s": 12})
plt.show()
```

**5. Check stability.** Rerun with different seeds or on a random 80% of the rows. If cluster membership changes a lot, the clusters aren't robust.

In this example the three clusters line up closely with the three species: one is all Gentoo (the big penguins with long flippers), one is mostly Adelie and one mostly Chinstrap, with a few Adelie and Chinstrap penguins swapped, because those two species are similar in size. Cluster sizes and profiles make sense, and the sex crosstab shows the clusters aren't just "males vs. females".

Notice, though, that the silhouette score preferred **k = 2** (Gentoo vs. everyone else), because that's the single biggest difference in these four features. Statistics tell you where the strongest structure is; they don't know what you care about. That's the most important lesson of the course: **clusters reflect the features you give them**, and choosing k — and the features — is a judgment you make with the purpose in mind.

### Chapter 4 exercises

**Exercise 4.1 — Colors of your own image.** Load a photo of your own (`plt.imread("photo.jpg")`), find its 6 dominant colors on a 10,000-pixel sample, and show the color bar with shares. If the image has an alpha channel (4 values per pixel, common in PNGs), drop it with `image[:, :, :3]`. Note: `plt.imread` returns values from 0 to 1 for PNG files but 0 to 255 for JPEGs.

**Exercise 4.2 — Better document clusters.** Rerun the document clustering with `TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)` and try k = 2, 3 and 4. For each k, print the top words per cluster and the silhouette score (use `silhouette_score(dense, labels, metric="cosine")`). Which k makes the most sense?

**Exercise 4.3 — Fewer, chosen features.** Cluster the penguins into 3 using only `bill_length_mm` and `bill_depth_mm`. Compare the crosstab with species to the one from 4.4. Then try a "clever" ratio feature, `bill_length_mm / bill_depth_mm`, together with `body_mass_g / flipper_length_mm`. Which feature set matches species best — and what does that tell you about engineered features?

### Chapter 4 quiz

1. In dominant-color clustering, what is one row and what are its features?
2. How do you turn whitened cluster centers back into real RGB colors?
3. Why normalize document vectors to length 1 before k-means?
4. Name four basic checks to run on a clustering result.
5. The silhouette score preferred 2 penguin clusters, but there are 3 species. What does that teach you?

### Chapter 4 solutions

**Exercise 4.1**

```python
# Replace "photo.jpg" with your own file path.
my_image = plt.imread("photo.jpg")[:, :, :3].astype(float)
if my_image.max() <= 1.0:
    my_image *= 255
px = my_image.reshape(-1, 3)
samp = px[rng.choice(len(px), min(10_000, len(px)), replace=False)]
sd = samp.std(axis=0)
cent, _ = kmeans(samp / sd, 6, seed=1)
lab, _ = vq(px / sd, cent)
cols = (cent * sd).clip(0, 255) / 255
share = np.bincount(lab, minlength=6) / len(lab)
o = np.argsort(share)[::-1]
plt.figure(figsize=(8, 1.5)); plt.imshow([cols[o]])
plt.xticks(range(6), [f"{s:.0%}" for s in share[o]]); plt.yticks([]); plt.show()
```

*Why:* the check for `max() <= 1.0` handles both PNG (0–1) and JPEG (0–255) files. Photos with a single dominant subject (sky, grass) give one big share; busy scenes spread more evenly.

**Exercise 4.2**

```python
for k in [2, 3, 4]:
    tf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    dense_k = normalize(tf.fit_transform(plots)).toarray()
    w = tf.get_feature_names_out()
    cen, _ = kmeans(dense_k, k, seed=2)
    lab, _ = vq(dense_k, cen)
    print(f"k={k}: silhouette (cosine) {silhouette_score(dense_k, lab, metric='cosine'):.3f}")
    for c in range(k):
        print("   ", c, [w[i] for i in cen[c].argsort()[::-1][:5]])
```

*Why:* `sublinear_tf=True` uses log(1 + count) instead of the raw count, so a word repeated five times doesn't count five times as much — useful for longer documents. With text, silhouette scores are low in absolute terms (documents share few words), so compare them between settings rather than against a fixed bar. k = 3 should give the crime, science-fiction and romance groups.

**Exercise 4.3**

```python
for name, cols in [("bill length + depth", ["bill_length_mm", "bill_depth_mm"])]:
    Xb = whiten(penguins[cols].values)
    cb, _ = kmeans(Xb, 3, seed=3)
    print(name); print(pd.crosstab(vq(Xb, cb)[0], penguins["species"]))

penguins["bill_ratio"] = penguins["bill_length_mm"] / penguins["bill_depth_mm"]
penguins["mass_per_flipper"] = penguins["body_mass_g"] / penguins["flipper_length_mm"]
Xr = whiten(penguins[["bill_ratio", "mass_per_flipper"]].values)
c_r, _ = kmeans(Xr, 3, seed=3)
print("ratios"); print(pd.crosstab(vq(Xr, c_r)[0], penguins["species"]))
```

*Why:* bill length and depth alone match species about as well as all four features — biologists use exactly these to tell the species apart. The ratio features do **worse**: the bill ratio separates Gentoo well, but squashing length and depth into one number throws away the difference between Adelie (short bills) and Chinstrap (long bills, but similarly deep). Engineered features can help or hurt; always check them against what you know.

**Quiz answers**

1. One pixel; its features are its red, green and blue values.
2. Multiply each center by the standard deviations used for whitening.
3. So documents are compared by their mix of words (direction), not by length.
4. Any four of: cluster sizes, cluster profiles, comparison with known labels, pair plots, stability across seeds or samples, silhouette scores.
5. Statistics find the strongest structure in the features you give them, which may not be the grouping you care about — choose features and k with your purpose in mind.

---

# Course project — City Climate Clusters

### The brief

A relocation website wants to help people find US cities with a climate like the one they love. Group cities by climate, give each group a name a user would recognize ("hot and humid", "mild and dry"…), and build a "cities with a climate like…" feature.

### Data

**NOAA U.S. Climate Normals (1991–2020)** — 30-year averages for thousands of weather stations: monthly average high and low temperatures, precipitation, and (for some stations) snowfall. Download the monthly normals from NOAA's National Centers for Environmental Information ("U.S. Climate Normals"). You'll need to join stations to city names using the station metadata. If that's too much wrangling, choose the 200–300 stations closest to large cities.

### Steps

1. **Repo and README** (`city-climate-clusters`), problem statement first.
2. **Build features per city**: for example, the average high in January and July, the average low in January, annual precipitation, the number of months with more than 3 inches of rain, annual snowfall, and the summer–winter temperature range. Explain each feature's purpose in the README.
3. **Clean.** Drop stations with missing months; check for near-constant columns before whitening.
4. **Hierarchical first.** Ward dendrogram on all cities. Where are the stable cuts?
5. **k-means.** Elbow and silhouette for k = 2–12. Choose k using both, plus the dendrogram.
6. **Check** sizes, profiles (in °F and inches), stability across seeds, and a pair plot.
7. **Name** every cluster and write a one-line description a website visitor would understand.
8. **Map it.** Scatter plot of longitude vs. latitude colored by cluster. Do the clusters make geographic sense?
9. **"Cities like…"** function: given a city, return the five cities closest to it in whitened feature space, with their cluster names.
10. **README** for the product manager: the groups, how they were found, limitations (for example, whether elevation or microclimates were captured).

### What "done" looks like

| Area | Done when… |
|---|---|
| Features | Each feature explained; whitening and near-constant checks done |
| Choosing k | Dendrogram, elbow and silhouette all shown; choice justified |
| Checks | Sizes, profiles, stability and pair plot reported |
| Names | Every cluster has a plain-English name and description |
| Map | Clusters shown on a map, with comments on what's surprising |
| Similar cities | Function works for any city and returns sensible matches |

### Stretch goals

- Compare with `DBSCAN` from scikit-learn: does it find any unusual climates that don't fit any group?
- Add humidity or sunshine data if you can find it, and see whether the clusters change.
- Turn "cities like…" into a tiny web page or API — a warm-up for Capstone 1.

---

# Cheat sheet

```python
from scipy.cluster.vq import whiten, kmeans, vq
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import silhouette_score

Xw = whiten(X)                                     # divide each column by its std
centers, distortion = kmeans(Xw, k, seed=0)        # find k centers
labels, distances = vq(Xw, centers)                # assign rows to nearest center

Z = linkage(Xw, method="ward")                     # single | complete | average | centroid | ward
fcluster(Z, t=3, criterion="maxclust")             # cut into 3 clusters
fcluster(Z, t=10, criterion="distance")            # cut at height 10
dendrogram(Z, no_labels=True)

silhouette_score(Xw, labels)                       # −1 … 1, higher is better
```

| Situation | Reach for |
|---|---|
| Fewer than ~10k rows, want the whole structure | Hierarchical, ward linkage, dendrogram |
| Many rows | k-means (or sample → hierarchical → assign) |
| Long or curved clusters | Single linkage (or DBSCAN) |
| Clusters of very different size or density | DBSCAN |
| Choosing k | Elbow + silhouette + dendrogram + usefulness |
| Images | Pixels as RGB rows → k-means |
| Documents | tf-idf → normalize → k-means; top words name the clusters |

# Glossary

- **Clustering:** grouping similar rows without a target.
- **Whitening / normalization:** rescaling features so they're comparable (here, dividing by the standard deviation).
- **Linkage method:** how distance between clusters is defined.
- **Dendrogram:** the tree of merges; height = merge distance.
- **Centroid / distortion:** a cluster's mean point / average distance from rows to their centroid.
- **Vector quantization (`vq`):** assigning each row to its nearest center.
- **Elbow method:** choosing k where distortion stops dropping steeply.
- **Silhouette score:** how well each row fits its cluster compared with the next nearest; −1 to 1.
- **Dominant colors:** cluster centers of an image's pixel colors.
- **tf-idf:** word weights that favor words frequent in a document but rare overall.
- **DBSCAN:** a density-based clustering method that handles odd shapes and marks outliers.

**Next:** Part 2 starts with Course 7 — Dimensionality Reduction in Python.
