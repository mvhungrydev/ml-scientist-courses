# Course 2 — Unsupervised Learning in Python

*Part 1: Core supervised and unsupervised learning · My version of DataCamp's "Unsupervised Learning in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1 (the fit/predict pattern, train/test thinking, scaling, pipelines) |
| You'll use | scikit-learn, SciPy, pandas, NumPy, matplotlib, seaborn |
| You'll finish with | A customer-segmentation and product-recommender project in its own Git repo |

---

## How to use this course

Same structure as Course 1: lessons (type the code yourself), exercises with `TODO`s, hints, then solutions, plus a quiz per chapter. Start a fresh notebook for each chapter.

No extra installs are needed beyond Course 1's setup; SciPy comes with scikit-learn.

### Learning goals

By the end of this course you can:

- Explain what **unsupervised learning** is for, and how it differs from supervised learning.
- Group data with **k-means** and **hierarchical clustering**, choose the number of clusters, and judge whether the clusters mean anything.
- Visualize high-dimensional data in 2D with **t-SNE**.
- Use **PCA** to decorrelate features, measure how many dimensions the data really has, and shrink it.
- Turn text into numbers with **tf-idf**, and cluster documents.
- Use **NMF** to find interpretable parts — topics in text, strokes in images.
- Build a simple **recommender** with cosine similarity.

---

# Chapter 1 — Clustering for Dataset Exploration

### 1.1 Learning without answers

In Course 1, every training row came with the right answer (`y`). In **unsupervised learning** there's no `y` at all — just `X`. The model's job is to find structure on its own:

- **Clustering:** group similar rows together (customer segments, types of network traffic, similar documents).
- **Dimension reduction:** describe the data with fewer features while keeping what matters (for visualization, compression or speeding up other models).

Because there's no right answer, there's no accuracy score to optimize. Judging the result takes more care: you'll use internal measures (how tight are the clusters?), comparisons with any labels you happen to have, and — most important — whether the result makes sense to someone who knows the domain.

### 1.2 k-means clustering

**k-means** splits the data into *k* groups, where you choose *k*. It works like this:

1. Place *k* cluster centers (**centroids**) at random.
2. Assign each point to its nearest centroid.
3. Move each centroid to the mean of the points assigned to it.
4. Repeat steps 2–3 until nothing changes.

Start with toy data where you can see the answer:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

points, _ = make_blobs(n_samples=300, centers=3, cluster_std=1.2, random_state=7)
plt.scatter(points[:, 0], points[:, 1], alpha=0.5)
plt.title("Unlabeled points")
plt.show()

model = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = model.fit_predict(points)       # fit, then label each training point

plt.scatter(points[:, 0], points[:, 1], c=labels, alpha=0.5)
centroids = model.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], marker="D", s=120, c="red")
plt.title("k-means clusters and centroids")
plt.show()
```

- `make_blobs` makes fake data with clear groups; it also returns the true groups, which we ignore with `_`.
- `n_init=10` runs the whole algorithm 10 times from different random starts and keeps the best result, because one unlucky start can produce poor clusters.

k-means remembers its centroids, so it can label **new** points too — each goes to its nearest centroid:

```python
new_points = np.array([[-5, 0], [0, 5], [5, -5]])
print(model.predict(new_points))
```

### 1.3 How good is a clustering? Inertia

**Inertia** measures how tight the clusters are: the sum of squared distances from each point to its centroid. Lower means tighter. k-means is trying to minimize exactly this.

```python
print("Inertia:", model.inertia_)
```

But inertia *always* goes down as k goes up — with one cluster per point, it would be zero. So you can't just pick the k with the lowest inertia. Instead, plot it against k and look for the **elbow**: the point after which adding clusters stops helping much.

```python
ks = range(1, 10)
inertias = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(points).inertia_ for k in ks]

plt.plot(ks, inertias, marker="o")
plt.xlabel("Number of clusters k")
plt.ylabel("Inertia")
plt.title("Elbow plot")
plt.show()
```

Here the elbow is clearly at k = 3. On real data the elbow is often blurry; then you combine it with domain sense ("marketing can only run four campaigns") and with checks like the next section's.

### 1.4 Checking clusters against known labels

Sometimes you *do* have labels, just not ones you trained on. Comparing clusters with them shows whether the clusters found something real. We'll use the wine dataset: 178 wines from three grape cultivars, with 13 chemical measurements each.

```python
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

km = KMeans(n_clusters=3, n_init=10, random_state=42)
clusters = km.fit_predict(X)

print(pd.crosstab(clusters, cultivar, rownames=["cluster"], colnames=["cultivar"]))
```

A **cross-tabulation** counts how many wines of each cultivar landed in each cluster. If clustering matched the cultivars perfectly, each row would have one big number and zeros elsewhere. Cluster numbers are arbitrary (cluster 0 doesn't have to mean cultivar 0); what matters is whether each cluster is dominated by one cultivar.

The result is mixed — clusters blend cultivars together. Why? Look at the scales:

```python
print(X.describe().loc[["mean", "std"]].round(2))
```

`proline` has values in the hundreds to over a thousand; most other features are below 10. k-means uses distance, so proline dominates everything — exactly the problem you saw with KNN in Course 1.

### 1.5 Scale first

Put a `StandardScaler` in front, with a pipeline:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipeline = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42))
clusters_scaled = pipeline.fit_predict(X)

print(pd.crosstab(clusters_scaled, cultivar, rownames=["cluster"], colnames=["cultivar"]))
```

`make_pipeline` is a shortcut for `Pipeline` that names the steps for you. The crosstab is now close to perfect: each cluster is almost entirely one cultivar. **Scaling is usually the single biggest improvement you can make to k-means.**

Another option is `Normalizer`, which rescales each *row* (not column) to length 1. It's useful when what matters is the *pattern* across features rather than their size — for example, stock price movements, where a company moving +2%, +4%, −2% is "like" one moving +1%, +2%, −1%.

### Chapter 1 exercises

**Exercise 1.1 — Elbow on wine.** Make an elbow plot for the wine data using a `StandardScaler` + `KMeans` pipeline, for k from 1 to 10. Is the elbow at 3?

```python
from sklearn.datasets import load_wine
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

X = load_wine(as_frame=True).data
inertias = []
for k in range(1, 11):
    pipe = make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=42))
    # TODO: fit the pipeline and append the KMeans step's inertia
    # Hint: pipe.named_steps["kmeans"].inertia_ or pipe[-1].inertia_

# TODO: plot k against inertias
```

**Exercise 1.2 — Describe the clusters.** Using the scaled 3-cluster model, add the cluster labels as a column to the wine DataFrame and compute the **mean of each feature per cluster** (`groupby`). Name each cluster in a few words based on what stands out (e.g. "high alcohol, high proline").

> Hint: compare the cluster means with the overall mean. Features where clusters differ most are what define them.

**Exercise 1.3 — Scaler vs. normalizer.** Run three pipelines on wine with k = 3: no scaling, `StandardScaler`, and `Normalizer`. For each, print the crosstab against the cultivar. Which works best for this data, and why does `Normalizer` do worse here?

### Chapter 1 quiz

1. What's the key difference between the data in supervised and unsupervised learning?
2. Why does k-means need `n_init` greater than 1?
3. Why can't you choose k by picking the lowest inertia?
4. Why did scaling improve the wine clustering so much?
5. When would you use `Normalizer` instead of `StandardScaler`?

### Chapter 1 solutions

**Exercise 1.1**

```python
inertias = []
for k in range(1, 11):
    pipe = make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=42))
    pipe.fit(X)
    inertias.append(pipe[-1].inertia_)

plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("k"); plt.ylabel("Inertia"); plt.title("Elbow plot — wine (scaled)")
plt.show()
```

*Why:* `pipe[-1]` is the last step in the pipeline (the KMeans model). The curve bends around k = 3, matching the three cultivars — but it's a gentle bend, not a sharp corner. That's normal for real data, and it's why you should combine the elbow with other evidence.

**Exercise 1.2**

```python
wine = load_wine(as_frame=True)
df = wine.data.copy()
pipe = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42))
df["cluster"] = pipe.fit_predict(wine.data)

profile = df.groupby("cluster").mean().T
profile["overall"] = wine.data.mean()
print(profile.round(2))
```

*Why:* `.T` flips the table so features are rows, which is easier to read with 13 features. You'll see, for example, one cluster with high alcohol and very high proline, one with low alcohol and low color intensity, and one with high color intensity and low hue. Turning cluster numbers into names a person understands is the most important step in any clustering project; a cluster nobody can describe isn't useful.

**Exercise 1.3**

```python
from sklearn.preprocessing import Normalizer
import pandas as pd

wine = load_wine(as_frame=True)
X, cultivar = wine.data, wine.target
options = {
    "none": KMeans(n_clusters=3, n_init=10, random_state=42),
    "standard": make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42)),
    "normalizer": make_pipeline(Normalizer(), KMeans(n_clusters=3, n_init=10, random_state=42)),
}
for name, model in options.items():
    labels = model.fit_predict(X)
    print(f"--- {name}")
    print(pd.crosstab(labels, cultivar))
```

*Why:* `StandardScaler` wins clearly. `Normalizer` works on each row, so proline (by far the largest number in every row) still dominates each row's direction — the features are never put on a common scale. `Normalizer` suits data where every feature is in the same units and only the pattern matters, which isn't the case for chemistry measurements.

**Quiz answers**

1. Supervised data has a target (`y`) for each row; unsupervised data has only features.
2. The result depends on the random starting centroids; running several times and keeping the lowest-inertia result avoids a poor local solution.
3. Inertia always falls as k increases, reaching zero when every point is its own cluster.
4. Unscaled, one large-valued feature (proline) dominated the distance calculations; scaling gave every feature an equal say.
5. When features share units and the pattern across them matters more than their size, such as daily percentage moves of stocks or word counts in documents of different lengths.

---

# Chapter 2 — Visualization with Hierarchical Clustering and t-SNE

### 2.1 Hierarchical clustering

k-means needs k up front. **Hierarchical clustering** (the "agglomerative" kind) doesn't:

1. Start with every point as its own cluster.
2. Merge the two closest clusters.
3. Repeat until everything is in one cluster.

The result is a tree of merges called a **dendrogram**. You can read the whole structure at once and decide afterwards where to cut it.

SciPy does this well. We'll use a random sample of 40 wines so the plot stays readable:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

wine = load_wine(as_frame=True)
sample = wine.data.sample(40, random_state=1)
sample_cultivar = wine.target.loc[sample.index]
scaled = StandardScaler().fit_transform(sample)

merges = linkage(scaled, method="complete")

plt.figure(figsize=(12, 5))
dendrogram(merges, labels=sample_cultivar.tolist(), leaf_rotation=0, leaf_font_size=9)
plt.title("Hierarchical clustering of 40 wines (labels = true cultivar)")
plt.ylabel("Merge distance")
plt.show()
```

How to read it: the leaves at the bottom are individual wines (labeled with their true cultivar so you can check). Each upside-down "U" is a merge, and **its height is the distance between the two clusters when they merged.** Short merges join very similar things; tall ones join very different groups. If leaves of the same cultivar join early and the three cultivars only join near the top, the clustering found the real structure.

### 2.2 Linkage methods

"Distance between two clusters" can be defined in several ways — this is the **linkage method**:

| Method | Distance between clusters is… | Tends to give |
|---|---|---|
| `single` | the distance between their **closest** points | long chains; sensitive to noise |
| `complete` | the distance between their **farthest** points | compact, similar-sized clusters |
| `average` | the average distance between all pairs | a middle ground |
| `ward` | the increase in total within-cluster variance from merging | compact clusters, much like k-means |

`ward` is a good default for numeric data. Different methods can give very different trees, so it's worth trying a couple.

### 2.3 Getting flat cluster labels

To turn the tree into regular labels, **cut** it — either at a height, or into a fixed number of clusters:

```python
labels_by_height = fcluster(merges, t=6, criterion="distance")   # cut at height 6
labels_by_count = fcluster(merges, t=3, criterion="maxclust")    # ask for 3 clusters

print(pd.crosstab(labels_by_count, sample_cultivar.values,
                  rownames=["cluster"], colnames=["cultivar"]))
```

SciPy numbers clusters from 1, not 0.

Hierarchical clustering's big weakness is speed: it compares every pair of points, so memory and time grow with the square of the number of rows. It's great for a few thousand rows, and impractical for millions — use k-means there.

### 2.4 t-SNE: a map of high-dimensional data

You can't plot 13 dimensions. **t-SNE** (t-distributed stochastic neighbor embedding) makes a 2D map where points that were close in the original space stay close. It's purely a visualization tool.

The handwritten digits dataset is a great showcase: 1,797 images of digits 0–9, each 8×8 pixels = 64 features.

```python
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

digits = load_digits()
X_digits, y_digits = digits.data, digits.target

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
embedded = tsne.fit_transform(X_digits)

plt.figure(figsize=(8, 7))
scatter = plt.scatter(embedded[:, 0], embedded[:, 1], c=y_digits, cmap="tab10", s=8)
plt.legend(*scatter.legend_elements(), title="Digit", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.title("t-SNE map of handwritten digits")
plt.show()
```

The digits form clear islands, even though t-SNE never saw the labels — the colors were added afterwards to check. Notice which islands sit close together or touch (often 3, 5 and 8, or 1 and 7): those are the digits that look alike.

Rules for reading t-SNE plots:

- **Only use it for looking.** It has `fit_transform` but no `transform`, so it can't place new points, and its output isn't meant as features for a model.
- **The axes mean nothing**, and running it again (or with another `random_state`) gives a rotated or flipped map.
- **Distances between far-apart islands and island sizes are not reliable.** Trust which points are neighbors, not how far apart groups are.
- **Perplexity** (roughly, how many neighbors each point pays attention to; 5–50 is typical) changes the look. Try a few values before drawing conclusions.
- It's slowish: seconds for thousands of rows, much longer for hundreds of thousands.

### Chapter 2 exercises

**Exercise 2.1 — Compare linkage methods.** On the 40-wine sample, draw dendrograms with `single`, `complete` and `ward` linkage side by side (use `plt.subplots(1, 3, figsize=(18, 5))` and pass `ax=` to `dendrogram`). Then cut each into 3 clusters and print the crosstab against cultivar. Which method separates the cultivars best?

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, method in zip(axes, ["single", "complete", "ward"]):
    # TODO: compute linkage with this method
    # TODO: draw the dendrogram on ax, labeled with sample_cultivar
    # TODO: cut into 3 clusters and print a crosstab
    ax.set_title(method)
plt.show()
```

**Exercise 2.2 — Choose a cut height.** Using `ward` linkage on the *full* scaled wine data (178 wines), draw the dendrogram with `no_labels=True`. Pick a height that cuts the tree into 3 clusters by eye, then confirm with `fcluster(..., criterion="distance")` and `len(set(labels))`.

**Exercise 2.3 — Perplexity matters.** Run t-SNE on the digits with perplexity 5, 30 and 100, and plot the three maps side by side. Describe in two sentences how the maps differ. Then do t-SNE on the scaled wine data, colored by cultivar.

> Hint: t-SNE on digits takes a few seconds per run; that's normal.

### Chapter 2 quiz

1. What does the height of a merge in a dendrogram tell you?
2. Which linkage method tends to produce long "chains"?
3. Why is hierarchical clustering impractical for a million rows?
4. You get a new data point after running t-SNE. Can you place it on the existing map?
5. Two islands on a t-SNE map are far apart. Does that mean those groups are very different?

### Chapter 2 solutions

**Exercise 2.1**

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, method in zip(axes, ["single", "complete", "ward"]):
    m = linkage(scaled, method=method)
    dendrogram(m, labels=sample_cultivar.tolist(), ax=ax, leaf_font_size=8)
    ax.set_title(method)
    labels = fcluster(m, t=3, criterion="maxclust")
    print(f"--- {method}")
    print(pd.crosstab(labels, sample_cultivar.values))
plt.show()
```

*Why:* `single` linkage tends to make one giant cluster that swallows most points, plus a few stragglers — the chaining effect. `ward` recovers the three cultivars almost perfectly. `complete` is in between: on this sample it separates cultivar 0 cleanly but merges cultivars 1 and 2. This is typical: for numeric data, start with `ward`.

**Exercise 2.2**

```python
scaled_all = StandardScaler().fit_transform(wine.data)
m_all = linkage(scaled_all, method="ward")

plt.figure(figsize=(12, 5))
dendrogram(m_all, no_labels=True)
plt.axhline(15, color="red", linestyle="--")
plt.title("Ward linkage, all 178 wines")
plt.show()

labels = fcluster(m_all, t=15, criterion="distance")
print("Clusters at height 15:", len(set(labels)))
print(pd.crosstab(labels, wine.target))
```

*Why:* the red line shows where you're cutting; every vertical line it crosses becomes one cluster. Look for a height where the vertical lines are long — that means the clusters below stay separate over a wide range of heights, which is a sign of real structure. Your exact height may differ; anything that gives 3 clusters is fine.

**Exercise 2.3**

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, perp in zip(axes, [5, 30, 100]):
    emb = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(X_digits)
    ax.scatter(emb[:, 0], emb[:, 1], c=y_digits, cmap="tab10", s=5)
    ax.set_title(f"perplexity={perp}")
plt.show()

wine_scaled = StandardScaler().fit_transform(wine.data)
emb_wine = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(wine_scaled)
plt.scatter(emb_wine[:, 0], emb_wine[:, 1], c=wine.target, cmap="viridis")
plt.title("t-SNE of wine (colored by cultivar)")
plt.show()
```

*Why:* low perplexity focuses on very local neighbors, so islands break into many small clumps. High perplexity considers more of the data at once, giving smoother, rounder islands that can merge. The digits are clearly separated at all three settings, which is good evidence the groups are real and not an artifact of one setting.

**Quiz answers**

1. The distance between the two clusters at the moment they merged.
2. `single` linkage.
3. It compares every pair of points, so time and memory grow with the square of the number of rows.
4. No — t-SNE has no `transform` for new data. You'd have to rerun it with the new point included.
5. Not necessarily. t-SNE preserves who neighbors whom; distances between far-apart groups aren't reliable.

---

# Chapter 3 — Decorrelating Your Data and Dimension Reduction

### 3.1 Why reduce dimensions

Many datasets have more features than they really need. Features are often **correlated** — they rise and fall together and carry overlapping information. Reducing dimensions:

- makes data easier to visualize and store,
- removes noise,
- can speed up and improve later models (fewer features means less chance to overfit).

### 3.2 PCA step 1: decorrelation

**Principal Component Analysis (PCA)** finds new axes for the data. The first new axis points along the direction where the data varies most; the second points along the direction of most remaining variation, at right angles to the first; and so on. Re-expressing the data on these axes makes the new features **uncorrelated**.

See it with two strongly correlated wine features:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

wine = load_wine(as_frame=True)
two = wine.data[["total_phenols", "flavanoids"]]
print("Correlation before:", two.corr().iloc[0, 1].round(3))

pca = PCA()
transformed = pca.fit_transform(two)
print("Correlation after:", np.corrcoef(transformed[:, 0], transformed[:, 1])[0, 1].round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(two.iloc[:, 0], two.iloc[:, 1], alpha=0.6)
axes[0].set_title("Original features"); axes[0].set_xlabel("total_phenols"); axes[0].set_ylabel("flavanoids")
axes[1].scatter(transformed[:, 0], transformed[:, 1], alpha=0.6)
axes[1].set_title("After PCA"); axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
axes[1].set_aspect("equal")
plt.show()
```

The original cloud is a tilted cigar (correlation about 0.86). After PCA it's rotated to lie flat along the x-axis: the correlation is 0, and almost all the spread is along PC1. PCA also centers the data (shifts it to mean 0); it doesn't throw anything away yet.

The new axes are in `pca.components_`: each row is a principal component, written as a weighted mix of the original features.

```python
print(pd.DataFrame(pca.components_, columns=two.columns, index=["PC1", "PC2"]).round(3))
```

### 3.3 PCA step 2: how many dimensions does the data really have?

Each component explains some share of the total variance. Components with tiny variance carry little information — often mostly noise. The number of components that carry real information is the data's **intrinsic dimension**.

```python
scaled = StandardScaler().fit_transform(wine.data)
pca_all = PCA().fit(scaled)

ratios = pca_all.explained_variance_ratio_
plt.bar(range(1, len(ratios) + 1), ratios, label="Each component")
plt.plot(range(1, len(ratios) + 1), np.cumsum(ratios), "ro-", label="Cumulative")
plt.xlabel("Principal component"); plt.ylabel("Share of variance")
plt.legend(); plt.title("Wine: explained variance")
plt.show()

print("Cumulative:", np.cumsum(ratios).round(2))
```

Scale before PCA unless your features already share units; otherwise PCA simply finds "the feature with the biggest numbers" — the same problem as with k-means.

For wine, the first two components explain about 55% of the variance and the first five about 80%. There's no hard cut-off; common rules are "enough components for 90–95% of the variance" or "stop where the bars drop off".

### 3.4 PCA step 3: actually reducing dimensions

Keep only the first few components:

```python
pca2 = make_pipeline(StandardScaler(), PCA(n_components=2))
wine_2d = pca2.fit_transform(wine.data)

plt.scatter(wine_2d[:, 0], wine_2d[:, 1], c=wine.target, cmap="viridis")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.title("Wine in 2 principal components")
plt.show()
```

Two numbers per wine instead of 13, and the three cultivars still separate clearly. Unlike t-SNE, PCA has a `transform` method, so it can project new data with the same axes — which means you can put it inside a modeling pipeline.

You can also pass a fraction to keep "enough components for this share of variance":

```python
pca95 = make_pipeline(StandardScaler(), PCA(n_components=0.95)).fit(wine.data)
print("Components for 95% of variance:", pca95[-1].n_components_)
```

### 3.5 Text as numbers: tf-idf

Text is a huge source of high-dimensional data. A simple way to turn documents into numbers is to count words. **tf-idf** improves on raw counts:

- **tf (term frequency):** how often a word appears in this document.
- **idf (inverse document frequency):** down-weights words that appear in most documents ("the", "data"), since they don't distinguish documents.

tf-idf = tf × idf, so a word scores high when it's frequent *in this document* but rare *overall*.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "The striker scored twice in the final minutes of the football match",
    "The goalkeeper saved a penalty and the team won the league match",
    "Fans celebrated as the team lifted the cup after the football final",
    "The coach praised the defense after a tough league game",
    "Simmer the tomato sauce with garlic and basil for twenty minutes",
    "Knead the dough, let it rise, then bake the bread until golden",
    "Whisk eggs and sugar, fold in flour and bake the cake for forty minutes",
    "Roast the chicken with garlic, lemon and thyme until crispy",
    "Deploy the container to the cloud cluster and scale the service",
    "The server crashed so we restarted the cloud database and checked the logs",
    "Configure the load balancer to route traffic across cloud regions",
    "Monitor latency and set alerts when the service error rate rises",
]

tfidf = TfidfVectorizer(stop_words="english")
X_text = tfidf.fit_transform(docs)

print(X_text.shape)                    # 12 documents x vocabulary size
words = tfidf.get_feature_names_out()
print(words[:15])
```

`stop_words="english"` drops very common words like "the" and "and". The result has one column per word — 70 columns for just 12 sentences, and tens of thousands for a real corpus. Most entries are zero, so scikit-learn stores it as a **sparse matrix** that only records the non-zero values.

### 3.6 Clustering documents

Regular `PCA` doesn't accept sparse matrices; its close cousin **`TruncatedSVD`** does the same job on them. Reduce, then cluster:

```python
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer

text_pipeline = make_pipeline(
    TruncatedSVD(n_components=5, random_state=42),
    Normalizer(),
    KMeans(n_clusters=3, n_init=10, random_state=42),
)
doc_labels = text_pipeline.fit_predict(X_text)

for label, doc in sorted(zip(doc_labels, docs)):
    print(label, doc[:60])
```

`Normalizer` makes each document's vector length 1, so long and short documents compare by topic mix rather than size — exactly the case Chapter 1 mentioned. The three clusters should line up with sports, cooking and cloud operations. With only 12 short sentences, one may land in the wrong group now and then; real corpora have far more text to learn from.

### Chapter 3 exercises

**Exercise 3.1 — Intrinsic dimension of digits.** Run PCA on the digits data (64 features; scaling isn't needed since all pixels share the same 0–16 scale). Plot cumulative explained variance. How many components are needed for 90%? For 95%?

```python
from sklearn.datasets import load_digits
X_digits = load_digits().data

pca = PCA().fit(X_digits)
cumulative = np.cumsum(pca.explained_variance_ratio_)
# TODO: plot cumulative against component number
# TODO: find the first component number where cumulative >= 0.90 and >= 0.95
```

> Hint: `np.argmax(cumulative >= 0.90) + 1` gives the first component number reaching 90%.

**Exercise 3.2 — Does PCA help a model?** Using the wine data and Course 1's tools, compare the 5-fold cross-validated accuracy of two pipelines:
(a) `StandardScaler` → `LogisticRegression`;
(b) `StandardScaler` → `PCA(n_components=2)` → `LogisticRegression`.
How much accuracy do you lose by squeezing 13 features into 2?

**Exercise 3.3 — Top words per cluster.** For the document clustering in 3.6, print the five highest-scoring tf-idf words in each cluster.

> Hint: for each cluster, take the rows of `X_text` in that cluster, average them (`X_text[doc_labels == c].mean(axis=0)`), turn the result into a flat array with `np.asarray(...).ravel()`, and sort.

### Chapter 3 quiz

1. After PCA, what is the correlation between the new features?
2. Why should you usually scale before PCA?
3. What does "intrinsic dimension" mean?
4. Can PCA place new data on the same axes? Can t-SNE?
5. What does the "idf" part of tf-idf do?

### Chapter 3 solutions

**Exercise 3.1**

```python
from sklearn.datasets import load_digits
X_digits = load_digits().data

pca = PCA().fit(X_digits)
cumulative = np.cumsum(pca.explained_variance_ratio_)

plt.plot(range(1, 65), cumulative)
plt.axhline(0.90, color="grey", linestyle="--"); plt.axhline(0.95, color="grey", linestyle=":")
plt.xlabel("Number of components"); plt.ylabel("Cumulative explained variance")
plt.show()

print("90%:", np.argmax(cumulative >= 0.90) + 1)
print("95%:", np.argmax(cumulative >= 0.95) + 1)
```

*Why:* about 21 components reach 90% and about 29 reach 95% — under half of the 64 pixels. Many pixels are nearly always blank (the image border) or move together with their neighbors, so the "real" information fits in far fewer numbers.

**Exercise 3.2**

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, KFold

X, y = wine.data, wine.target
kf = KFold(n_splits=5, shuffle=True, random_state=42)

full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
reduced = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression(max_iter=1000))

print("All 13 features:", cross_val_score(full, X, y, cv=kf).mean().round(3))
print("2 PCA components:", cross_val_score(reduced, X, y, cv=kf).mean().round(3))
```

*Why:* all 13 features score about 0.99 and two components about 0.96 — you lose only about three points of accuracy while dropping 11 of 13 features, because the two components hold most of the information that separates the cultivars. On datasets with thousands of features, this kind of reduction can make models much faster with little loss. Because PCA is in the pipeline, it's refitted on each training fold, so there's no leakage.

**Exercise 3.3**

```python
for c in sorted(set(doc_labels)):
    centroid = np.asarray(X_text[doc_labels == c].mean(axis=0)).ravel()
    top = centroid.argsort()[::-1][:5]
    print(c, [words[i] for i in top])
```

*Why:* `argsort()` returns positions from lowest to highest; `[::-1]` reverses that, and `[:5]` keeps the top five. Reading the top words is how you name text clusters — you should see sports words, cooking words and cloud/operations words.

**Quiz answers**

1. Zero — PCA's new features are uncorrelated.
2. Otherwise features with large numbers dominate the variance and PCA just finds those features.
3. The number of dimensions that hold the real information, which you can estimate from where explained variance drops off.
4. PCA can (`transform`); t-SNE can't.
5. It down-weights words that appear in many documents, so words that distinguish a document count more.

---

# Chapter 4 — Discovering Interpretable Features

### 4.1 Non-negative matrix factorization (NMF)

PCA's components mix positive and negative weights, which makes them hard to interpret ("0.4 × phenols − 0.3 × color" — what does that mean?).

**NMF** works only with non-negative data (counts, tf-idf, pixel brightness) and finds **non-negative** components. That makes each component an additive **part**, and each sample a sum of parts:

```
sample ≈ weight₁ × part₁ + weight₂ × part₂ + … (all weights ≥ 0)
```

For documents, the parts turn out to be **topics**. For images, they turn out to be **pieces** like strokes. Unlike PCA, you must choose the number of components up front.

### 4.2 NMF on text: finding topics

Using the same 12 documents as Chapter 3:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

docs = [
    "The striker scored twice in the final minutes of the football match",
    "The goalkeeper saved a penalty and the team won the league match",
    "Fans celebrated as the team lifted the cup after the football final",
    "The coach praised the defense after a tough league game",
    "Simmer the tomato sauce with garlic and basil for twenty minutes",
    "Knead the dough, let it rise, then bake the bread until golden",
    "Whisk eggs and sugar, fold in flour and bake the cake for forty minutes",
    "Roast the chicken with garlic, lemon and thyme until crispy",
    "Deploy the container to the cloud cluster and scale the service",
    "The server crashed so we restarted the cloud database and checked the logs",
    "Configure the load balancer to route traffic across cloud regions",
    "Monitor latency and set alerts when the service error rate rises",
]
tfidf = TfidfVectorizer(stop_words="english")
X_text = tfidf.fit_transform(docs)
words = tfidf.get_feature_names_out()

nmf = NMF(n_components=3, random_state=42, max_iter=1000)
doc_topics = nmf.fit_transform(X_text)     # documents x topics
topic_words = nmf.components_             # topics x words

for t, row in enumerate(topic_words):
    top = row.argsort()[::-1][:6]
    print(f"Topic {t}:", [words[i] for i in top])
```

Each row of `components_` is a topic described by word weights. Each row of `doc_topics` says how much of each topic a document contains:

```python
print(pd.DataFrame(doc_topics.round(2), columns=["topic0", "topic1", "topic2"],
                   index=[d[:35] for d in docs]))
```

A document is mostly one topic here, but on real text a document is often a mix — say, an article about stadium cloud ticketing systems might be 60% cloud, 40% sports.

### 4.3 NMF on images: finding parts

Run NMF on the digit images and look at the components as images:

```python
from sklearn.datasets import load_digits

digits = load_digits()
nmf_img = NMF(n_components=16, random_state=42, max_iter=1000)
weights = nmf_img.fit_transform(digits.data)

fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for ax, comp in zip(axes.ravel(), nmf_img.components_):
    ax.imshow(comp.reshape(8, 8), cmap="gray_r")
    ax.axis("off")
plt.suptitle("NMF components of handwritten digits — each is a 'part'")
plt.show()
```

Each component looks like a **piece of a digit**: a curve, a vertical stroke, a horizontal bar. Every digit image is rebuilt by adding a few of these pieces together with positive weights.

Compare with PCA's components:

```python
from sklearn.decomposition import PCA

pca_img = PCA(n_components=16).fit(digits.data)
fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for ax, comp in zip(axes.ravel(), pca_img.components_):
    ax.imshow(comp.reshape(8, 8), cmap="RdBu")
    ax.axis("off")
plt.suptitle("PCA components — mixes of positive (blue) and negative (red)")
plt.show()
```

PCA's components are blurry blobs with positive and negative regions — useful mathematically, but not recognizable as parts. That's the trade-off: PCA is better for compression and preprocessing; NMF is better when you want components a person can understand.

### 4.4 Recommenders with cosine similarity

NMF gives each item a short list of topic weights. Items with similar topic mixes are similar items — which is the core of a simple recommender. "Similar" here should mean *same proportions*, not same size, so you compare with **cosine similarity**: the cosine of the angle between two vectors. It's 1 when they point the same way, 0 when they share nothing.

If you normalize every vector to length 1, cosine similarity is just a dot product:

```python
from sklearn.preprocessing import normalize

doc_norm = normalize(doc_topics)                # each row now has length 1
similarities = doc_norm @ doc_norm[9]           # compare every doc with doc 9 (the server crash)

ranked = pd.Series(similarities, index=[d[:45] for d in docs]).sort_values(ascending=False)
print(ranked.round(3))
```

All four cloud-operations documents score 1.0 and everything else scores 0. That's because in this tiny example each document is made of a single topic, so documents on the same topic point in exactly the same direction. With real text, documents mix topics and the scores spread out between 0 and 1. In a real app you'd also skip the document itself (always the top match) and show the next few.

### 4.5 A music recommender

The same idea works on behavior instead of text. Suppose you have, for each listener, how many times they played each artist. Treat each **artist** as a "document" whose "words" are listeners: artists played by the same people are similar.

Let's make a small, realistic dataset: 200 listeners in three taste groups (rock, electronic, jazz), 12 artists.

```python
rng = np.random.default_rng(0)
artists = ["Rock A", "Rock B", "Rock C", "Rock D",
           "Elec A", "Elec B", "Elec C", "Elec D",
           "Jazz A", "Jazz B", "Jazz C", "Jazz D"]

plays = np.zeros((200, 12))
for listener in range(200):
    taste = listener % 3                          # 0 = rock, 1 = electronic, 2 = jazz
    plays[listener, taste * 4:(taste + 1) * 4] = rng.poisson(20, 4)   # lots of plays in their genre
    plays[listener] += rng.poisson(1, 12)                              # a little of everything

artist_by_listener = plays.T                      # rows = artists, columns = listeners
print(artist_by_listener.shape)
```

Now build the recommender with a pipeline: scale each listener's columns so heavy listeners don't dominate, find 3 NMF components, then normalize:

```python
from sklearn.preprocessing import MaxAbsScaler, Normalizer
from sklearn.pipeline import make_pipeline

recommender = make_pipeline(
    MaxAbsScaler(),
    NMF(n_components=3, random_state=42, max_iter=1000),
    Normalizer(),
)
artist_features = recommender.fit_transform(artist_by_listener)

df = pd.DataFrame(artist_features, index=artists)
liked = df.loc["Jazz B"]
print(df.dot(liked).sort_values(ascending=False).round(3))
```

- `MaxAbsScaler` divides each column (listener) by its largest value, which keeps every value non-negative — NMF needs that, and `StandardScaler` would create negatives.
- `df.dot(liked)` computes the dot product of every artist's vector with Jazz B's. Since the rows are normalized, that's cosine similarity.

The other jazz artists come out on top. With real listening data, the components would discover genres and moods by themselves — nobody tells the model what "jazz" is.

### Chapter 4 exercises

**Exercise 4.1 — Choose the number of topics.** Run NMF on the 12 documents with 2, 3 and 4 components. Print the top 5 words for each topic each time. Which setting gives the most sensible topics, and what happens with 2 and with 4?

**Exercise 4.2 — Rebuild a digit.** Using `nmf_img` from 4.3, rebuild the first digit image from its NMF weights (`weights[0] @ nmf_img.components_`) and show it next to the original. Then show which 3 components had the largest weights for that digit.

```python
original = digits.data[0]
rebuilt = ___   # TODO
# TODO: show original and rebuilt side by side (reshape to 8x8)
# TODO: find the 3 largest weights for weights[0] and show those components
```

**Exercise 4.3 — "Because you liked…"** Write a function `recommend(artist, n=3)` that returns the `n` most similar artists to the given one, **excluding the artist itself**. Test it on "Rock A" and "Elec C".

```python
def recommend(artist, n=3):
    # TODO: compute similarities to `artist`, drop the artist itself, return the top n names
    pass
```

### Chapter 4 quiz

1. What kind of data can NMF be used on?
2. Why are NMF components easier to interpret than PCA components?
3. Why use cosine similarity rather than straight-line distance to compare documents?
4. Why did the music recommender use `MaxAbsScaler` instead of `StandardScaler`?
5. In the artist recommender, what are the "documents" and what are the "words"?

### Chapter 4 solutions

**Exercise 4.1**

```python
for n in [2, 3, 4]:
    model = NMF(n_components=n, random_state=42, max_iter=1000).fit(X_text)
    print(f"=== {n} topics")
    for t, row in enumerate(model.components_):
        print(f"  Topic {t}:", [words[i] for i in row.argsort()[::-1][:5]])
```

*Why:* with 3 topics you get sports, cooking and cloud — the real structure. With 2, two real topics are forced to share a component. With 4, one topic splits into narrower sub-themes (for example, baking vs. savory cooking), which can be useful or noisy. On real data, try a range and choose by how sensible the topics are to a person, not by a single number.

**Exercise 4.2**

```python
original = digits.data[0]
rebuilt = weights[0] @ nmf_img.components_

fig, axes = plt.subplots(1, 2, figsize=(4, 2))
axes[0].imshow(original.reshape(8, 8), cmap="gray_r"); axes[0].set_title("Original")
axes[1].imshow(rebuilt.reshape(8, 8), cmap="gray_r"); axes[1].set_title("Rebuilt")
for ax in axes: ax.axis("off")
plt.show()

top3 = weights[0].argsort()[::-1][:3]
fig, axes = plt.subplots(1, 3, figsize=(6, 2))
for ax, i in zip(axes, top3):
    ax.imshow(nmf_img.components_[i].reshape(8, 8), cmap="gray_r")
    ax.set_title(f"comp {i}: {weights[0][i]:.1f}")
    ax.axis("off")
plt.show()
```

*Why:* `@` is matrix multiplication: the weighted sum of all 16 parts. The rebuilt image is a slightly blurred version of the original, because 16 parts can't capture every pixel exactly. The top three components are the main strokes that make up this "0".

**Exercise 4.3**

```python
def recommend(artist, n=3):
    sims = df.dot(df.loc[artist]).drop(artist)
    return sims.sort_values(ascending=False).head(n).index.tolist()

print(recommend("Rock A"))
print(recommend("Elec C"))
```

*Why:* `.drop(artist)` removes the artist from the results, since everything is most similar to itself. Recommending the most similar items to something the user already liked is called **item-based recommendation**. Real systems add more — popularity, freshness, avoiding things the user has already heard — but this is the core idea.

**Quiz answers**

1. Non-negative data, such as counts, tf-idf values, pixel intensities or play counts.
2. Their weights are all non-negative, so each component is an additive "part" (a topic, a stroke), not a mix of pluses and minuses.
3. Cosine similarity compares the *proportions* of words, so a long and a short document on the same topic are still similar; distance would treat them as different because of length.
4. NMF needs non-negative input; `StandardScaler` would create negative values.
5. The documents are artists and the words are listeners — artists played by the same listeners end up similar.

---

# Course project — Customer Segments + Recommender

### The brief

A UK online gift retailer wants two things:

1. **Customer segments** that marketing can act on — for example, "big spenders who've gone quiet" vs. "new frequent buyers".
2. **"Customers who bought this also bought…"** recommendations for its product pages.

### Data

**UCI Online Retail dataset** — about 540,000 transactions from a UK online retailer over one year (2010–2011), with invoice number, product code, description, quantity, invoice date, unit price, customer ID and country. Download it from the UCI Machine Learning Repository ("Online Retail"); it's an Excel file (`pip install openpyxl` to read it with `pd.read_excel`).

### Part A — Segments

1. **Repo and README.** Create `retail-segments-recommender` and write the problem statement first.
2. **Clean.** Drop rows with no customer ID, remove cancellations (invoice numbers starting with "C") and rows with zero or negative quantity or price. Add `Revenue = Quantity × UnitPrice`.
3. **Build customer features — RFM:**
   - **Recency:** days since the customer's last purchase (relative to the day after the last date in the data).
   - **Frequency:** number of distinct invoices.
   - **Monetary:** total revenue.
   Add one or two of your own, such as average basket value or number of distinct products.
4. **Transform.** These features are heavily skewed (a few huge customers). Apply `np.log1p` before scaling, and explain why in your README.
5. **Cluster.** Scaled k-means with an elbow plot for k = 2–10, plus a ward dendrogram on a sample of 1,000 customers. Pick k with reasons.
6. **Profile and name** each segment: mean recency, frequency and monetary value, size, and a short name and suggested marketing action for each.
7. **Visualize** the segments with PCA (2 components) and with t-SNE on a sample. Do they agree?

### Part B — Recommender

8. **Customer × product matrix.** For the 500 most-sold products, build a matrix of how many units each customer bought of each product (`pivot_table`). Transpose it so rows are products.
9. **NMF.** `MaxAbsScaler` → `NMF` → `Normalizer`. Try 10–30 components. Print the top products per component and give a few components names (for example "Christmas decorations", "kitchenware").
10. **`recommend(product_description, n=5)`** function, excluding the product itself. Show results for three products and judge whether they make sense.

### What "done" looks like

| Area | Done when… |
|---|---|
| Cleaning | Each cleaning step is explained, with row counts before and after |
| Features | RFM computed correctly, skew handled, choice explained |
| Choosing k | Elbow and dendrogram both shown; final k justified in words |
| Segments | Every segment has a name, a size, a profile and a suggested action |
| Recommender | Components are labeled; example recommendations are sensible |
| Repo | README written for a marketing manager; notebook reruns from top to bottom |

### Stretch goals

- Compute the **silhouette score** (`sklearn.metrics.silhouette_score`) for each k and compare its choice with the elbow's.
- Recommend products to a **customer** (not just a product): average the vectors of what they bought and find the closest products they haven't bought.
- Save the segment pipeline with `joblib` and write a script that assigns a segment to new customers from a CSV.

---

# Cheat sheet

```python
# k-means
from sklearn.cluster import KMeans
km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
km.labels_, km.cluster_centers_, km.inertia_, km.predict(X_new)

# Hierarchical (SciPy)
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
m = linkage(X_scaled, method="ward")
dendrogram(m); fcluster(m, t=3, criterion="maxclust")

# t-SNE (look only; no transform)
from sklearn.manifold import TSNE
TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)

# PCA / TruncatedSVD (sparse)
from sklearn.decomposition import PCA, TruncatedSVD, NMF
PCA(n_components=0.95).fit(X_scaled).explained_variance_ratio_

# Text
from sklearn.feature_extraction.text import TfidfVectorizer
TfidfVectorizer(stop_words="english").fit_transform(docs)

# Similarity
from sklearn.preprocessing import normalize
sims = normalize(V) @ normalize(V)[i]
```

| Situation | Reach for |
|---|---|
| Group rows, know roughly how many groups | k-means (scaled) + elbow plot |
| Want to see the whole grouping structure, < ~10k rows | Hierarchical clustering + dendrogram |
| Want a picture of high-dimensional data | t-SNE (or PCA to 2D) |
| Too many correlated features | PCA (dense) / TruncatedSVD (sparse) |
| Want parts a person can name (topics) | NMF on non-negative data |
| "More like this" | Cosine similarity on NMF or tf-idf vectors |

# Glossary

- **Unsupervised learning:** finding structure in data that has no target.
- **Cluster / centroid:** a group of similar rows / the center point of a k-means cluster.
- **Inertia:** total squared distance from points to their centroids; lower means tighter clusters.
- **Elbow plot:** inertia against k, used to choose k.
- **Dendrogram:** tree diagram of hierarchical merges; merge height = distance.
- **Linkage method:** how the distance between two clusters is defined (single, complete, average, ward).
- **t-SNE:** a 2D map that keeps neighbors close; for visualization only.
- **PCA / principal component:** rotating data onto uncorrelated axes ordered by variance / one of those axes.
- **Explained variance ratio:** the share of total variance a component captures.
- **Intrinsic dimension:** how many dimensions really carry information.
- **tf-idf:** word weight that's high when a word is common in a document but rare overall.
- **Sparse matrix:** storage that keeps only non-zero values.
- **NMF:** splitting non-negative data into non-negative, additive parts.
- **Cosine similarity:** similarity of direction between two vectors, ignoring their length.

**Next:** Course 3 — Linear Classifiers in Python, a closer look at logistic regression and support vector machines.
