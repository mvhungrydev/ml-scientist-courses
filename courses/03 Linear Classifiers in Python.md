# Course 3 — Linear Classifiers in Python

*Part 1: Core supervised and unsupervised learning · My version of DataCamp's "Linear Classifiers in Python"*

| | |
|---|---|
| Time | 6–8 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 1 (fit/predict, train/test split, cross-validation, scaling, pipelines) |
| You'll use | scikit-learn 1.8+, SciPy, NumPy, pandas, matplotlib |
| You'll finish with | An explainable spam filter in its own Git repo |

---

## How to use this course

Same structure as before: lessons (type the code), exercises with `TODO`s, hints, solutions, and a quiz per chapter. Fresh notebook per chapter.

Course 1 *used* logistic regression. This course opens it up: what a linear classifier actually computes, what "training" is optimizing, how regularization changes the result, and how support vector machines (SVMs) differ. Understanding this pays off later — neural networks (Courses 16–17) are built from exactly these pieces.

> **Version note:** scikit-learn 1.8 changed how you ask `LogisticRegression` for L1 regularization. This course uses the new style, `l1_ratio=1`. Older tutorials write `penalty="l1"`, which now gives a deprecation warning.

### Learning goals

By the end of this course you can:

- Fit, compare and visualize **logistic regression** and **SVM** classifiers.
- Explain how a linear classifier turns features into a decision, using its **coefficients** and **intercept**.
- Explain what a **loss function** is, compare the **logistic** and **hinge** losses, and train a classifier by minimizing a loss yourself.
- Control **regularization** (`C`, L1 vs. L2) and use L1 for feature selection.
- Interpret **predicted probabilities** and handle **more than two classes**.
- Explain **support vectors**, use **kernel SVMs** for non-linear boundaries, and tune `C` and `gamma`.
- Know when to choose logistic regression, a linear SVM, a kernel SVM or `SGDClassifier`.

---

# Chapter 1 — Applying Logistic Regression and SVM

### 1.1 Quick refresher with three models

Wine data again: 178 wines, 13 chemical features, three cultivars. Fit three classifiers the Course 1 way:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

models = {
    "KNN": KNeighborsClassifier(),
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
    "Kernel SVM": SVC(),
}
for name, model in models.items():
    pipe = make_pipeline(StandardScaler(), model).fit(X_train, y_train)
    print(f"{name:>20}: train {pipe.score(X_train, y_train):.3f}  test {pipe.score(X_test, y_test):.3f}")
```

All four do well on this easy dataset. The point of this course is understanding *what's different* about them, so you can choose sensibly on harder problems.

### 1.2 What "linear" means

A **linear classifier** draws a straight line (with two features), a flat plane (three) or a "hyperplane" (more) to separate the classes. Points on one side get one class, points on the other get the other.

That's different from KNN, whose boundary can bend in any direction to follow local neighbors. Linear models are less flexible, but:

- they're fast to train and predict, even on millions of rows,
- they're less prone to overfitting,
- their coefficients can be explained ("this feature pushes toward fraud"),
- with the right features, a straight boundary is often enough.

### 1.3 Seeing decision boundaries

You can only *see* a boundary with two features. Use two wine features and only two cultivars to keep it simple:

```python
from sklearn.inspection import DecisionBoundaryDisplay

wine = load_wine(as_frame=True)
mask = wine.target < 2                        # cultivars 0 and 1 only
X2 = wine.data.loc[mask, ["alcohol", "color_intensity"]].values
y2 = wine.target[mask].values

classifiers = [
    LogisticRegression(),
    LinearSVC(),
    SVC(),                                    # RBF kernel — not linear
    KNeighborsClassifier(n_neighbors=1),
]
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, clf in zip(axes, classifiers):
    clf.fit(X2, y2)
    DecisionBoundaryDisplay.from_estimator(clf, X2, ax=ax, alpha=0.3,
                                           response_method="predict",
                                           xlabel="alcohol", ylabel="color_intensity")
    ax.scatter(X2[:, 0], X2[:, 1], c=y2, edgecolor="k", s=20)
    ax.set_title(type(clf).__name__)
plt.show()
```

Logistic regression and `LinearSVC` draw straight lines in slightly different places. The kernel SVM (`SVC` with its default RBF kernel) draws a smooth curve. KNN with k = 1 draws a jagged boundary that wraps around individual points — the overfitting picture from Course 1.

### 1.4 Text classification: a classic linear-model job

Linear models shine on text. Each word becomes a feature, there are thousands of them, and a straight boundary in that huge space works remarkably well. Here's a tiny movie-review set so you can see the mechanics:

```python
from sklearn.feature_extraction.text import CountVectorizer

reviews = [
    "a wonderful film with brilliant acting", "loved it, a moving and beautiful story",
    "great performances and a clever script", "brilliant, funny and heartfelt",
    "one of the best films this year", "beautiful music and wonderful direction",
    "an excellent and gripping thriller", "superb cast, loved every minute",
    "a boring film with terrible acting", "awful script and a dull story",
    "the worst film I have seen this year", "dull, slow and painfully boring",
    "terrible dialogue and weak performances", "a waste of time, awful from start to end",
    "poorly written and badly acted", "boring plot and a terrible ending",
]
sentiment = np.array([1] * 8 + [0] * 8)           # 1 = positive, 0 = negative

vec = CountVectorizer()
X_text = vec.fit_transform(reviews)

clf = LogisticRegression().fit(X_text, sentiment)
new = ["a brilliant and moving story", "slow, dull and badly written"]
print(clf.predict(vec.transform(new)))
print(clf.predict_proba(vec.transform(new)).round(2))
```

`CountVectorizer` is like the tf-idf vectorizer from Course 2 but with plain word counts. Notice the new reviews must go through `vec.transform` — the same vocabulary learned from training. Chapter 3 shows how to read which words drove the decision.

### Chapter 1 exercises

**Exercise 1.1 — Overfitting check.** On the full wine data (13 features, 3 classes), compare train and test accuracy for `KNeighborsClassifier(n_neighbors=1)` and `LogisticRegression(max_iter=1000)`, both scaled. Which overfits more?

```python
for name, model in [("KNN k=1", KNeighborsClassifier(n_neighbors=1)),
                    ("LogReg", LogisticRegression(max_iter=1000))]:
    pipe = ___  # TODO: scaler + model, fitted on the training data
    # TODO: print train and test accuracy
```

**Exercise 1.2 — Boundaries on scaled data.** Redo the boundary plot from 1.3, but put a `StandardScaler` in front of each model (`make_pipeline`). Does the logistic regression line move? Does KNN's boundary change shape?

> Hint: `DecisionBoundaryDisplay.from_estimator` accepts a pipeline just like a model.

**Exercise 1.3 — Cross-validated comparison.** Use `cross_val_score` (5 folds, shuffled) to compare scaled logistic regression, `LinearSVC` and `SVC` on the breast cancer dataset. Report mean and standard deviation for each.

### Chapter 1 quiz

1. What shape is a linear classifier's decision boundary with two features?
2. Name two advantages linear models have over KNN.
3. Which of these is *not* a linear classifier: `LogisticRegression`, `LinearSVC`, `SVC()` with default settings?
4. Why must new text go through `vec.transform` and not `vec.fit_transform`?
5. Why do linear models work well on text?

### Chapter 1 solutions

**Exercise 1.1**

```python
for name, model in [("KNN k=1", KNeighborsClassifier(n_neighbors=1)),
                    ("LogReg", LogisticRegression(max_iter=1000))]:
    pipe = make_pipeline(StandardScaler(), model).fit(X_train, y_train)
    print(f"{name}: train {pipe.score(X_train, y_train):.3f}, test {pipe.score(X_test, y_test):.3f}")
```

*Why:* KNN with k = 1 always scores 1.000 on training data (each point is its own neighbor), so any test score below that is overfitting. Logistic regression scores nearly the same on both — its straight boundary can't memorize individual points.

**Exercise 1.2**

```python
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, clf in zip(axes, [LogisticRegression(), LinearSVC(), SVC(), KNeighborsClassifier(n_neighbors=1)]):
    pipe = make_pipeline(StandardScaler(), clf).fit(X2, y2)
    DecisionBoundaryDisplay.from_estimator(pipe, X2, ax=ax, alpha=0.3, response_method="predict",
                                           xlabel="alcohol", ylabel="color_intensity")
    ax.scatter(X2[:, 0], X2[:, 1], c=y2, edgecolor="k", s=20)
    ax.set_title(type(clf).__name__)
plt.show()
```

*Why:* the plot is still in the original units, because the pipeline scales internally. The lines shift a little, because regularization now treats both features equally. KNN's boundary changes more, since scaling changes which points count as "nearest".

**Exercise 1.3**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, KFold

Xc, yc = load_breast_cancer(return_X_y=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model in [("LogReg", LogisticRegression(max_iter=1000)),
                    ("LinearSVC", LinearSVC()), ("SVC", SVC())]:
    s = cross_val_score(make_pipeline(StandardScaler(), model), Xc, yc, cv=kf)
    print(f"{name:>9}: {s.mean():.3f} ± {s.std():.3f}")
```

*Why:* all three land around 0.96–0.98 with overlapping spreads — effectively a tie. When models tie, pick on other grounds: logistic regression gives probabilities and explainable coefficients, which usually makes it the sensible default.

**Quiz answers**

1. A straight line.
2. Any two of: faster on big data, less prone to overfitting, explainable coefficients.
3. `SVC()` — its default RBF kernel draws curved boundaries.
4. `fit_transform` would build a new vocabulary from the new text, so the columns wouldn't match the ones the model was trained on.
5. Text has thousands of word features; in such a high-dimensional space, classes are often separable by a flat boundary, and linear models handle that many features quickly.

---

# Chapter 2 — Loss Functions

### 2.1 What a linear classifier computes

Every linear classifier computes a **raw score** for each row:

```
raw score = coef₁·x₁ + coef₂·x₂ + … + coefₙ·xₙ + intercept
```

Then it predicts by the sign: positive score → class 1, negative → class 0. The boundary is where the score is exactly zero. Logistic regression and linear SVMs compute exactly the same kind of score; they only differ in *how they pick the coefficients*.

Check this by hand:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)

lr = LogisticRegression().fit(X, y)
raw = X @ lr.coef_[0] + lr.intercept_[0]       # our own raw scores

print(np.allclose(raw, lr.decision_function(X)))        # matches scikit-learn's
print(np.array_equal((raw > 0).astype(int), lr.predict(X)))
```

`decision_function` returns these raw scores; `predict` just checks their sign. `@` is matrix multiplication: each row's features multiplied by the coefficients and summed.

The **size** of the raw score matters too: a big positive score means "confidently class 1", a score near zero means "close to the boundary, unsure".

### 2.2 Changing coefficients moves the boundary

```python
from sklearn.datasets import make_blobs

pts, labels = make_blobs(n_samples=60, centers=2, random_state=3, cluster_std=1.5)

def plot_line(coef, intercept, ax, title):
    ax.scatter(pts[:, 0], pts[:, 1], c=labels, edgecolor="k")
    xs = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 50)
    ys = -(coef[0] * xs + intercept) / coef[1]          # where the raw score is 0
    ax.plot(xs, ys, "k-")
    ax.set_ylim(pts[:, 1].min() - 1, pts[:, 1].max() + 1)
    errors = ((pts @ np.array(coef) + intercept > 0).astype(int) != labels).sum()
    ax.set_title(f"{title}: {errors} errors")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
plot_line([1, 1], 0, axes[0], "coef [1, 1], b 0")
plot_line([1, 1], 3, axes[1], "coef [1, 1], b 3")
plot_line([-1, 1], 0, axes[2], "coef [-1, 1], b 0")
plt.show()
```

- Changing the **intercept** slides the line without turning it.
- Changing the **coefficients** rotates it.

Training means searching for the coefficients and intercept that make the fewest — or, more precisely, the "least costly" — mistakes. A **loss function** defines what "costly" means.

### 2.3 Loss functions

A **loss function** scores how wrong a model is on the training data; training is finding the coefficients that make the loss as small as possible. You met one already: linear regression minimizes the **squared error**.

For classification, the obvious choice is the **0-1 loss**: count the mistakes. But it's useless for training — it's flat almost everywhere (nudging a coefficient slightly usually changes zero predictions), so optimization methods get no signal about which way to move.

So classifiers use smooth substitutes. It helps to define the **margin** of each training row:

```
margin = raw score × (+1 if true class is 1, −1 if true class is 0)
```

A positive margin means the row is on the correct side; a large positive margin means correct *and confident*; a negative margin means wrong.

- **Logistic loss** (log loss) = log(1 + e^(−margin)). It's always above zero, so even correct predictions earn a tiny penalty that pushes for more confidence; wrong predictions cost more the further they're wrong.
- **Hinge loss** (used by SVMs) = max(0, 1 − margin). It's exactly zero once a row is correct with margin ≥ 1 — those rows stop affecting the model entirely.

```python
margins = np.linspace(-3, 3, 300)
zero_one = (margins <= 0).astype(float)
logistic = np.log(1 + np.exp(-margins))
hinge = np.maximum(0, 1 - margins)

plt.plot(margins, zero_one, label="0-1 loss")
plt.plot(margins, logistic, label="logistic loss")
plt.plot(margins, hinge, label="hinge loss")
plt.axvline(0, color="grey", linewidth=0.8)
plt.xlabel("margin (positive = correct side)")
plt.ylabel("loss")
plt.legend(); plt.title("Classification loss functions")
plt.show()
```

The flat part of the hinge loss is the key difference. It explains the "support vectors" you'll meet in Chapter 4: only rows that are wrong or close to the boundary affect an SVM.

### 2.4 Training a classifier yourself

To make sure there's no magic, write logistic regression from scratch: define the loss, and let SciPy's general-purpose optimizer find the best coefficients.

```python
from scipy.optimize import minimize

signs = np.where(y == 1, 1, -1)          # +1 / -1 version of the labels

def logistic_loss(params):
    coef, intercept = params[:-1], params[-1]
    raw = X @ coef + intercept
    margins = raw * signs
    return np.log1p(np.exp(-margins)).sum()

start = np.zeros(X.shape[1] + 1)
result = minimize(logistic_loss, start, method="L-BFGS-B")
my_coef, my_intercept = result.x[:-1], result.x[-1]

my_pred = (X @ my_coef + my_intercept > 0).astype(int)
print("My accuracy:", (my_pred == y).mean())
```

- `np.log1p(z)` computes log(1 + z) accurately for small z.
- `minimize` tries coefficient values, measures the loss, and moves in the direction that lowers it until it can't improve.

That's genuinely all training is: **pick a loss, minimize it**. Your accuracy should be very high — in fact 1.0 on this training data. That's suspicious, and the next section explains why.

### 2.5 Regularization is part of the loss

Without a penalty, when the classes can be separated perfectly, the logistic loss keeps shrinking as the coefficients grow — so the optimizer pushes them toward infinity, which is extreme overfitting. Compare the sizes:

```python
print("Largest coefficient, mine:", np.abs(my_coef).max().round(1))
print("Largest coefficient, scikit-learn:", np.abs(lr.coef_).max().round(1))
```

Yours are much bigger. scikit-learn's `LogisticRegression` adds an L2 penalty by default:

```
total = C × (sum of logistic losses) + ½ × (sum of squared coefficients)
```

So **C** sets how much the model cares about fitting the data *relative to* keeping coefficients small. Large C = fit the data hard (less regularization); small C = keep it simple (more regularization). It's the opposite direction to Ridge's `alpha` from Course 1 — an easy thing to mix up.

Add the penalty to your own version:

```python
def regularized_loss(params, C=1.0):
    coef = params[:-1]
    return C * logistic_loss(params) + 0.5 * np.sum(coef ** 2)

result_reg = minimize(regularized_loss, start, method="L-BFGS-B")
print("Largest coefficient, mine + L2:", np.abs(result_reg.x[:-1]).max().round(1))
print("Close to scikit-learn's?", np.allclose(result_reg.x[:-1], lr.coef_[0], atol=0.05))
```

Now your coefficients match scikit-learn's closely. You've rebuilt logistic regression.

### Chapter 2 exercises

**Exercise 2.1 — Find a good line by hand.** Using the blobs from 2.2 and the `plot_line` function, try coefficient and intercept values until you get zero (or nearly zero) errors. Then fit `LogisticRegression` on `pts, labels` and plot its line with `plot_line(lr.coef_[0], lr.intercept_[0], ...)`. Is it similar to yours?

**Exercise 2.2 — Hinge-loss classifier from scratch.** Copy the `logistic_loss` function and change it to use the hinge loss, `np.maximum(0, 1 - margins)`. Add the same L2 penalty. Train it with `minimize` and report its training accuracy.

```python
def hinge_loss(params, C=1.0):
    coef, intercept = params[:-1], params[-1]
    margins = ___   # TODO
    return ___      # TODO: C * sum of hinge losses + 0.5 * sum of squared coefficients
```

> Hint: the hinge loss has a sharp corner, which some optimizers dislike. If `L-BFGS-B` complains, try `method="Powell"` — slower but doesn't need smoothness. Or just accept the result; accuracy will still be high.

**Exercise 2.3 — Effect of C.** Fit scikit-learn's `LogisticRegression` on the scaled breast cancer data with C = 0.001, 0.01, 0.1, 1, 10, 100. For each, print the largest absolute coefficient and the training accuracy. Describe the pattern in one sentence.

### Chapter 2 quiz

1. What does `decision_function` return, and how does `predict` use it?
2. Why can't classifiers be trained by minimizing the 0-1 loss directly?
3. A training row has margin 2.5. What's its hinge loss? Is its logistic loss zero?
4. In `LogisticRegression`, does a larger `C` mean more or less regularization?
5. Why do unregularized logistic regression coefficients blow up on perfectly separable data?

### Chapter 2 solutions

**Exercise 2.1**

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_line([0.6, 1.0], 2.0, axes[0], "my guess")

lr_blobs = LogisticRegression().fit(pts, labels)
plot_line(lr_blobs.coef_[0], lr_blobs.intercept_[0], axes[1], "LogisticRegression")
plt.show()
```

*Why:* your values will differ from these — any line that separates the two blobs is fine. The fitted line is usually similar in direction but placed to balance the gap between the two groups, because the logistic loss keeps rewarding confident margins on both sides.

**Exercise 2.2**

```python
def hinge_loss(params, C=1.0):
    coef, intercept = params[:-1], params[-1]
    margins = (X @ coef + intercept) * signs
    return C * np.maximum(0, 1 - margins).sum() + 0.5 * np.sum(coef ** 2)

res = minimize(hinge_loss, np.zeros(X.shape[1] + 1), method="L-BFGS-B")
pred = (X @ res.x[:-1] + res.x[-1] > 0).astype(int)
print("Hinge training accuracy:", (pred == y).mean())
```

*Why:* this is essentially a linear SVM written by hand. Accuracy is very close to logistic regression's. The two losses differ in philosophy (keep pushing for confidence vs. stop once confident enough), but on most data they produce similar boundaries.

**Exercise 2.3**

```python
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = LogisticRegression(C=C, max_iter=5000).fit(X, y)
    print(f"C={C:>7}: max |coef| {np.abs(m.coef_).max():6.2f}   train acc {m.score(X, y):.3f}")
```

*Why:* as C grows, regularization weakens, coefficients grow and training accuracy rises — which is the model fitting the training data more tightly. Whether that helps on *new* data is what cross-validation decides; Chapter 3 does that.

**Quiz answers**

1. The raw score (coefficients · features + intercept); `predict` returns class 1 if the score is positive, class 0 otherwise.
2. It's flat almost everywhere, so small changes to coefficients don't change it and the optimizer can't tell which way to go.
3. Hinge loss is max(0, 1 − 2.5) = 0. Logistic loss is small but not zero.
4. Less regularization.
5. If every point is already correct, the loss can still shrink by making all margins larger, which means scaling coefficients up forever.

---

# Chapter 3 — Logistic Regression in Depth

### 3.1 Choosing C with cross-validation

Regularization trades training fit against simplicity. Plot both training and validation accuracy as C changes:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, validation_curve, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
Cs = np.logspace(-4, 3, 15)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
train_scores, val_scores = validation_curve(
    pipe, X_train, y_train,
    param_name="logisticregression__C", param_range=Cs, cv=kf,
)

plt.semilogx(Cs, train_scores.mean(axis=1), "o-", label="Training")
plt.semilogx(Cs, val_scores.mean(axis=1), "o-", label="Validation (CV)")
plt.xlabel("C (log scale)  ←  more regularization | less regularization  →")
plt.ylabel("Accuracy"); plt.legend()
plt.title("Logistic regression: effect of C")
plt.show()
```

`validation_curve` runs cross-validation for each value of one hyperparameter and returns training and validation scores. It's the cross-validated version of Course 1's model complexity curve. `make_pipeline` names each step after its class in lowercase, so the C setting is called `logisticregression__C`.

At very small C, both scores drop (underfitting). As C grows, training accuracy keeps climbing toward 1.0 while validation accuracy levels off or dips — the gap is overfitting.

### 3.2 L1 regularization and feature selection

The default penalty is **L2** (sum of squared coefficients), which shrinks all coefficients. The **L1** penalty (sum of absolute coefficients) can push many to exactly zero — the same Ridge vs. Lasso difference from Course 1, applied to classification.

```python
l1 = make_pipeline(
    StandardScaler(),
    LogisticRegression(l1_ratio=1, solver="saga", C=0.1, max_iter=10000),
).fit(X_train, y_train)

coefs = pd.Series(l1[-1].coef_[0], index=X.columns)
print("Features kept:", (coefs != 0).sum(), "of", len(coefs))
print(coefs[coefs != 0].sort_values())
print("Test accuracy:", l1.score(X_test, y_test))
```

- `l1_ratio=1` means "all L1"; `l1_ratio=0` (the default) means all L2; values in between mix them (called **elastic net**).
- `solver="saga"` is one of the fitting algorithms that supports L1. The default (`lbfgs`) doesn't.

With C = 0.1, only a handful of the 30 features survive, and accuracy barely drops. That's useful when features are expensive to collect (lab tests, sensors) or when you need a short, explainable model.

### 3.3 Reading the coefficients

With scaled features, each coefficient says how much one standard deviation of that feature moves the raw score. Positive pushes toward class 1, negative toward class 0. In this dataset class 1 is *benign*:

```python
full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X_train, y_train)
coefs_full = pd.Series(full[-1].coef_[0], index=X.columns).sort_values()

coefs_full.plot(kind="barh", figsize=(7, 8))
plt.title("Logistic regression coefficients (positive → benign)")
plt.axvline(0, color="k", linewidth=0.8)
plt.show()
```

Features like `worst texture` and `worst radius` have strongly negative coefficients: bigger, more irregular cells point toward malignant, which agrees with medical intuition.

Two cautions. Coefficients are only comparable when features are scaled. And when features are strongly correlated (radius, perimeter and area all measure size), the model can split weight between them unpredictably — so don't over-interpret any single coefficient among a correlated group.

The same reading works for the text model from Chapter 1, where every feature is a word:

```python
from sklearn.feature_extraction.text import CountVectorizer

reviews = [
    "a wonderful film with brilliant acting", "loved it, a moving and beautiful story",
    "great performances and a clever script", "brilliant, funny and heartfelt",
    "one of the best films this year", "beautiful music and wonderful direction",
    "an excellent and gripping thriller", "superb cast, loved every minute",
    "a boring film with terrible acting", "awful script and a dull story",
    "the worst film I have seen this year", "dull, slow and painfully boring",
    "terrible dialogue and weak performances", "a waste of time, awful from start to end",
    "poorly written and badly acted", "boring plot and a terrible ending",
]
sentiment = np.array([1] * 8 + [0] * 8)
vec = CountVectorizer()
clf = LogisticRegression(C=10).fit(vec.fit_transform(reviews), sentiment)

word_coefs = pd.Series(clf.coef_[0], index=vec.get_feature_names_out()).sort_values()
print("Most negative words:", word_coefs.head(5).index.tolist())
print("Most positive words:", word_coefs.tail(5).index.tolist())
```

This is why linear models are so popular for text in regulated settings: you can show *which words* drove each decision.

### 3.4 Probabilities and confidence

Logistic regression turns the raw score into a probability with the **sigmoid** function, 1 / (1 + e^(−score)): a score of 0 gives 0.5, large positive scores approach 1, large negative scores approach 0.

```python
probs = full.predict_proba(X_test)[:, 1]

plt.hist(probs, bins=20)
plt.xlabel("Predicted probability of benign"); plt.ylabel("Number of test samples")
plt.title("How confident is the model?")
plt.show()

order = np.argsort(np.abs(probs - 0.5))
print("Least confident predictions:", probs[order[:5]].round(3))
print("Most confident predictions: ", probs[order[-5:]].round(3))
```

Most predictions are near 0 or 1, with a few in the middle. The middle cases are where mistakes cluster — in a real system you might send them to a human for review.

Regularization also affects confidence: smaller C shrinks coefficients, which shrinks raw scores, which pulls probabilities toward 0.5. A heavily regularized model is literally less sure of itself.

### 3.5 More than two classes

Linear classifiers are naturally two-class (one boundary, two sides). There are two ways to extend them:

- **One-vs-rest (OvR):** train one binary model per class ("class A vs. everything else", "class B vs. everything else"…), then predict the class whose model gives the highest score.
- **Multinomial (softmax):** train one model that produces a score per class and turns all of them into probabilities that sum to 1, with a single shared loss.

scikit-learn's `LogisticRegression` uses multinomial automatically when there are more than two classes. For one-vs-rest, wrap it:

```python
from sklearn.datasets import load_wine
from sklearn.multiclass import OneVsRestClassifier

Xw, yw = load_wine(return_X_y=True)
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.3, random_state=42, stratify=yw)

multi = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xw_tr, yw_tr)
ovr = make_pipeline(StandardScaler(), OneVsRestClassifier(LogisticRegression(max_iter=1000))).fit(Xw_tr, yw_tr)

print("Multinomial test accuracy:", multi.score(Xw_te, yw_te))
print("One-vs-rest test accuracy:", ovr.score(Xw_te, yw_te))
print("Coefficient table shape:", multi[-1].coef_.shape)     # one row per class
```

Both work well here. Multinomial is usually the better default because its probabilities are calibrated together; OvR is handy when you want each class's model on its own, or for model types that are strictly binary.

### Chapter 3 exercises

**Exercise 3.1 — Tune C properly.** Use `GridSearchCV` with 5-fold CV to tune `C` for the scaled logistic regression on the breast cancer training set, over `np.logspace(-4, 3, 30)`. Report the best C, the best CV accuracy and the test accuracy.

**Exercise 3.2 — How many features does L1 keep?** For C in `[0.01, 0.03, 0.1, 0.3, 1, 3]`, fit the L1 pipeline from 3.2 and record (a) the number of non-zero coefficients and (b) the 5-fold CV accuracy on the training set. Plot both against C on two side-by-side charts. What's the smallest number of features that keeps CV accuracy within 1 point of the best?

```python
from sklearn.model_selection import cross_val_score

results = []
for C in [0.01, 0.03, 0.1, 0.3, 1, 3]:
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(l1_ratio=1, solver="saga", C=C, max_iter=10000))
    # TODO: CV accuracy on X_train, y_train
    # TODO: fit on X_train, y_train and count non-zero coefficients
    # TODO: append (C, n_features, cv_accuracy) to results
```

**Exercise 3.3 — Confident mistakes.** Using `full` from 3.3, find the test samples the model got **wrong**, and print each one's predicted probability. Are the mistakes mostly confident or unsure? What would you do with that information in a real hospital system?

### Chapter 3 quiz

1. What does `validation_curve` show that a single cross-validation score doesn't?
2. How do you request L1 regularization in scikit-learn 1.8+, and which solver supports it?
3. Why are coefficients only comparable after scaling?
4. What happens to predicted probabilities as you decrease C?
5. What's the difference between one-vs-rest and multinomial logistic regression?

### Chapter 3 solutions

**Exercise 3.1**

```python
from sklearn.model_selection import GridSearchCV

grid = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    {"logisticregression__C": np.logspace(-4, 3, 30)},
    cv=kf,
).fit(X_train, y_train)

print("Best C:", grid.best_params_["logisticregression__C"].round(4))
print("Best CV accuracy:", round(grid.best_score_, 3))
print("Test accuracy:", round(grid.score(X_test, y_test), 3))
```

*Why:* the best C is usually somewhere around 0.1–1 for this data. The test score should be close to the CV score; a big gap would suggest the CV estimate was optimistic or the test split is unusual.

**Exercise 3.2**

```python
from sklearn.model_selection import cross_val_score

results = []
for C in [0.01, 0.03, 0.1, 0.3, 1, 3]:
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(l1_ratio=1, solver="saga", C=C, max_iter=10000))
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=kf).mean()
    pipe.fit(X_train, y_train)
    n_feat = int((pipe[-1].coef_ != 0).sum())
    results.append((C, n_feat, cv_acc))

res = pd.DataFrame(results, columns=["C", "features", "cv_accuracy"])
print(res)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].semilogx(res.C, res.features, "o-"); axes[0].set_title("Features kept")
axes[1].semilogx(res.C, res.cv_accuracy, "o-"); axes[1].set_title("CV accuracy")
for ax in axes: ax.set_xlabel("C")
plt.show()
```

*Why:* at C = 0.01 the penalty is so strong that almost every coefficient is zero and accuracy collapses. Around C = 0.1–0.3, a small set of features gets within a point of the best. That's the sweet spot for a short, explainable model. Your exact numbers may vary slightly with the solver.

**Exercise 3.3**

```python
probs = full.predict_proba(X_test)[:, 1]
preds = full.predict(X_test)
wrong = preds != y_test.values

print("Mistakes:", wrong.sum(), "of", len(y_test))
print("Their probabilities of benign:", probs[wrong].round(3))
```

*Why:* there are only a couple of mistakes on this split. Typically one or more sits in the unsure middle (here about 0.38), and occasionally one is fairly confident (here about 0.89). In a real system you'd set a "grey zone" (say 0.2–0.8) where cases go to a specialist instead of being decided automatically. Any *confident* mistakes deserve a close look: they might be mislabeled data or a genuinely unusual case.

**Quiz answers**

1. How training and validation scores change across a whole range of one hyperparameter, so you can see underfitting, the sweet spot and overfitting.
2. `LogisticRegression(l1_ratio=1, solver="saga")` (`liblinear` also supports L1).
3. A coefficient's size depends on its feature's units; scaling puts every feature on the same footing.
4. They move toward 0.5 — the model becomes less confident.
5. One-vs-rest trains a separate binary model per class; multinomial trains one model with a shared loss whose class probabilities sum to 1.

---

# Chapter 4 — Support Vector Machines

### 4.1 Support vectors

A linear SVM is a linear classifier trained with the **hinge loss** plus L2 regularization (exactly what you built in Exercise 2.2). Because the hinge loss is zero for rows that are correct with margin ≥ 1, those rows have no effect on the final model. Only rows that are **misclassified or close to the boundary** matter. These are the **support vectors**.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay

pts, labels = make_blobs(n_samples=80, centers=2, random_state=6, cluster_std=1.3)

svm = SVC(kernel="linear", C=1.0).fit(pts, labels)
print("Number of support vectors:", len(svm.support_), "of", len(pts))

ax = plt.gca()
DecisionBoundaryDisplay.from_estimator(svm, pts, ax=ax, response_method="decision_function",
                                       plot_method="contour", levels=[-1, 0, 1],
                                       linestyles=["--", "-", "--"], colors="k")
ax.scatter(pts[:, 0], pts[:, 1], c=labels, edgecolor="k")
ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1],
           s=150, facecolors="none", edgecolors="red", linewidths=1.5)
plt.title("Linear SVM: boundary (solid), margin (dashed), support vectors (red rings)")
plt.show()
```

The solid line is the boundary; the dashed lines are where the raw score is ±1 — the **margin**. The SVM aims to make this margin as wide as possible while keeping rows outside it. The ringed points on or inside the margin are the support vectors.

Prove the other points don't matter by deleting them and refitting:

```python
sv_only = SVC(kernel="linear", C=1.0).fit(pts[svm.support_], labels[svm.support_])
print("Same boundary?", np.allclose(svm.coef_, sv_only.coef_, atol=1e-3),
      np.allclose(svm.intercept_, sv_only.intercept_, atol=1e-3))
```

Same model, from a fraction of the data. That's the defining property of SVMs.

### 4.2 C in SVMs

`C` works as in logistic regression: large C punishes margin violations heavily (narrow margin, fewer support vectors, follows the training data closely); small C tolerates violations (wide margin, more support vectors, smoother).

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, C in zip(axes, [0.01, 1, 100]):
    m = SVC(kernel="linear", C=C).fit(pts, labels)
    DecisionBoundaryDisplay.from_estimator(m, pts, ax=ax, response_method="decision_function",
                                           plot_method="contour", levels=[-1, 0, 1],
                                           linestyles=["--", "-", "--"], colors="k")
    ax.scatter(pts[:, 0], pts[:, 1], c=labels, edgecolor="k", s=20)
    ax.set_title(f"C={C}: {len(m.support_)} support vectors")
plt.show()
```

### 4.3 Kernel SVMs: curved boundaries

Some data can't be separated by a straight line, like one class forming a ring around the other:

```python
from sklearn.datasets import make_circles

Xc, yc = make_circles(n_samples=300, factor=0.4, noise=0.08, random_state=0)
plt.scatter(Xc[:, 0], Xc[:, 1], c=yc, edgecolor="k")
plt.title("No straight line can separate these")
plt.show()
```

One fix is to **add features** that make the problem linear. Here, adding x₁² + x₂² (the squared distance from the center) does it: inner points have small values, outer points large ones, so a flat cut on that new feature separates them.

The **kernel trick** gets the benefit of such extra features — even infinitely many — without ever computing them. The most common is the **RBF (radial basis function) kernel**, the default for `SVC`. It measures similarity between points by distance and can draw smooth boundaries of any shape.

```python
from sklearn.svm import LinearSVC
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, model in zip(axes, [LinearSVC(), SVC(kernel="rbf")]):
    model.fit(Xc, yc)
    DecisionBoundaryDisplay.from_estimator(model, Xc, ax=ax, alpha=0.3, response_method="predict")
    ax.scatter(Xc[:, 0], Xc[:, 1], c=yc, edgecolor="k", s=15)
    ax.set_title(f"{type(model).__name__}: accuracy {model.score(Xc, yc):.2f}")
plt.show()
```

The linear SVM is stuck near 50%; the RBF SVM draws a circle.

### 4.4 gamma: how far each point's influence reaches

The RBF kernel has one more hyperparameter, **gamma**:

- **Small gamma:** each training point influences a wide area → smooth, simple boundaries (can underfit).
- **Large gamma:** each point influences only its immediate surroundings → wiggly boundaries that wrap individual points (overfits, like KNN with k = 1).

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, gamma in zip(axes, [0.1, 1, 100]):
    m = SVC(kernel="rbf", gamma=gamma, C=1).fit(Xc, yc)
    DecisionBoundaryDisplay.from_estimator(m, Xc, ax=ax, alpha=0.3, response_method="predict")
    ax.scatter(Xc[:, 0], Xc[:, 1], c=yc, edgecolor="k", s=15)
    ax.set_title(f"gamma={gamma}")
plt.show()
```

`C` and `gamma` interact, so tune them **together** with a grid search, and always scale features first — the RBF kernel uses distances.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

grid = GridSearchCV(
    make_pipeline(StandardScaler(), SVC()),
    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.0001, 0.001, 0.01, 0.1, 1]},
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
).fit(X_train, y_train)

print("Best:", grid.best_params_)
print("CV accuracy:", round(grid.best_score_, 3), " Test accuracy:", round(grid.score(X_test, y_test), 3))

scores = pd.DataFrame(grid.cv_results_["mean_test_score"].reshape(4, 5),
                      index=[0.1, 1, 10, 100], columns=[0.0001, 0.001, 0.01, 0.1, 1])
print(scores.round(3))      # rows = C, columns = gamma
```

The table of scores shows a diagonal band of good settings: when you raise C, you usually want a lower gamma, and vice versa.

### 4.5 Logistic regression vs. SVM — and SGDClassifier

| | Logistic regression | Linear SVM | Kernel (RBF) SVM |
|---|---|---|---|
| Loss | logistic | hinge | hinge |
| Boundary | straight | straight | any shape |
| Probabilities | yes, natural | no (only scores) | only with `probability=True`, slow |
| Explainable coefficients | yes | yes | no |
| Scales to millions of rows | yes | yes | no — training time grows roughly with the square of the rows or worse |
| Uses | default for tabular data and text | text and very wide data | small-to-medium data with curved boundaries |

For very large datasets, **`SGDClassifier`** trains linear models with **stochastic gradient descent**: it looks at one row (or a small batch) at a time and nudges the coefficients, instead of using all rows at once. It can even learn from data that doesn't fit in memory, using `partial_fit`. Choose the loss to choose the model:

```python
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import cross_val_score

kf = KFold(n_splits=5, shuffle=True, random_state=42)
for loss in ["log_loss", "hinge"]:
    sgd = make_pipeline(StandardScaler(),
                        SGDClassifier(loss=loss, alpha=0.001, random_state=42))
    print(f"SGD with {loss}: CV accuracy {cross_val_score(sgd, X_train, y_train, cv=kf).mean():.3f}")
```

`loss="log_loss"` gives logistic regression; `loss="hinge"` gives a linear SVM. Note that `SGDClassifier` uses `alpha` (bigger = more regularization), like Ridge, rather than C.

### Chapter 4 exercises

**Exercise 4.1 — Fewer data, same model.** On the wine data with only cultivars 0 and 1 and all 13 scaled features, fit `SVC(kernel="linear")`. How many support vectors are there? Refit using only the support vectors and confirm the test predictions are identical.

**Exercise 4.2 — Tune an RBF SVM on circles.** Generate `make_circles(n_samples=500, factor=0.5, noise=0.15, random_state=1)`, split it, and grid-search `C` in `[0.1, 1, 10, 100]` and `gamma` in `[0.01, 0.1, 1, 10, 100]`. Plot the boundary of the best model, and of the worst model in the grid (lowest mean CV score). What's wrong with the worst one?

> Hint: `grid.cv_results_["params"][np.argmin(grid.cv_results_["mean_test_score"])]` gives the worst settings.

**Exercise 4.3 — Logistic regression vs. SVM, head to head.** On the breast cancer training set, tune `LogisticRegression` (C) and `LinearSVC` (C) with the same 5-fold CV and the same grid of C values. Compare best CV accuracy, test accuracy and training time (use `time.perf_counter()` around `.fit`). Then explain which you'd ship and why.

### Chapter 4 quiz

1. What are support vectors, and why don't the other training points affect a linear SVM?
2. What happens to the number of support vectors as you increase C?
3. What does the kernel trick let an SVM do?
4. In an RBF SVM, what does a very large gamma tend to cause?
5. You have 50 million rows of click data and want a linear model. Which scikit-learn tool fits best?

### Chapter 4 solutions

**Exercise 4.1**

```python
from sklearn.datasets import load_wine
wine = load_wine()
mask = wine.target < 2
Xw, yw = wine.data[mask], wine.target[mask]
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.3, random_state=42, stratify=yw)

scaler = StandardScaler().fit(Xw_tr)
Xs_tr, Xs_te = scaler.transform(Xw_tr), scaler.transform(Xw_te)

full_svm = SVC(kernel="linear").fit(Xs_tr, yw_tr)
print("Support vectors:", len(full_svm.support_), "of", len(Xs_tr))

small_svm = SVC(kernel="linear").fit(Xs_tr[full_svm.support_], yw_tr[full_svm.support_])
print("Identical test predictions:", (full_svm.predict(Xs_te) == small_svm.predict(Xs_te)).all())
```

*Why:* only a small fraction of training rows are support vectors, and the model rebuilt from them alone makes exactly the same predictions. The scaler is fitted separately here (not in a pipeline) because we need the scaled arrays to select the support-vector rows.

**Exercise 4.2**

```python
from sklearn.datasets import make_circles

Xc, yc = make_circles(n_samples=500, factor=0.5, noise=0.15, random_state=1)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3, random_state=42, stratify=yc)

grid = GridSearchCV(SVC(), {"C": [0.1, 1, 10, 100], "gamma": [0.01, 0.1, 1, 10, 100]},
                    cv=KFold(n_splits=5, shuffle=True, random_state=42)).fit(Xc_tr, yc_tr)
worst = grid.cv_results_["params"][np.argmin(grid.cv_results_["mean_test_score"])]
print("Best:", grid.best_params_, " Worst:", worst)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, params, title in [(axes[0], grid.best_params_, "best"), (axes[1], worst, "worst")]:
    m = SVC(**params).fit(Xc_tr, yc_tr)
    DecisionBoundaryDisplay.from_estimator(m, Xc, ax=ax, alpha=0.3, response_method="predict")
    ax.scatter(Xc_tr[:, 0], Xc_tr[:, 1], c=yc_tr, edgecolor="k", s=12)
    ax.set_title(f"{title}: {params}, test acc {m.score(Xc_te, yc_te):.2f}")
plt.show()
```

*Why:* the circles have only two features on similar scales, so no scaler is needed. `SVC(**params)` unpacks the dictionary into keyword arguments. The worst model is typically a very small gamma with small C, which draws an almost straight boundary and underfits — it can't make the circle.

**Exercise 4.3**

```python
import time
from sklearn.linear_model import LogisticRegression

C_grid = np.logspace(-3, 2, 12)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model, key in [("LogReg", LogisticRegression(max_iter=5000), "logisticregression__C"),
                         ("LinearSVC", LinearSVC(max_iter=20000), "linearsvc__C")]:
    g = GridSearchCV(make_pipeline(StandardScaler(), model), {key: C_grid}, cv=kf)
    t0 = time.perf_counter()
    g.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    print(f"{name:>9}: CV {g.best_score_:.3f}  test {g.score(X_test, y_test):.3f}  "
          f"search time {elapsed:.2f}s  best C {list(g.best_params_.values())[0]:.3g}")
```

*Why:* accuracy is essentially tied and both are fast at this size. I'd ship logistic regression: it gives probabilities you can threshold by cost (as in Course 1's project) and explain to a clinician, which a linear SVM doesn't do naturally.

**Quiz answers**

1. The training points that are misclassified or inside the margin. Points beyond the margin have zero hinge loss, so they don't change the model.
2. It usually goes down — the margin narrows and fewer points sit inside it.
3. Learn curved, non-linear boundaries efficiently, as if many extra features had been added, without computing them.
4. Overfitting: a wiggly boundary that wraps around individual training points.
5. `SGDClassifier` (with `loss="log_loss"` or `"hinge"`), which can train in batches with `partial_fit`.

---

# Course project — Explainable Spam Filter

### The brief

An email team wants a spam filter whose decisions they can **explain** to users who complain that a message was blocked. Wrongly blocking a real message is about **3×** as costly as letting one spam through.

### Data

**SMS Spam Collection** (UCI Machine Learning Repository) — 5,574 text messages labeled `ham` (legitimate) or `spam`, about 13% spam. It's a single tab-separated file:

```python
import pandas as pd
sms = pd.read_csv("SMSSpamCollection", sep="\t", header=None, names=["label", "text"])
```

Alternative: the Enron spam dataset (emails instead of texts) if you want something larger.

### Steps

1. **Repo and README** (`explainable-spam-filter`), problem statement first.
2. **Explore.** Class balance; message length by class; the most common words in each class.
3. **Split** with stratification; hold back 20% as the test set.
4. **Baselines.** `DummyClassifier`, then a `CountVectorizer` + `LogisticRegression` pipeline.
5. **Compare** with cross-validation: logistic regression (L2), logistic regression (L1), `LinearSVC`, and `SGDClassifier`. Try both `CountVectorizer` and `TfidfVectorizer`, and `ngram_range=(1, 2)` (single words and word pairs). Since spam is the minority class, compare with **F1** for spam and ROC AUC, not accuracy.
6. **Tune** the best combination (C, vectorizer settings) with `GridSearchCV`.
7. **Threshold by cost.** With cross-validated probabilities on the training set, find the threshold minimizing 3 × FP + 1 × FN (positive = spam). Plot cost against threshold.
8. **Final test** — once. Report confusion matrix, spam precision and recall, and cost vs. the default threshold.
9. **Explain.** Show the 20 words or word pairs that push most strongly toward spam and toward ham. Then write a function `explain(message)` that prints the predicted spam probability and the 5 words in that message that contributed most to the decision (coefficient × count).
10. **Error analysis.** Read every test mistake. Group them (e.g. "short ham with promo words", "spam with unusual spelling") and suggest one fix for each group.

### What "done" looks like

| Area | Done when… |
|---|---|
| Metrics | Spam F1 / AUC used for comparison; accuracy only reported alongside |
| Comparison | At least four models × two vectorizers, cross-validated, in one table |
| Threshold | Chosen from the 3:1 cost ratio, with a cost plot |
| Explanation | Top words shown; `explain()` works on any new message |
| Errors | Mistakes grouped with a suggested fix per group |
| Repo | README explains to a non-technical reader how the filter decides |

### Stretch goals

- Add hand-made features (message length, number of digits, has a URL, share of capital letters) next to the word counts using a `ColumnTransformer`, and see whether they help.
- Compare an RBF `SVC` on tf-idf features. Is it worth the extra training time and lost explainability?
- Train with `SGDClassifier.partial_fit` in batches of 500 messages, as if data were arriving in a stream.

---

# Cheat sheet

```python
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.model_selection import validation_curve
from sklearn.multiclass import OneVsRestClassifier

LogisticRegression(C=1.0)                                  # L2 (default)
LogisticRegression(l1_ratio=1, solver="saga", C=0.1)       # L1: sparse coefficients
model.decision_function(X)    # raw scores; sign = class
model.coef_, model.intercept_
SVC(kernel="rbf", C=10, gamma=0.01)       # always scale first
svm.support_, svm.support_vectors_
SGDClassifier(loss="log_loss" | "hinge", alpha=1e-4)       # big data, partial_fit
```

| Situation | Reach for |
|---|---|
| Tabular data, need probabilities and explanations | `LogisticRegression` |
| Need a short list of important features | L1 logistic regression |
| Text with many features | `LogisticRegression` or `LinearSVC` on tf-idf |
| Curved boundary, < ~50k rows | `SVC(kernel="rbf")`, tune C and gamma together |
| Millions of rows or streaming data | `SGDClassifier` |
| More than two classes | `LogisticRegression` (multinomial); `OneVsRestClassifier` for binary-only models |

# Glossary

- **Linear classifier:** predicts by the sign of a weighted sum of features plus an intercept.
- **Raw score / decision function:** that weighted sum; its sign is the class, its size is confidence.
- **Decision boundary:** where the raw score equals zero.
- **Loss function:** a score of how wrong the model is on training data; training minimizes it.
- **0-1 loss / logistic loss / hinge loss:** count of errors / smooth loss that always rewards more confidence / loss that's zero once margin ≥ 1.
- **Margin:** raw score × true sign; positive = correct side.
- **C:** inverse regularization strength in `LogisticRegression` and SVMs (bigger C = less regularization).
- **L1 / L2 regularization:** penalize absolute / squared coefficients; L1 zeroes some out.
- **Sigmoid:** turns a raw score into a probability between 0 and 1.
- **One-vs-rest / multinomial:** a binary model per class / one model with probabilities summing to 1.
- **Support vectors:** training points on or inside the SVM margin, or misclassified — the only ones that shape an SVM.
- **Kernel trick / RBF kernel:** curved boundaries without computing extra features / a distance-based kernel.
- **gamma:** how far one point's influence reaches in an RBF SVM.
- **SGD (stochastic gradient descent):** training by small updates from one row or batch at a time.

**Next:** Course 4 — Machine Learning with Tree-Based Models, where boundaries are built from yes/no questions instead of weighted sums.
