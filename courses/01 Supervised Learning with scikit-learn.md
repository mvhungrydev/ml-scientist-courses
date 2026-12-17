# Course 1 — Supervised Learning with scikit-learn

*Part 1: Core supervised and unsupervised learning · My version of DataCamp's "Supervised Learning with scikit-learn"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Python basics, a little pandas (reading a CSV, selecting columns), basic statistics (mean, variance) |
| You'll use | scikit-learn 1.5+, pandas, NumPy, matplotlib, seaborn, Jupyter |
| You'll finish with | A loan-default model in its own Git repo, with a README you could show an employer |

---

## How to use this course

Each chapter has four parts:

1. **Lessons.** Read them, and type the code yourself instead of copying it. Run every block.
2. **Exercises.** Starter code with `TODO` markers. Try each one before looking at the hints, and look at the hints before the solution.
3. **Quiz.** Five questions. Answers are at the end of the chapter.
4. **Solutions.** Full worked answers, with an explanation of *why*, not just *what*.

If you get stuck for more than 20 minutes, bring your code to me and we'll work through it.

### Setup (once)

```bash
mkdir ml-course && cd ml-course
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "scikit-learn>=1.5" pandas numpy matplotlib seaborn jupyter
jupyter notebook
```

Make one notebook per chapter (`ch1_classification.ipynb` and so on). The code in each chapter assumes you start from a fresh notebook, so each chapter re-imports what it needs.

### Learning goals

By the end of this course you can:

- Tell whether a problem is **classification** or **regression**, and pick a sensible first model.
- Use scikit-learn's **fit / predict / score** pattern with any model.
- Split data properly and measure performance on **data the model hasn't seen**.
- Choose the right **metric** (accuracy, precision, recall, F1, ROC AUC, R², RMSE) for the problem and explain why.
- Spot **overfitting** and **underfitting** and fix them with model complexity and **regularization**.
- **Tune hyperparameters** with cross-validation, without cheating on the test set.
- **Preprocess** real data (missing values, categories, scaling) inside a **pipeline** so nothing leaks.

---

# Chapter 1 — Classification

### 1.1 What supervised learning is

Machine learning means a program learns patterns from data instead of following rules you wrote by hand.

In **supervised learning**, every example in your training data comes with the right answer. You show the model thousands of examples of "inputs → correct answer", and it learns a function that maps new inputs to answers.

- The inputs are called **features** (also predictors or independent variables). By convention they're stored in a 2D table called `X`: one row per example, one column per feature.
- The answer is called the **target** (also label, response or dependent variable). It's stored in a 1D array called `y`.

There are two kinds of supervised problem:

| | Classification | Regression |
|---|---|---|
| Target is | a category | a number |
| Examples | spam / not spam; fraud / genuine; which crop to plant | house price; delivery time in minutes; next month's sales |
| Typical output | a class label, often with a probability | a continuous value |

A quick test: *if you'd describe the answer with a noun or yes/no, it's classification; if you'd describe it with a number on a scale, it's regression.* Watch out for numbers that are really categories: a postcode or a rating of 1–5 stars might be either, depending on whether "4.5" makes sense.

**Unsupervised learning**, which is Course 2, has no target at all; the model looks for structure such as groups of similar customers.

### 1.2 The scikit-learn pattern

Every model in scikit-learn follows the same pattern, so once you've learned it for one model you know it for all of them:

```python
from sklearn.module import Model   # 1. import the model class

model = Model(settings)            # 2. create it, choosing its settings (hyperparameters)
model.fit(X_train, y_train)        # 3. learn from training data
predictions = model.predict(X_new) # 4. predict for new rows
model.score(X_test, y_test)        # 5. quick quality check
```

This is pseudocode — `sklearn.module` and `Model` stand for a real module and class.

Two words you'll see constantly:

- **Parameters** are what the model *learns* during `fit` (for example, the slope of a line).
- **Hyperparameters** are settings *you* choose before `fit` (for example, how many neighbors to look at). Chapter 3 covers choosing them well.

### 1.3 Our dataset: breast cancer diagnosis

scikit-learn ships with a few small datasets, so you can start without downloading anything. We'll use the Wisconsin breast cancer dataset: 569 tumor samples, 30 numeric measurements of cell nuclei per sample (radius, texture, smoothness and so on), and a target of malignant or benign.

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
X = data.data                 # DataFrame: 569 rows x 30 feature columns
y = data.target               # Series: 0 = malignant, 1 = benign

print(X.shape)
print(X.columns[:5].tolist())
print(y.value_counts())
```

Always look at the class counts first. Here there are 357 benign and 212 malignant samples. A model that always guessed "benign" would be right 357 / 569 ≈ 63% of the time, so 63% accuracy is the bar to beat, not 50%. This "always guess the most common class" score is called the **baseline**.

### 1.4 k-Nearest Neighbors (KNN)

KNN is the simplest useful classifier, which makes it a good first model.

**How it works:** to classify a new point, find the *k* training points closest to it and take a majority vote of their labels. With k = 5, if 4 of the 5 nearest tumors were benign, predict benign.

There's no real "training": `fit` just stores the data. All the work happens at prediction time, when it measures distances.

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X, y)

# Predict for the first three rows (pretend they're new patients)
print(knn.predict(X.iloc[:3]))
```

Note that `predict` takes a 2D table even for a single row. That's why the code uses `X.iloc[:3]` (a DataFrame) rather than `X.iloc[0]` (a Series).

### 1.5 Measuring performance honestly: train/test split

The code above predicted rows the model had already seen during `fit`, which is like grading a student on the exact questions they practised. To estimate how a model will do on *new* data, you hold some data back:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # keep 20% back for testing
    random_state=42,    # makes the shuffle repeatable
    stratify=y,         # keep the same class balance in both parts
)
print(X_train.shape, X_test.shape)
```

- `random_state` fixes the random shuffle so you get the same split each time you run the notebook. Any number works; 42 is just a convention.
- `stratify=y` matters when classes are unbalanced. Without it, the test set could end up with, say, 70% benign by chance, which would make your scores misleading.

**The golden rule:** the test set is for the final check only. Never use it to make decisions about the model, such as which k to use. Chapter 3 shows how to make those decisions with cross-validation instead.

### 1.6 Accuracy

Accuracy is the fraction of predictions that are correct.

```python
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print("Test accuracy:", knn.score(X_test, y_test))
```

For classifiers, `.score()` returns accuracy. You should see about 0.91–0.93, well above the 63% baseline. Accuracy is easy to understand but can mislead badly when classes are unbalanced; Chapter 3 shows why and what to use instead.

### 1.7 Overfitting, underfitting and model complexity

The value of `k` controls how *flexible* the model is:

- **Small k (like 1):** each prediction follows a single nearby point. The decision boundary becomes very jagged and follows noise in the training data. The model does brilliantly on training data and worse on new data. This is **overfitting**: it memorized instead of learning.
- **Large k (like 200):** each prediction is a vote of a huge crowd, so the model ignores local detail and nearly always predicts the majority class. It does poorly on both training and test data. This is **underfitting**: it's too simple to capture the pattern.

The best model sits between the two. A **model complexity curve** shows where:

```python
import numpy as np
import matplotlib.pyplot as plt

neighbors = np.arange(1, 31)
train_acc, test_acc = [], []

for k in neighbors:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    train_acc.append(knn.score(X_train, y_train))
    test_acc.append(knn.score(X_test, y_test))

plt.plot(neighbors, train_acc, label="Training accuracy")
plt.plot(neighbors, test_acc, label="Test accuracy")
plt.xlabel("k (number of neighbors)")
plt.ylabel("Accuracy")
plt.title("KNN: model complexity curve")
plt.legend()
plt.show()
```

How to read it: at k = 1, training accuracy is a perfect 1.0, because each point is its own nearest neighbor, but test accuracy is lower. The gap between the two lines is the overfitting. As k grows the lines come together. Pick k where test accuracy is highest and the lines are close.

> **Careful:** picking k by looking at *test* scores, as this plot does, quietly turns the test set into part of training. It's fine for learning the idea; in Chapter 3 you'll make the same choice properly with cross-validation.

### Chapter 1 exercises

**Exercise 1.1 — Baseline first.** Load the breast cancer data. Compute the baseline accuracy (always predicting the most common class) using `y.value_counts(normalize=True)`. Then check it with scikit-learn's `DummyClassifier`, which does exactly that.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

# TODO: print the share of each class

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TODO: create a DummyClassifier(strategy="most_frequent"), fit it, print its test accuracy
```

> Hint: `DummyClassifier` follows the same fit/score pattern as every other model.

**Exercise 1.2 — Predict for a new patient.** Fit a KNN with k = 7 on the training data. Then predict for the first five rows of `X_test` and compare the predictions with the true labels in `y_test`.

```python
from sklearn.neighbors import KNeighborsClassifier

# TODO: create and fit the model
# TODO: predict for X_test.iloc[:5]
# TODO: print predictions next to y_test.iloc[:5].values
```

**Exercise 1.3 — Find the best k.** Loop over k from 1 to 50, record training and test accuracy, and plot both. Which k gives the best test accuracy? Is there a range of k that's nearly as good? Write two sentences explaining what happens at the far left and far right of the plot.

> Hint: reuse the code from 1.7. To find the best k, `np.argmax(test_acc)` gives the position of the highest score — remember positions start at 0 but k starts at 1.

### Chapter 1 quiz

1. You want to predict how many minutes a pizza delivery will take. Classification or regression?
2. What does `fit` do for a KNN model?
3. Training accuracy 1.00, test accuracy 0.78. What's going on?
4. Why use `stratify=y` in `train_test_split`?
5. A fraud dataset is 99% genuine transactions. A model scores 99% accuracy. Why might it be useless?

### Chapter 1 solutions

**Exercise 1.1**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

print(y.value_counts(normalize=True))    # 1 (benign) ≈ 0.627, 0 (malignant) ≈ 0.373

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
print("Baseline accuracy:", dummy.score(X_test, y_test))   # ≈ 0.63
```

*Why:* the dummy model ignores the features entirely, so its score is the floor any real model must beat. Getting into the habit of computing this first protects you from being impressed by a number that's actually no better than guessing.

**Exercise 1.2**

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)

preds = knn.predict(X_test.iloc[:5])
print("Predicted:", preds)
print("Actual:   ", y_test.iloc[:5].values)
```

*Why:* `.values` turns the Series into a plain array, so the two lines print in the same format and are easy to compare by eye.

**Exercise 1.3**

```python
import numpy as np
import matplotlib.pyplot as plt

neighbors = np.arange(1, 51)
train_acc, test_acc = [], []
for k in neighbors:
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    train_acc.append(knn.score(X_train, y_train))
    test_acc.append(knn.score(X_test, y_test))

best_k = neighbors[np.argmax(test_acc)]
print("Best k:", best_k, "test accuracy:", max(test_acc))

plt.plot(neighbors, train_acc, label="Train")
plt.plot(neighbors, test_acc, label="Test")
plt.axvline(best_k, linestyle="--", color="grey")
plt.xlabel("k"); plt.ylabel("Accuracy"); plt.legend(); plt.show()
```

*Why:* `fit` returns the model itself, so `KNeighborsClassifier(...).fit(...)` creates and trains in one line. On the far left, the model overfits (perfect training score, weaker test score). On the far right, it slowly underfits as each vote includes ever more distant, less relevant points. Usually a broad range of k scores almost the same; when that happens, prefer a middle value over the single best one, because the exact peak is partly luck of this particular split.

**Quiz answers**

1. Regression — the answer is a number on a continuous scale.
2. It just stores the training data. The distance calculations happen at prediction time.
3. Overfitting: the model memorized the training data and doesn't generalize as well.
4. To keep the class proportions the same in the training and test sets, so scores aren't distorted by an unlucky split.
5. Always predicting "genuine" also scores 99%, so the model might never catch fraud at all. Accuracy hides that; Chapter 3's precision and recall reveal it.

---

# Chapter 2 — Regression

### 2.1 Predicting a number

We'll use scikit-learn's diabetes dataset: 442 patients, 10 baseline measurements (age, sex, BMI, blood pressure and six blood-serum readings), and a target that measures how far the disease progressed one year later. Higher numbers mean more progression.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

data = load_diabetes(as_frame=True)
X, y = data.data, data.target
print(X.shape)
print(X.head())
print(y.describe())
```

The feature values look strange (small numbers around zero) because the dataset authors already centered and scaled them. That doesn't matter for this chapter.

### 2.2 Linear regression with one feature

Start with one feature so you can see what's happening. Does body mass index (`bmi`) predict progression?

```python
X_bmi = X[["bmi"]]      # double brackets keep it a 2D DataFrame, which scikit-learn needs

plt.scatter(X_bmi, y, alpha=0.5)
plt.xlabel("BMI (scaled)")
plt.ylabel("Disease progression")
plt.show()
```

There's a clear upward trend: higher BMI goes with more progression. A **linear regression** fits the straight line that best follows that trend:

```python
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.fit(X_bmi, y)
line = reg.predict(X_bmi)

plt.scatter(X_bmi, y, alpha=0.5)
plt.plot(X_bmi, line, color="red")
plt.xlabel("BMI (scaled)"); plt.ylabel("Disease progression")
plt.show()

print("Slope:", reg.coef_[0], "Intercept:", reg.intercept_)
```

### 2.3 How linear regression works

A line is `y = a·x + b`: `a` is the slope (coefficient) and `b` is the intercept. With many features, it's the same idea with one coefficient per feature:

```
prediction = a₁·x₁ + a₂·x₂ + … + aₙ·xₙ + b
```

How does `fit` choose the coefficients? For each training row, the gap between the actual value and the line's prediction is called the **residual**. Linear regression picks the coefficients that make the **sum of squared residuals** as small as possible. This is called **ordinary least squares (OLS)**. Squaring does two things: it stops positive and negative errors from cancelling out, and it punishes big misses much more than small ones.

Now use all ten features, with a proper train/test split:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
reg_all = LinearRegression().fit(X_train, y_train)
y_pred = reg_all.predict(X_test)

coefs = pd.Series(reg_all.coef_, index=X.columns).sort_values()
print(coefs)
```

There's no `stratify` here: stratifying only makes sense when the target is a category.

### 2.4 Regression metrics

**R² (R-squared)** is the share of the target's variation that the model explains. 1.0 is perfect, 0.0 means "no better than always predicting the average", and it can go negative for a model worse than that. `.score()` on a regressor returns R².

**MSE (mean squared error)** is the average squared residual. Its units are squared (progression units²), which is awkward to interpret.

**RMSE (root mean squared error)** is the square root of MSE, so it's back in the target's units. Read it as "a typical prediction is off by about this much."

```python
from sklearn.metrics import mean_squared_error, root_mean_squared_error

print("R²:", reg_all.score(X_test, y_test))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", root_mean_squared_error(y_test, y_pred))
```

You should get R² around 0.48 and RMSE around 53. Is that good? Compare it with the spread of the target: `y.std()` is about 77. The model cuts the typical error from about 77 (guessing the average) to about 53. Useful, but far from perfect — which is honest for medical data with only ten measurements.

### 2.5 Cross-validation

A single train/test split gives one score, and that score depends on which rows happened to land in the test set. Run the split with a different `random_state` and R² might move by 0.05 or more.

**k-fold cross-validation** (k here has nothing to do with KNN's k) fixes this:

1. Split the training data into k equal parts called **folds** (5 or 10 is typical).
2. Train on k − 1 folds and score on the one left out.
3. Repeat k times so every fold is the "left out" one once.
4. Report the mean and spread of the k scores.

```python
from sklearn.model_selection import KFold, cross_val_score

kf = KFold(n_splits=6, shuffle=True, random_state=42)
cv_scores = cross_val_score(LinearRegression(), X_train, y_train, cv=kf)

print(cv_scores)
print("Mean R²:", cv_scores.mean(), "Std:", cv_scores.std())
print("Range:", cv_scores.min().round(3), "to", cv_scores.max().round(3))
```

The spread is the important part. If fold scores range from 0.22 to 0.58, as they do here, you know a single score of "0.48" was never very precise. Cross-validation uses more of your data for evaluation and tells you how stable the model is. The cost is k times the training time.

Notice that cross-validation runs on `X_train` only. The test set stays untouched.

### 2.6 Regularization: Ridge and Lasso

Linear regression will happily give large coefficients to features that only *seem* useful in this particular training data. With many features and few rows, that's a classic route to overfitting.

**Regularization** adds a penalty for large coefficients to what the model is minimizing:

- **Ridge** minimizes `squared residuals + α × (sum of squared coefficients)`. It shrinks all coefficients toward zero but rarely makes any exactly zero.
- **Lasso** minimizes `squared residuals + α × (sum of absolute coefficients)`. It can push coefficients all the way to zero, which effectively removes those features. That makes Lasso useful for **feature selection**.

**α (alpha)** is the hyperparameter controlling the penalty strength. α = 0 is plain linear regression. Too large an α squeezes everything toward zero and the model underfits.

```python
from sklearn.linear_model import Ridge, Lasso

for alpha in [0.01, 0.1, 1.0, 10.0]:
    ridge = Ridge(alpha=alpha).fit(X_train, y_train)
    print(f"Ridge alpha={alpha:>5}: test R² = {ridge.score(X_test, y_test):.3f}")
```

Lasso for feature importance:

```python
lasso = Lasso(alpha=0.5).fit(X, y)
lasso_coefs = pd.Series(lasso.coef_, index=X.columns)
print(lasso_coefs)

lasso_coefs.plot(kind="bar")
plt.title("Lasso coefficients (alpha=0.5)")
plt.ylabel("Coefficient")
plt.show()
```

Several coefficients become exactly zero, and `bmi` and `s5` (a blood-serum measure) stand out as the strongest predictors. Fitting on all of `X` is fine here because the goal is *understanding* the features, not measuring accuracy.

> **Important:** regularization penalizes coefficient *size*, and a coefficient's size depends on its feature's units (dollars vs. thousands of dollars). That's only fair if features are on similar scales. These diabetes features are pre-scaled; in real data you'll scale them first, as Chapter 4 shows.

### Chapter 2 exercises

**Exercise 2.1 — Pick the best single feature.** For each of the 10 features, fit a one-feature `LinearRegression` on the training data and record its test R². Which single feature predicts progression best?

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = load_diabetes(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scores = {}
for col in X.columns:
    # TODO: fit on X_train[[col]] and store the test R² in scores[col]
    pass

# TODO: print the features sorted by score, best first
```

> Hint: `sorted(scores.items(), key=lambda kv: kv[1], reverse=True)` sorts a dictionary by its values.

**Exercise 2.2 — Cross-validated RMSE.** `cross_val_score` uses R² by default for regressors. Use `scoring="neg_root_mean_squared_error"` to get RMSE instead, with 5 folds. Print the mean RMSE.

```python
from sklearn.model_selection import cross_val_score, KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)
# TODO: run cross_val_score with the RMSE scoring
# TODO: print the mean RMSE as a positive number
```

> Hint: scikit-learn always treats "higher is better", so error metrics come back *negative*. Flip the sign with a minus.

**Exercise 2.3 — Ridge alpha sweep.** Try 20 alpha values spaced evenly on a log scale from 0.001 to 100 (`np.logspace(-3, 2, 20)`). For each, compute the 5-fold cross-validated mean R² on the training data. Plot mean R² against alpha with a log-scaled x-axis. Which alpha is best, and what happens as alpha gets very large?

### Chapter 2 quiz

1. What does an R² of 0 mean?
2. Why do we prefer RMSE to MSE when reporting results?
3. What problem does cross-validation solve that a single train/test split doesn't?
4. What's the practical difference between Ridge and Lasso?
5. You set Lasso's alpha very high and every coefficient becomes 0. What is the model now predicting?

### Chapter 2 solutions

**Exercise 2.1**

```python
scores = {}
for col in X.columns:
    model = LinearRegression().fit(X_train[[col]], y_train)
    scores[col] = model.score(X_test[[col]], y_test)

for col, r2 in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
    print(f"{col:>4}: {r2:.3f}")
```

*Why:* `s5` (a blood-serum measure) comes out on top, followed by `bmi`. Several features score near zero or below on their own, yet the full model beats all of them: features that are weak alone can add information in combination.

**Exercise 2.2**

```python
from sklearn.model_selection import cross_val_score, KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)
neg_rmse = cross_val_score(LinearRegression(), X_train, y_train, cv=kf,
                           scoring="neg_root_mean_squared_error")
print("Mean CV RMSE:", -neg_rmse.mean())
```

*Why:* scikit-learn's tools (including the tuning tools in Chapter 3) always try to *maximize* a score. To make "lower error is better" fit that rule, error metrics are reported as negatives.

**Exercise 2.3**

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

alphas = np.logspace(-3, 2, 20)
mean_scores = []
for a in alphas:
    s = cross_val_score(Ridge(alpha=a), X_train, y_train, cv=kf)
    mean_scores.append(s.mean())

best = alphas[np.argmax(mean_scores)]
print(f"Best alpha: {best:.4f}, CV R²: {max(mean_scores):.3f}")

plt.semilogx(alphas, mean_scores, marker="o")
plt.xlabel("alpha (log scale)"); plt.ylabel("Mean CV R²")
plt.title("Ridge: choosing alpha by cross-validation")
plt.show()
```

*Why:* small alphas behave like plain linear regression, so the curve is flat on the left. As alpha grows large, coefficients get squeezed toward zero, the model underfits, and R² drops sharply. Using a log scale matters because the interesting range covers several orders of magnitude. Notice you chose alpha using only training data — the right way to do it.

**Quiz answers**

1. The model is no better than always predicting the average of the target.
2. RMSE is in the same units as the target, so it reads as "typically off by about this much."
3. It gives several scores from different splits, so you see how much the result depends on luck, and it uses more of the data for evaluation.
4. Lasso can set coefficients exactly to zero, dropping features; Ridge only shrinks them.
5. The average of the training target — the intercept is all that's left.

---

# Chapter 3 — Fine-Tuning Your Model

### 3.1 Why accuracy can mislead

Imagine 1,000 card transactions where 10 are fraud. A model that says "genuine" every time scores 99% accuracy and catches no fraud. Whenever one class is rare (fraud, disease, machine failure, customer churn) you need metrics that look at each class separately.

### 3.2 The confusion matrix

For a yes/no problem, pick one class as the **positive** class — usually the rare one you care about catching. Every prediction then lands in one of four boxes:

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actually negative** | True negative (TN) | False positive (FP) |
| **Actually positive** | False negative (FN) | True positive (TP) |

From those four counts:

- **Precision** = TP / (TP + FP). *Of everything I flagged, how much was right?* High precision means few false alarms.
- **Recall** (sensitivity) = TP / (TP + FN). *Of all the real positives, how many did I catch?* High recall means few misses.
- **F1 score** = the harmonic mean of precision and recall. It's high only when *both* are high, so it's a good single number when you care about both.

Which matters more depends on the cost of each mistake:

- Cancer screening: a miss (FN) can be fatal; a false alarm (FP) means an extra test. Favor **recall**.
- A spam filter: a real email sent to spam (FP) is costly; letting one spam through (FN) is mildly annoying. Favor **precision**.

We'll use the breast cancer data again and make **malignant** the positive class. In this dataset malignant is coded 0, so we flip it:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report

data = load_breast_cancer(as_frame=True)
X = data.data
y = (data.target == 0).astype(int)     # 1 = malignant (positive), 0 = benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

knn = KNeighborsClassifier(n_neighbors=6).fit(X_train, y_train)
y_pred = knn.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["benign", "malignant"]))
```

`classification_report` prints precision, recall and F1 for each class. Look at the **malignant** row: recall tells you what share of cancers the model caught.

### 3.3 Logistic regression and predicted probabilities

Despite the name, **logistic regression** is a classification model. It computes a weighted sum of the features (like linear regression), then squashes the result through the **sigmoid function** into a number between 0 and 1, which it treats as the probability of the positive class.

By default, it predicts positive when that probability is above 0.5. That 0.5 is called the **threshold**, and you can move it:

```python
from sklearn.linear_model import LogisticRegression

logreg = LogisticRegression(max_iter=10000)
logreg.fit(X_train, y_train)

probs = logreg.predict_proba(X_test)[:, 1]   # column 1 = probability of malignant
print(probs[:10].round(3))

# Default threshold 0.5 versus a cautious threshold 0.3
for t in [0.5, 0.3]:
    preds = (probs >= t).astype(int)
    print(f"Threshold {t}:")
    print(confusion_matrix(y_test, preds))
```

- `max_iter=10000` gives the fitting algorithm enough steps to finish. Without it you'll see a "failed to converge" warning, because these features are on very different scales. You may still see that warning later in this chapter when tuning tries large values of `C`; it's safe to ignore for now. Scaling (Chapter 4) is the real fix.
- `predict_proba` returns one column per class; `[:, 1]` selects the positive class.

Lowering the threshold to 0.3 flags more tumors as malignant: recall rises (fewer missed cancers) and precision falls (more false alarms). **Choosing the threshold is a business or medical decision, not a technical one.** The model gives you probabilities; you decide where to draw the line.

### 3.4 The ROC curve and AUC

Rather than checking thresholds one by one, the **ROC curve** shows every threshold at once. For each possible threshold it plots:

- **True positive rate** (= recall) on the y-axis, against
- **False positive rate** = FP / (FP + TN) on the x-axis — the share of negatives wrongly flagged.

```python
from sklearn.metrics import RocCurveDisplay, roc_auc_score

RocCurveDisplay.from_estimator(logreg, X_test, y_test)
plt.plot([0, 1], [0, 1], "k--", label="Random guessing")
plt.legend()
plt.show()

print("ROC AUC:", roc_auc_score(y_test, probs))
```

A perfect model hugs the top-left corner (catches everything, no false alarms). A model that guesses randomly follows the diagonal.

**AUC (area under the curve)** sums the curve up in one number: 1.0 is perfect, 0.5 is random. It has a nice plain meaning: *the probability that the model ranks a randomly chosen positive above a randomly chosen negative.* Because it covers every threshold, AUC is a good way to compare models before you've chosen a threshold.

### 3.5 Hyperparameter tuning

Hyperparameters such as KNN's `n_neighbors`, Ridge's `alpha` and logistic regression's `C` (the inverse of regularization strength: smaller C = stronger penalty) aren't learned by `fit`. You choose them. The right way to choose:

1. Try many values.
2. Score each one with **cross-validation on the training set**.
3. Pick the best, then check it **once** on the test set.

**Grid search** tries every combination you list:

```python
from sklearn.model_selection import GridSearchCV, KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {
    "n_neighbors": np.arange(1, 31),
    "weights": ["uniform", "distance"],
}
grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=kf, scoring="recall")
grid.fit(X_train, y_train)

print("Best settings:", grid.best_params_)
print("Best CV recall:", grid.best_score_)
print("Test recall:", grid.score(X_test, y_test))
```

That's 30 × 2 = 60 combinations, each fitted 5 times = 300 fits. Grids grow fast: three hyperparameters with 10 values each and 5 folds is 5,000 fits.

- `scoring="recall"` tunes for catching cancers rather than for raw accuracy. Always tune for the metric you actually care about.
- `weights="distance"` makes closer neighbors count more in the vote.
- After searching, `GridSearchCV` automatically refits the best model on all the training data, so `grid` can be used straight away to predict.

**Random search** samples a fixed number of combinations at random, which is much cheaper on big grids and often finds something just as good:

```python
from sklearn.model_selection import RandomizedSearchCV

param_dist = {"C": np.logspace(-3, 3, 50)}
rand = RandomizedSearchCV(
    LogisticRegression(max_iter=10000), param_dist,
    n_iter=15, cv=kf, scoring="roc_auc", random_state=42,
)
rand.fit(X_train, y_train)
print("Best C:", rand.best_params_, "CV AUC:", rand.best_score_)
```

Course 12 (Hyperparameter Tuning) goes much deeper, including smarter methods that learn from earlier tries.

### Chapter 3 exercises

**Exercise 3.1 — Read a confusion matrix by hand.** A model's confusion matrix on 200 loan applicants is below (positive = defaults on the loan). Without code, calculate accuracy, precision, recall and F1. Then explain in one sentence whether you'd be happy with this model if missed defaults cost the bank 10× more than wrongly rejected applicants.

```
                 Predicted no default   Predicted default
Actual no default         150                  10
Actual default             25                  15
```

**Exercise 3.2 — Choose a threshold.** Using the logistic regression from 3.3, loop over thresholds from 0.1 to 0.9 in steps of 0.1. For each, print precision and recall for malignant. Find the highest threshold that still gives recall of at least 0.97.

```python
from sklearn.metrics import precision_score, recall_score

for t in np.arange(0.1, 1.0, 0.1):
    preds = (probs >= t).astype(int)
    # TODO: compute and print precision and recall for this threshold
```

**Exercise 3.3 — Tune and compare two models.** Tune KNN (`n_neighbors` 1–30) and logistic regression (`C` from `np.logspace(-3, 3, 20)`) with `GridSearchCV`, both with `scoring="roc_auc"` and the same 5-fold `KFold`. Report each model's best CV AUC and its test AUC. Which would you pick, and why?

> Hint: for test AUC you need probabilities: `roc_auc_score(y_test, grid.predict_proba(X_test)[:, 1])`.

### Chapter 3 quiz

1. In a spam filter, which is usually worse: low precision or low recall? Why?
2. What does an AUC of 0.5 mean?
3. You lower the threshold from 0.5 to 0.2. What usually happens to recall and precision?
4. Why must you never pick hyperparameters using the test set?
5. A grid has 4 values of one hyperparameter and 5 of another, with 10-fold CV. How many model fits is that?

### Chapter 3 solutions

**Exercise 3.1**

- TP = 15, FN = 25, FP = 10, TN = 150.
- Accuracy = (150 + 15) / 200 = **0.825**
- Precision = 15 / (15 + 10) = **0.60**
- Recall = 15 / (15 + 25) = **0.375**
- F1 = 2 × 0.60 × 0.375 / (0.60 + 0.375) ≈ **0.46**

No — the model misses 25 of 40 defaulters (recall 0.375). If missed defaults are 10× costlier, you'd lower the threshold to catch more of them, accepting more false alarms. The 82.5% accuracy looks fine and hides exactly this problem.

**Exercise 3.2**

```python
from sklearn.metrics import precision_score, recall_score

best_t = None
for t in np.arange(0.1, 1.0, 0.1):
    preds = (probs >= t).astype(int)
    p = precision_score(y_test, preds)
    r = recall_score(y_test, preds)
    print(f"t={t:.1f}  precision={p:.3f}  recall={r:.3f}")
    if r >= 0.97:
        best_t = t
print("Highest threshold with recall ≥ 0.97:", best_t)
```

*Why:* as the threshold rises, recall falls and precision rises. You want the *highest* threshold that still meets the recall target, because that gives the best precision you can get while keeping recall where you need it. In a real project you'd make this choice with cross-validated or validation-set predictions, not the test set; we use the test set here only to see the effect.

**Exercise 3.3**

```python
from sklearn.metrics import roc_auc_score

kf = KFold(n_splits=5, shuffle=True, random_state=42)

knn_grid = GridSearchCV(KNeighborsClassifier(),
                        {"n_neighbors": np.arange(1, 31)},
                        cv=kf, scoring="roc_auc").fit(X_train, y_train)

lr_grid = GridSearchCV(LogisticRegression(max_iter=10000),
                       {"C": np.logspace(-3, 3, 20)},
                       cv=kf, scoring="roc_auc").fit(X_train, y_train)

for name, g in [("KNN", knn_grid), ("LogReg", lr_grid)]:
    test_auc = roc_auc_score(y_test, g.predict_proba(X_test)[:, 1])
    print(f"{name}: best {g.best_params_}, CV AUC {g.best_score_:.3f}, test AUC {test_auc:.3f}")
```

*Why:* logistic regression usually comes out slightly ahead here. Base your choice on the **CV** score, which you were allowed to look at while deciding; the test score is the final confirmation. If the two are close, logistic regression also wins on other grounds: it's fast to predict and its coefficients can be explained to a doctor or regulator.

**Quiz answers**

1. Usually low precision: it means real emails end up in spam, which is costlier than an occasional spam getting through.
2. The model ranks cases no better than random guessing.
3. Recall rises (more positives caught) and precision falls (more false alarms).
4. Because then the test score is no longer an honest estimate for new data — you've tuned the model to that specific test set.
5. 4 × 5 = 20 combinations × 10 folds = 200 fits (plus one final refit of the best model).

---

# Chapter 4 — Preprocessing and Pipelines

Real data is messy: text categories, missing values and features on wildly different scales. scikit-learn models need numbers only, with no gaps. This chapter turns messy data into model-ready data and wraps every step into a **pipeline** so it's repeatable and leak-free.

### 4.1 The dataset: Palmer penguins

344 penguins from three species, with island, bill length and depth, flipper length, body mass and sex. It's small, real, and has exactly the problems we need: categories and missing values.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

penguins = sns.load_dataset("penguins")     # downloads a small CSV the first time
print(penguins.head())
print(penguins.dtypes)
print(penguins.isna().sum())
```

Our goal: **predict body mass (grams) from everything else** — a regression problem with both categorical and numeric features.

### 4.2 Categorical features: one-hot encoding

`species`, `island` and `sex` are text. You can't just number them (Adelie = 0, Chinstrap = 1, Gentoo = 2) because that tells the model Gentoo is "twice" Chinstrap, which is nonsense.

**One-hot encoding** creates one 0/1 column per category:

| species | species_Adelie | species_Chinstrap | species_Gentoo |
|---|---|---|---|
| Adelie | 1 | 0 | 0 |
| Gentoo | 0 | 0 | 1 |

In pandas you can do this quickly with `get_dummies`:

```python
dummies = pd.get_dummies(penguins[["species", "island"]], drop_first=True)
print(dummies.head())
```

`drop_first=True` drops one column per feature, because it's redundant: if a penguin isn't Chinstrap or Gentoo, it must be Adelie. Linear models in particular prefer that the redundant column is removed.

`get_dummies` is fine for exploring, but for modelling we'll use scikit-learn's `OneHotEncoder`, because it **remembers** which categories it saw during training. That matters when new data has a category the training data didn't — `get_dummies` would silently create a different set of columns.

### 4.3 Missing values

Two penguins have no measurements at all, and some more are missing `sex`. Your options:

- **Drop rows** with missing values. Simple, and fine when only a few rows are affected — but you lose data, and if the missing rows are unusual in some way, you bias the result.
- **Impute**: fill gaps with a sensible value — the mean or median for numbers, the most common value for categories.

```python
# The two rows with no measurements can't be predicted at all, so drop them.
# Rows missing only 'sex' we'll keep and impute.
penguins = penguins.dropna(subset=["body_mass_g", "bill_length_mm"])
print(penguins.isna().sum())
```

To impute in scikit-learn:

```python
from sklearn.impute import SimpleImputer

imp = SimpleImputer(strategy="most_frequent")
sex_filled = imp.fit_transform(penguins[["sex"]])
print(pd.Series(sex_filled.ravel()).value_counts())
```

Imputers, scalers and encoders are **transformers**: they have `fit` (learn something from data, such as the most common value) and `transform` (apply it). `fit_transform` does both at once.

### 4.4 Scaling

Bill depth is around 15–20 mm, while body mass is around 3,000–6,000 g. Many models care about scale:

- **KNN** measures distance, so a feature measured in thousands drowns out one measured in tens.
- **Regularized models** (Ridge, Lasso, logistic regression) penalize coefficient size, which depends on units.
- Tree-based models (Course 4) don't care about scale.

**Standardization** (`StandardScaler`) rescales each feature to mean 0 and standard deviation 1, by subtracting the mean and dividing by the standard deviation.

See the effect with KNN on the breast cancer data from Chapter 3, whose features range from about 0.001 to 2,500:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3, random_state=42, stratify=yc)

raw = KNeighborsClassifier().fit(Xc_tr, yc_tr)
print("Unscaled KNN accuracy:", raw.score(Xc_te, yc_te))

scaler = StandardScaler().fit(Xc_tr)            # learn means/stds from TRAINING data only
scaled = KNeighborsClassifier().fit(scaler.transform(Xc_tr), yc_tr)
print("Scaled KNN accuracy:  ", scaled.score(scaler.transform(Xc_te), yc_te))
```

Scaling typically lifts KNN by several percentage points here.

Notice the scaler is **fitted on training data only**, then applied to both sets. If you fitted it on all the data, information about the test set (its mean and spread) would leak into training. This is called **data leakage**: it makes your scores look better than they'll be on genuinely new data. Leaks are easy to cause by accident, which is exactly why pipelines exist.

### 4.5 Pipelines and ColumnTransformer

A **Pipeline** chains steps together: any number of transformers, then a model at the end. Calling `fit` on the pipeline fits each step in order on the training data; calling `predict` runs new data through the same steps. Inside cross-validation, the whole pipeline is refitted on each training fold, so **preprocessing can't leak**.

Different columns need different treatment, which is what **ColumnTransformer** is for: it sends each group of columns through its own steps and joins the results.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge

X = penguins.drop(columns="body_mass_g")
y = penguins["body_mass_g"]

numeric_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]
categorical_cols = ["species", "island", "sex"]

numeric_steps = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_steps = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocess = ColumnTransformer([
    ("num", numeric_steps, numeric_cols),
    ("cat", categorical_steps, categorical_cols),
])

model = Pipeline([
    ("prep", preprocess),
    ("reg", Ridge(alpha=1.0)),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model.fit(X_train, y_train)
print("Test R²:", model.score(X_test, y_test))
```

- `handle_unknown="ignore"` means a category never seen in training becomes all zeros instead of crashing.
- You can tune any step's settings with grid search by naming the step: for example `{"reg__alpha": [0.1, 1, 10]}`. The double underscore means "the `alpha` setting of the step called `reg`."

This penguin model reaches R² of about 0.9: species, sex and flipper length predict weight very well.

### 4.6 Comparing several models fairly

With preprocessing inside a pipeline, swapping the model at the end is easy. Compare several with the same cross-validation folds:

```python
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.neighbors import KNeighborsRegressor

candidates = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1.0),
    "KNN": KNeighborsRegressor(n_neighbors=10),
}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

results = {}
for name, reg in candidates.items():
    pipe = Pipeline([("prep", preprocess), ("reg", reg)])
    results[name] = cross_val_score(pipe, X_train, y_train, cv=kf,
                                    scoring="neg_root_mean_squared_error") * -1

plt.boxplot(list(results.values()), tick_labels=list(results.keys()))
plt.ylabel("CV RMSE (grams) — lower is better")
plt.title("Model comparison")
plt.show()

for name, r in results.items():
    print(f"{name:>6}: RMSE {r.mean():.0f} ± {r.std():.0f} g")
```

The box plot shows each model's spread across folds, not just its average. When boxes overlap heavily, the models are effectively tied, and you should prefer the simpler or more explainable one.

### 4.7 The final test

Once you've chosen a model using cross-validation only, fit it on the full training set and score it **once** on the test set:

```python
final = Pipeline([("prep", preprocess), ("reg", Ridge(alpha=1.0))])
final.fit(X_train, y_train)
y_pred = final.predict(X_test)

from sklearn.metrics import root_mean_squared_error
print("Test RMSE:", root_mean_squared_error(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.6)
lims = [y.min(), y.max()]
plt.plot(lims, lims, "k--")
plt.xlabel("Actual body mass (g)"); plt.ylabel("Predicted body mass (g)")
plt.title("Predicted vs actual")
plt.show()
```

Points near the dashed line are good predictions. Look for patterns in the misses — for example, if the model always under-predicts the heaviest birds, that's a hint about what to try next.

### Chapter 4 exercises

**Exercise 4.1 — Classify species.** Build a pipeline that predicts `species` from the other columns (excluding `species`, of course) using `LogisticRegression(max_iter=1000)`. Use the same kind of ColumnTransformer as in 4.5 — but notice `species` is now the target, so the categorical columns change. Report 5-fold CV accuracy.

```python
X = penguins.drop(columns="species")
y = penguins["species"]

numeric_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
categorical_cols = ___   # TODO

# TODO: build preprocess (ColumnTransformer) and a Pipeline ending in LogisticRegression
# TODO: run cross_val_score with 5 folds and print mean accuracy
```

> Hint: this is a 3-class problem. scikit-learn's classifiers handle more than two classes automatically; you don't need to change anything.

**Exercise 4.2 — Prove the leak.** Using the breast cancer data, compare two approaches with 5-fold CV and KNN:
(a) scale *all* of X with `StandardScaler` first, then run `cross_val_score` on the scaled data;
(b) put the scaler inside a Pipeline and run `cross_val_score` on the raw data.
Print both mean scores. On this dataset they come out identical or nearly so. Explain in two sentences why (b) is still the right way, and what kind of data would make the gap bigger.

**Exercise 4.3 — Tune a pipeline.** Using the body-mass pipeline from 4.5, run a `GridSearchCV` that tunes the Ridge `alpha` (try `np.logspace(-2, 3, 12)`) **and** the numeric imputer's strategy (`"mean"` or `"median"`) at the same time. Use `scoring="neg_root_mean_squared_error"`. Print the best settings and best CV RMSE.

> Hint: the imputer's setting lives inside a pipeline inside a ColumnTransformer inside a pipeline. Its name is `prep__num__impute__strategy`.

### Chapter 4 quiz

1. Why not encode Adelie/Chinstrap/Gentoo as 0/1/2?
2. Which of these needs scaled features: KNN, Lasso, a decision tree?
3. What is data leakage, and how do pipelines prevent it?
4. What does `handle_unknown="ignore"` do in `OneHotEncoder`?
5. In a pipeline, what does `reg__alpha` refer to?

### Chapter 4 solutions

**Exercise 4.1**

```python
X = penguins.drop(columns="species")
y = penguins["species"]

numeric_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
categorical_cols = ["island", "sex"]

preprocess_cls = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
])
from sklearn.linear_model import LogisticRegression
clf = Pipeline([("prep", preprocess_cls), ("clf", LogisticRegression(max_iter=1000))])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=kf)
print("CV accuracy:", scores.mean())
```

*Why:* accuracy is about 0.99 — penguin species are very easy to tell apart from bill and flipper measurements. Accuracy is a fair metric here because the three classes are reasonably balanced. Running CV on all the data is fine here because we're not choosing between models; if we were, we'd hold a test set back as usual.

**Exercise 4.2**

```python
from sklearn.datasets import load_breast_cancer
Xc, yc = load_breast_cancer(return_X_y=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# (a) leaky: scaler sees every row, including each fold's test rows
Xc_scaled = StandardScaler().fit_transform(Xc)
leaky = cross_val_score(KNeighborsClassifier(), Xc_scaled, yc, cv=kf)

# (b) correct: scaler is refitted on each training fold only
pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
clean = cross_val_score(pipe, Xc, yc, cv=kf)

print("Leaky:", leaky.mean(), " Pipeline:", clean.mean())
```

*Why:* in (a) each fold's "unseen" rows already influenced the means and standard deviations used for scaling, so they weren't truly unseen. Scaling leaks only a little, but steps that learn more — imputing from other rows, selecting features by their correlation with the target, encoding categories using the target — can leak a lot, especially on small or time-ordered datasets. The pipeline makes the honest version the default.

**Exercise 4.3**

```python
from sklearn.model_selection import GridSearchCV

X = penguins.drop(columns="body_mass_g")
y = penguins["body_mass_g"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = Pipeline([("prep", preprocess), ("reg", Ridge())])
param_grid = {
    "reg__alpha": np.logspace(-2, 3, 12),
    "prep__num__impute__strategy": ["mean", "median"],
}
grid = GridSearchCV(model, param_grid, cv=5, scoring="neg_root_mean_squared_error")
grid.fit(X_train, y_train)

print("Best:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)
```

*Why:* the double-underscore path walks down through the nested steps: the pipeline step `prep` → its transformer `num` → that pipeline's step `impute` → the setting `strategy`. You can tune any setting anywhere in the pipeline this way. The imputer choice makes almost no difference here, because the numeric columns have no missing values after 4.3's drop; on messier data it matters more.

**Quiz answers**

1. It invents an order and distances between species ("Gentoo is twice Chinstrap") that don't exist.
2. KNN and Lasso. Decision trees split on one feature at a time, so scale doesn't matter.
3. Leakage is when information from the evaluation data influences training, making scores look better than they really are. Pipelines refit every preprocessing step on the training portion only, including inside each CV fold.
4. A category not seen during training is encoded as all zeros instead of raising an error.
5. The `alpha` setting of the pipeline step named `reg`.

---

# Course project — Loan Default Predictor

### The brief

A consumer lender wants to flag applicants likely to default **before** approving their loan. Missing a defaulter (approving a bad loan) costs the lender about **5×** as much as wrongly rejecting a good applicant. Your job: build a model, choose a decision threshold that reflects those costs, and explain your results to a non-technical manager.

### Data

**German Credit dataset** — 1,000 applicants, 20 features (checking-account status, loan duration, credit history, purpose, amount, savings, employment length, age, housing and more), target `good` / `bad`. It mixes numeric and categorical features, which makes it a good fit for this course.

```python
from sklearn.datasets import fetch_openml
credit = fetch_openml("credit-g", version=1, as_frame=True)
df = credit.frame
print(df.shape)
print(df["class"].value_counts())
```

**Stretch option:** Kaggle's *Home Credit Default Risk* is much bigger (300,000+ applicants, many tables). Only try it after finishing the main project.

### Steps

1. **Repo and README.** Create a Git repo (`loan-default-predictor`) with a `notebooks/` folder and a README. Write the problem statement in the README *first*.
2. **Explore.** Class balance, missing values, feature types, a few plots of default rate by category (for example by `checking_status` and `purpose`). Write down three things you noticed.
3. **Baseline.** Score a `DummyClassifier`. Make **bad** the positive class.
4. **Pipeline.** ColumnTransformer with imputation, scaling and one-hot encoding. Hold back a stratified 20% test set.
5. **Compare models with cross-validation.** At least KNN, logistic regression, and one regularization setting variation. Use ROC AUC to compare, and show a box plot.
6. **Tune** the best model with `GridSearchCV` or `RandomizedSearchCV`, scoring on ROC AUC.
7. **Choose a threshold by cost.** Using cross-validated probabilities on the training set (`cross_val_predict(..., method="predict_proba")`), calculate total cost at each threshold with cost = 5 × FN + 1 × FP, and pick the threshold with the lowest cost.
8. **Final test.** Apply the tuned model and chosen threshold to the test set *once*. Report the confusion matrix, precision, recall, AUC and total cost, compared with the baseline.
9. **Explain.** Plot the logistic regression coefficients (after one-hot encoding) and describe the top factors that raise or lower default risk.
10. **Write up.** Finish the README for a manager: what the model does, how good it is in plain terms ("catches X of every 10 defaulters, and wrongly rejects Y of every 100 good applicants"), what it doesn't do, and what you'd try next.

> Hint for step 7: `cross_val_predict` returns one out-of-fold prediction per training row, which means every probability came from a model that didn't see that row. That makes it safe for choosing a threshold without touching the test set.

> Hint for step 9: `model.named_steps["prep"].get_feature_names_out()` gives the column names after one-hot encoding, in the same order as the coefficients.

### What "done" looks like

| Area | Done when… |
|---|---|
| Honesty | The test set was used exactly once, at the end; all choices came from CV |
| Metrics | You report more than accuracy, and justify the metric you optimized |
| Threshold | Chosen from the cost ratio, with a cost-vs-threshold plot |
| Pipeline | All preprocessing is inside a Pipeline; no manual scaling outside it |
| Explanation | A non-technical reader understands the README's results section |
| Repo | Someone can clone it, `pip install -r requirements.txt`, and rerun the notebook |

### Stretch goals

- Add `class_weight="balanced"` to logistic regression and compare with your threshold approach. Are they doing the same thing?
- Plot precision and recall against threshold on one chart, marking your chosen threshold.
- Move the training code out of the notebook into `train.py` that saves the fitted pipeline with `joblib`, and a `predict.py` that loads it and scores a CSV of new applicants. This is the first step toward Capstone 1.

Bring the README to me when you've finished and I'll review it like a hiring manager would.

---

# Cheat sheet

```python
# Split
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Fit / predict / score
model.fit(X_tr, y_tr); model.predict(X_te); model.score(X_te, y_te)
model.predict_proba(X_te)[:, 1]                     # positive-class probabilities

# Cross-validation
from sklearn.model_selection import KFold, cross_val_score, cross_val_predict
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cross_val_score(model, X_tr, y_tr, cv=kf, scoring="roc_auc")

# Tuning
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
GridSearchCV(model, {"step__param": [...]}, cv=kf, scoring="...").fit(X_tr, y_tr)

# Metrics
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score,
                             RocCurveDisplay, root_mean_squared_error)

# Preprocessing pipeline
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
```

| Situation | Reach for |
|---|---|
| First look at a classification problem | `DummyClassifier`, then KNN or logistic regression |
| First look at a regression problem | `DummyRegressor`, then linear regression or Ridge |
| Rare positive class | Precision, recall, F1, ROC AUC — not accuracy |
| Need explainable coefficients | Logistic regression / Ridge / Lasso, with scaled features |
| Too many features | Lasso (shows which features matter) |
| Text categories | `OneHotEncoder(handle_unknown="ignore")` |
| Missing values | `SimpleImputer` inside a pipeline |
| Choosing settings | `GridSearchCV` (small grid) or `RandomizedSearchCV` (big grid) |

# Glossary

- **Feature / target:** the inputs (`X`) and the answer to predict (`y`).
- **Classification / regression:** predicting a category / a number.
- **Parameter / hyperparameter:** learned by `fit` / chosen by you before `fit`.
- **Baseline:** the score of a trivial model (most common class or average value) that any real model must beat.
- **Overfitting / underfitting:** too flexible, memorizes noise / too simple, misses the pattern.
- **Cross-validation:** scoring on several train/validate splits of the training data to get a more reliable estimate.
- **Regularization:** penalizing large coefficients to reduce overfitting (Ridge, Lasso; `alpha`, `C`).
- **Confusion matrix:** counts of true/false positives/negatives.
- **Precision / recall / F1:** how many flags were right / how many positives were caught / a balance of both.
- **Threshold:** the probability above which a case is called positive.
- **ROC curve / AUC:** recall vs. false-alarm rate across all thresholds / the area under it (0.5 random, 1.0 perfect).
- **One-hot encoding:** one 0/1 column per category.
- **Imputation:** filling missing values.
- **Standardization:** rescaling a feature to mean 0, standard deviation 1.
- **Data leakage:** information from evaluation data sneaking into training, making scores look too good.
- **Pipeline:** a chain of preprocessing steps and a model, fitted and applied as one unit.

**Next:** Course 2 — Unsupervised Learning in Python, where there's no target at all and the model has to find structure on its own.
