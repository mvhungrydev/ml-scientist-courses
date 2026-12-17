# Course 20 — Machine Learning with PySpark

*Part 5: Big data and competitions · My version of DataCamp's "Machine Learning with PySpark"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 4–5 hours for the course project |
| You need | Course 19 (PySpark), and the modeling ideas from Courses 1, 3, 4 and 11 |
| You'll use | PySpark 3.5+ (`pyspark.ml`), pandas, NumPy |
| You'll finish with | A taxi-fare model trained on millions of rows with a Spark pipeline, in its own Git repo |

---

## How to use this course

Same structure as before, with four chapters. You already know how to build models with scikit-learn. This course shows how to do the same with **Spark MLlib** (`pyspark.ml`), which trains on data spread across a cluster. The ideas are identical — train/test splits, feature engineering, regularization, cross-validation, ensembles. What changes is the **API**: Spark models expect all features in a single **vector column**, and the whole workflow is built from **transformers**, **estimators** and **pipelines**.

When to use Spark ML instead of scikit-learn: when the training data doesn't fit on one machine, or when the data already lives in Spark (a data lake, Databricks, EMR) and moving it out is the bottleneck. For data that fits in memory, scikit-learn is simpler and usually faster.

### Setup

```bash
pip install pyspark pandas numpy pyarrow matplotlib
```

Java 17 or 21 as in Course 19.

### Data

- **`flights.parquet`** from Course 19 (section 1.2 generates it, 1.10 saves it as Parquet). You'll predict whether a flight arrives late, and how long it's in the air.
- **`sms.csv`** — 6,000 short text messages labeled spam or not, generated in Chapter 2.

### Learning goals

By the end of this course you can:

- Explain transformers, estimators and pipelines in Spark ML.
- Prepare features with `StringIndexer`, `OneHotEncoder`, `VectorAssembler` and `Bucketizer`.
- Train and evaluate classification and regression models: decision trees, logistic regression, linear regression.
- Process text with `Tokenizer`, `StopWordsRemover`, `HashingTF` and `IDF`.
- Regularize with ridge, lasso and elastic net.
- Build `Pipeline`s, tune them with `CrossValidator` and `ParamGridBuilder`, and use random forests and gradient-boosted trees.

---

# Chapter 1 — Introduction

### 1.1 Spark ML's building blocks

Spark ML is built from three kinds of objects:

- **Transformer** — has `.transform(df)`, which returns a DataFrame with new columns added. Examples: `VectorAssembler`, `Tokenizer`, and every *fitted* model.
- **Estimator** — has `.fit(df)`, which learns from data and returns a transformer. Examples: `StringIndexer` (learns the categories), `LogisticRegression` (learns coefficients).
- **Pipeline** — a sequence of transformers and estimators, itself an estimator (Chapter 4).

Compare scikit-learn: `fit` is the same; `transform` replaces both `transform` and `predict` — a fitted Spark model **adds** prediction columns to the DataFrame rather than returning an array.

### 1.2 Load and prepare the data

```python
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.master("local[*]").appName("ml-pyspark")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

flights = spark.read.parquet("flights.parquet")
flights = (flights
           .filter(F.col("cancelled") == 0)
           .withColumn("month", F.month("flight_date"))
           .withColumn("late", (F.col("arr_delay") > 15).cast("int"))
           .select("month", "dep_hour", "carrier", "origin", "dest", "distance", "air_time", "dep_delay", "late"))
flights.groupBy("late").count().show()
```

The goal: predict whether a flight will arrive more than 15 minutes late **before it departs**. That rules out `dep_delay` as a feature — at prediction time you don't know it yet. (Exercise 1.3 shows what happens if you use it anyway.)

### 1.3 Categorical columns: StringIndexer

Spark models need numbers. `StringIndexer` maps each category to an index, the most frequent first:

```python
from pyspark.ml.feature import StringIndexer

indexer = StringIndexer(inputCols=["carrier", "origin"], outputCols=["carrier_idx", "origin_idx"])
indexer_model = indexer.fit(flights)            # learns the categories
indexed = indexer_model.transform(flights)      # adds the index columns
indexed.select("carrier", "carrier_idx", "origin", "origin_idx").distinct().orderBy("carrier_idx").show(6)
print(indexer_model.labelsArray[0])
```

`StringIndexer` is an estimator (it learns the category list); the fitted `indexer_model` is a transformer. Trees can use these indexes directly. For linear models, you'll one-hot encode them (Chapter 3), because index 5 isn't "more" than index 2.

### 1.4 VectorAssembler

Spark models take **one** column of feature vectors. `VectorAssembler` combines several numeric columns into one:

```python
from pyspark.ml.feature import VectorAssembler

assembler = VectorAssembler(inputCols=["month", "dep_hour", "distance", "carrier_idx", "origin_idx"],
                            outputCol="features")
data = assembler.transform(indexed)
data.select("features", "late").show(5, truncate=False)
```

The `features` column holds a vector per row. Spark sometimes shows vectors in a compact **sparse** format, `(size, [indices], [values])`, which stores only the non-zero values — important when one-hot encoding creates thousands of mostly-zero columns.

### 1.5 Train/test split and a decision tree

```python
train, test = data.randomSplit([0.8, 0.2], seed=42)
print("train:", train.count(), " test:", test.count())

from pyspark.ml.classification import DecisionTreeClassifier

tree = DecisionTreeClassifier(featuresCol="features", labelCol="late", maxDepth=5, seed=42)
tree_model = tree.fit(train)
pred = tree_model.transform(test)
pred.select("late", "prediction", "probability").show(5, truncate=False)
```

- `randomSplit` splits by random fractions — counts are close to, not exactly, 80/20.
- The fitted model adds three columns: `rawPrediction`, `probability` (a vector: [P(class 0), P(class 1)]) and `prediction`.
- `maxBins` (default 32) limits how many categories a tree considers per split; a categorical column with more than 32 distinct values needs a higher `maxBins`.

### 1.6 Evaluating a classifier

```python
pred.groupBy("late", "prediction").count().orderBy("late", "prediction").show()

from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator

acc = MulticlassClassificationEvaluator(labelCol="late", metricName="accuracy").evaluate(pred)
auc = BinaryClassificationEvaluator(labelCol="late", rawPredictionCol="probability",
                                    metricName="areaUnderROC").evaluate(pred)
baseline = 1 - test.agg(F.avg("late")).first()[0]
print(f"accuracy {acc:.3f}  (always-on-time baseline {baseline:.3f})   AUC {auc:.3f}")
```

One Spark trap: `BinaryClassificationEvaluator` ranks rows by the `rawPrediction` column by default. For logistic regression that's fine, but for a decision tree `rawPrediction` holds the **raw class counts** in each leaf — a big leaf with many on-time flights can have more "late" counts than a small leaf that's mostly late. Ranking by counts scrambles the order and can even give an AUC **below 0.5**. For tree models, always pass `rawPredictionCol="probability"`.

The grouped counts are the **confusion matrix** (Course 1). Always compare accuracy with the baseline of predicting the majority class: when most flights aren't late, high accuracy can mean nothing. **AUC** (Course 1) measures how well the probabilities rank late flights above on-time ones, and isn't fooled by class imbalance.

Delays are hard to predict from schedule information alone — most of the variation in the simulated data is random, just as in real life. Here the depth-5 tree reaches an AUC of about 0.60 while its accuracy (0.744) barely beats the always-on-time baseline (0.742) — it almost never predicts "late" at the default threshold, but its probabilities still rank flights better than chance. That ranking is useful: an airline could use it to prioritize which flights get extra turnaround staff.

### Chapter 1 exercises

**Exercise 1.1 — Depth.** Train trees with `maxDepth` 2, 5, 10 and 15. Record training and test AUC for each. Where does overfitting start?

**Exercise 1.2 — What does the tree use?** Print `tree_model.featureImportances` next to the input column names. Which features matter? Does that match how the data was generated (Course 19, section 1.2)?

```python
names = assembler.getInputCols()
importances = tree_model.featureImportances.toArray()
# TODO: print names and importances, sorted by importance
```

**Exercise 1.3 — Leakage.** Add `dep_delay` to the features and retrain. What happens to the AUC? Why is this model useless for the stated goal?

### Chapter 1 quiz

1. What's the difference between a transformer and an estimator? Is a fitted model a transformer or an estimator?
2. What does `VectorAssembler` do, and why is it needed?
3. What three columns does a fitted classifier add?
4. Why compare accuracy with a baseline?
5. Why can't `dep_delay` be a feature here?

### Chapter 1 solutions

**Exercise 1.1**

```python
evaluator = BinaryClassificationEvaluator(labelCol="late", rawPredictionCol="probability", metricName="areaUnderROC")
for depth in [2, 5, 10, 15]:
    m = DecisionTreeClassifier(featuresCol="features", labelCol="late", maxDepth=depth, seed=42).fit(train)
    print(f"depth {depth:>2}: train AUC {evaluator.evaluate(m.transform(train)):.3f}"
          f"  test AUC {evaluator.evaluate(m.transform(test)):.3f}")
```

*Why:* you'll see roughly: depth 2 → 0.500/0.500, depth 5 → 0.60/0.60, depth 10 → 0.64/0.63, depth 15 → 0.73/0.59 (train/test). Training AUC keeps rising with depth; test AUC peaks around depth 10 and then falls as the tree memorizes noise — the growing gap is overfitting (Course 4).

The depth-2 result of exactly 0.5 is a Spark quirk worth knowing: after training, Spark **merges sibling leaves that predict the same class**. Every depth-2 leaf predicts "on time" (no leaf is more than 50% late), so the whole tree collapses to a single leaf with one probability for every flight.

**Exercise 1.2**

```python
names = assembler.getInputCols()
importances = tree_model.featureImportances.toArray()
for name, imp in sorted(zip(names, importances), key=lambda x: -x[1]):
    print(f"{name:>12}: {imp:.3f}")
```

*Why:* the simulation made delays grow with departure hour, jump in summer and December, and rise for one carrier and two hub airports. The tree finds most of them: `dep_hour` dominates (about 0.68), then `origin_idx` (0.20) and `month` (0.12). Carrier gets almost nothing (0.004) — only one carrier differs, and at depth 5 the tree spends its splits on bigger effects first. `distance` played no part in the simulation and scores about 0.001.

**Exercise 1.3**

```python
leaky_assembler = VectorAssembler(inputCols=assembler.getInputCols() + ["dep_delay"], outputCol="features")
leaky = leaky_assembler.transform(indexed)
ltrain, ltest = leaky.randomSplit([0.8, 0.2], seed=42)
leaky_model = DecisionTreeClassifier(featuresCol="features", labelCol="late", maxDepth=5, seed=42).fit(ltrain)
print(f"AUC with dep_delay: {evaluator.evaluate(leaky_model.transform(ltest)):.3f}")
```

*Why:* arrival delay is mostly departure delay, so the AUC jumps from about 0.60 to about 0.86. But the goal is to predict lateness **before departure**, when `dep_delay` doesn't exist yet. The model looks brilliant in testing and is useless in production — the target leakage of Course 11. Always ask "will I have this value at prediction time?"

**Quiz answers**

1. A transformer changes a DataFrame with `transform`; an estimator learns from data with `fit` and returns a transformer. A fitted model is a transformer.
2. It combines several columns into one vector column; Spark ML models read all features from a single column.
3. `rawPrediction`, `probability` and `prediction`.
4. With imbalanced classes, predicting the majority class scores high accuracy without learning anything.
5. It's only known after departure, so using it is target leakage.

---

# Chapter 2 — Classification

### 2.1 Logistic regression

Logistic regression (Course 3) in Spark:

```python
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

spark = (SparkSession.builder.master("local[*]").appName("ml-classification")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

flights = (spark.read.parquet("flights.parquet")
           .filter(F.col("cancelled") == 0)
           .withColumn("month", F.month("flight_date"))
           .withColumn("late", (F.col("arr_delay") > 15).cast("int"))
           .withColumn("peak_month", F.col("month").isin(6, 7, 12).cast("int")))

idx = StringIndexer(inputCols=["carrier", "origin"], outputCols=["carrier_idx", "origin_idx"]).fit(flights)
ohe = OneHotEncoder(inputCols=["carrier_idx", "origin_idx"], outputCols=["carrier_ohe", "origin_ohe"]).fit(idx.transform(flights))
assembler = VectorAssembler(inputCols=["dep_hour", "peak_month", "distance", "carrier_ohe", "origin_ohe"], outputCol="features")
data = assembler.transform(ohe.transform(idx.transform(flights)))

train, test = data.randomSplit([0.8, 0.2], seed=42)
logreg = LogisticRegression(featuresCol="features", labelCol="late")
lr_model = logreg.fit(train)
pred = lr_model.transform(test)
print(f"AUC {BinaryClassificationEvaluator(labelCol='late').evaluate(pred):.3f}")
```

Notice the feature engineering: instead of `month` as a number (which a linear model would treat as "December is 12× January"), we use `peak_month`, a flag for the months we found delays concentrated in. `OneHotEncoder` (Chapter 3 explains it) turns carrier and origin indexes into dummy columns, which linear models need.

### 2.2 Precision, recall and the threshold

The default threshold is 0.5. Late flights are a minority, so a logistic model may rarely predict "late" at 0.5:

```python
def report(pred, label="late"):
    tp = pred.filter((F.col(label) == 1) & (F.col("prediction") == 1)).count()
    fp = pred.filter((F.col(label) == 0) & (F.col("prediction") == 1)).count()
    fn = pred.filter((F.col(label) == 1) & (F.col("prediction") == 0)).count()
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn)
    return precision, recall

for threshold in [0.5, 0.3, 0.2]:
    p, r = report(lr_model.setThreshold(threshold).transform(test))
    print(f"threshold {threshold}: precision {p:.3f}  recall {r:.3f}")
lr_model.setThreshold(0.5)
```

- **Precision**: of the flights flagged late, how many were.
- **Recall**: of the flights that were late, how many were flagged.

Lowering the threshold flags more flights: recall rises, precision falls (Course 1). The right threshold depends on the cost of each mistake — that's a business decision, not a modeling one.

### 2.3 Coefficients

```python
names = ["dep_hour", "peak_month", "distance"] + \
        [f"carrier={c}" for c in idx.labelsArray[0][:-1]] + [f"origin={o}" for o in idx.labelsArray[1][:-1]]
coefs = sorted(zip(names, lr_model.coefficients.toArray()), key=lambda x: -abs(x[1]))
for name, c in coefs[:8]:
    print(f"{name:>14}: {c:+.3f}")
```

The one-hot encoders drop the **last** category of each column by default (`dropLast=True`) to avoid redundant columns — so each dummy's coefficient is relative to that dropped category. Positive coefficients raise the log-odds of being late (Course 3).

### 2.4 Text classification: generating SMS data

Spark is often used for text at scale — logs, support tickets, messages. Generate a spam dataset:

```python
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
ham_templates = [
    "hey are we still on for {food} tonight", "running {mins} minutes late sorry", "can you pick up {item} on the way home",
    "call me when you get a chance", "thanks for {food} yesterday it was great", "meeting moved to {day} at {time}",
    "did you see the game last night", "happy birthday hope you have a great day", "ok see you at {time}",
    "can you send me the report before {day}", "i left my {item} at your place", "are you free on {day} for {food}",
]
spam_templates = [
    "congratulations you have won a {prize} call now to claim", "urgent your account has been suspended click {link} to verify",
    "free {prize} for the first 100 customers text WIN to {code}", "you have been selected for a cash prize of {money} reply YES",
    "limited offer get {prize} now at {link}", "final notice claim your {money} reward today call {code}",
    "win a {prize} this week just text {code} now", "your package is waiting confirm delivery at {link}",
]
fill = dict(food=["pizza", "dinner", "lunch", "tacos", "coffee"], mins=["5", "10", "15", "20"],
            item=["milk", "bread", "charger", "keys", "jacket"], day=["monday", "tuesday", "friday", "saturday"],
            time=["7", "8 30", "noon", "6"], prize=["iphone", "gift card", "holiday", "laptop", "voucher"],
            link=["bit.ly/x7f", "tinyurl.com/claim", "secure-verify.net"], code=["80082", "61610", "87121"],
            money=["1000 dollars", "500 pounds", "2000 dollars"])

def make(template):
    words = template.format(**{k: rng.choice(v) for k, v in fill.items()})
    if rng.random() < 0.15:                                   # some overlap: casual words in spam, urgency in ham
        words += " " + rng.choice(["call me", "free tonight", "now please", "great news", "text me"])
    return words

n_spam = 900
rows = [(make(rng.choice(spam_templates)), 1) for _ in range(n_spam)] + \
       [(make(rng.choice(ham_templates)), 0) for _ in range(6000 - n_spam)]
pd.DataFrame(rows, columns=["text", "spam"]).sample(frac=1, random_state=1).to_csv("sms.csv", index=False)

sms = spark.read.csv("sms.csv", header=True, inferSchema=True)
sms.show(5, truncate=False)
sms.groupBy("spam").count().show()
```

15% spam, with some deliberately ambiguous phrases ("free tonight", "call me") in both classes, so the model has something to learn.

### 2.5 Tokenizing and removing stop words

```python
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF

sms = sms.withColumn("text", F.regexp_replace(F.lower("text"), r"[^a-z0-9 ]", " "))
words = Tokenizer(inputCol="text", outputCol="words").transform(sms)
clean = StopWordsRemover(inputCol="words", outputCol="terms").transform(words)
clean.select("words", "terms").show(3, truncate=False)
```

- The regular expression replaces punctuation with spaces, so "bit.ly/x7f" becomes separate tokens.
- `Tokenizer` lowercases and splits on whitespace; `StopWordsRemover` drops common words like "you", "the", "are" (Course 13).

### 2.6 TF-IDF features

```python
tf = HashingTF(inputCol="terms", outputCol="tf", numFeatures=1024).transform(clean)
idf_model = IDF(inputCol="tf", outputCol="features").fit(tf)
tfidf = idf_model.transform(tf)
tfidf.select("terms", "features").show(2, truncate=80)
```

- `HashingTF` turns each list of words into a vector of counts without building a vocabulary: each word is **hashed** to one of `numFeatures` positions (the "hashing trick"). That scales to any vocabulary size and needs no pass over the data, at the cost of occasional **collisions** (two words sharing a position) and losing the ability to map positions back to words. Use a power of 2; larger values mean fewer collisions.
- `IDF` (an estimator) down-weights words that appear in many messages — TF-IDF from Course 15.
- `CountVectorizer` is the alternative: it builds a real vocabulary (so you can inspect words) at the cost of a pass over the data.

### 2.7 Train the spam classifier

```python
strain, stest = tfidf.randomSplit([0.8, 0.2], seed=42)
spam_model = LogisticRegression(featuresCol="features", labelCol="spam", regParam=0.01).fit(strain)
spred = spam_model.transform(stest)
print(f"AUC {BinaryClassificationEvaluator(labelCol='spam').evaluate(spred):.4f}")
spred.groupBy("spam", "prediction").count().orderBy("spam", "prediction").show()
```

Spam is easy to spot in this data — it uses a distinct vocabulary — so the model is close to perfect. Real spam filters face an adversary who changes wording to dodge the filter, which is why they're retrained constantly.

### Chapter 2 exercises

**Exercise 2.1 — Pick a threshold by cost.** Suppose a false alarm (flagging an on-time flight) costs \$100 of wasted staff time and a missed late flight costs \$400. Try thresholds from 0.10 to 0.50 in steps of 0.05 on the flight logistic model and find the threshold with the lowest total cost on the test set.

> Hint: reuse the counts from `report`, but return false positives and false negatives as counts.

**Exercise 2.2 — Inspect the spam model with CountVectorizer.** Replace `HashingTF` with `CountVectorizer(vocabSize=500)`, retrain, and print the 10 words with the largest positive coefficients (most "spammy") and the 10 most negative.

```python
from pyspark.ml.feature import CountVectorizer
cv_model = CountVectorizer(inputCol="terms", outputCol="tf", vocabSize=500).fit(clean)
# TODO: IDF, train LogisticRegression, then pair cv_model.vocabulary with the coefficients
```

**Exercise 2.3 — Hash collisions.** Count the number of distinct terms in the SMS data. Then train the spam model with `numFeatures` of 16, 64, 256 and 1024. How does AUC change, and why?

### Chapter 2 quiz

1. Why use `peak_month` instead of `month` in the logistic model?
2. What happens to precision and recall when you lower the threshold?
3. What does `HashingTF` do, and what's its downside?
4. Is `IDF` a transformer or an estimator? Why?
5. Why does `OneHotEncoder` drop the last category?

### Chapter 2 solutions

**Exercise 2.1**

```python
def costs(pred, label="late"):
    fp = pred.filter((F.col(label) == 0) & (F.col("prediction") == 1)).count()
    fn = pred.filter((F.col(label) == 1) & (F.col("prediction") == 0)).count()
    return 100 * fp + 400 * fn

test.cache()
results = []
for t in np.arange(0.10, 0.51, 0.05):
    cost = costs(lr_model.setThreshold(float(t)).transform(test))
    results.append((round(float(t), 2), cost))
    print(f"threshold {t:.2f}: total cost ${cost:,}")
print("best:", min(results, key=lambda r: r[1]))
lr_model.setThreshold(0.5)
```

*Why:* with misses four times as costly as false alarms, the best threshold is well below 0.5 — in theory near 100 / (100 + 400) = 0.2 for a well-calibrated model, and the search lands close to that. Caching `test` avoids recomputing the feature pipeline for every threshold.

**Exercise 2.2**

```python
from pyspark.ml.feature import CountVectorizer
cv_model = CountVectorizer(inputCol="terms", outputCol="tf", vocabSize=500).fit(clean)
cv_data = IDF(inputCol="tf", outputCol="features").fit(cv_model.transform(clean)).transform(cv_model.transform(clean))
ctrain, ctest = cv_data.randomSplit([0.8, 0.2], seed=42)
cv_lr = LogisticRegression(featuresCol="features", labelCol="spam", regParam=0.01).fit(ctrain)
pairs = sorted(zip(cv_model.vocabulary, cv_lr.coefficients.toArray()), key=lambda x: x[1])
print("most spammy:", [w for w, _ in pairs[-10:][::-1]])
print("most hammy: ", [w for w, _ in pairs[:10]])
print(f"AUC {BinaryClassificationEvaluator(labelCol='spam').evaluate(cv_lr.transform(ctest)):.4f}")
```

*Why:* with a real vocabulary, each coefficient belongs to a word you can read. Words from the spam templates (won, congratulations, win, claim, and prize words such as voucher and iphone) push toward spam — "week" too, from "win a prize this week"; everyday words (see, report, send, chance…) push away. That's the interpretability `HashingTF` gives up.

**Exercise 2.3**

```python
n_terms = clean.select(F.explode("terms").alias("t")).distinct().count()
print("distinct terms:", n_terms)
for n in [16, 64, 256, 1024]:
    t = HashingTF(inputCol="terms", outputCol="tf", numFeatures=n).transform(clean)
    d = IDF(inputCol="tf", outputCol="features").fit(t).transform(t)
    a, b = d.randomSplit([0.8, 0.2], seed=42)
    m = LogisticRegression(featuresCol="features", labelCol="spam", regParam=0.01).fit(a)
    print(f"numFeatures {n:>4}: AUC {BinaryClassificationEvaluator(labelCol='spam').evaluate(m.transform(b)):.4f}")
```

*Why:* there are about 107 distinct terms, so 16 positions force many words to share a position — yet AUC barely moves (0.9999 vs 1.0). Spam here is so distinctive that even a scrambled set of word buckets separates it: each spam message has several spam words, and most buckets still lean one way. Collisions bite when the signal is subtle — a few rare words deciding the class — and when vocabularies run to hundreds of thousands of words. For real text, values like 2^18 are common. The lesson: measure the effect of a setting instead of assuming it.

**Quiz answers**

1. A linear model would treat month as a number with a straight-line effect; the delay pattern is "high in a few months", which a flag captures.
2. Recall rises and precision falls.
3. It maps each word to a vector position with a hash function — no vocabulary needed, so it scales — but different words can collide and positions can't be mapped back to words.
4. An estimator: it must learn each term's document frequency from the data before it can transform.
5. With all dummies present, they always sum to 1, which duplicates the intercept; dropping one removes that redundancy.

---

# Chapter 3 — Regression

### 3.1 One-hot encoding

```python
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, Bucketizer
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

spark = (SparkSession.builder.master("local[*]").appName("ml-regression")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

flights = (spark.read.parquet("flights.parquet")
           .filter(F.col("cancelled") == 0)
           .withColumn("month", F.month("flight_date")))

idx = StringIndexer(inputCol="origin", outputCol="origin_idx").fit(flights)
indexed = idx.transform(flights)
ohe = OneHotEncoder(inputCol="origin_idx", outputCol="origin_ohe").fit(indexed)
encoded = ohe.transform(indexed)
encoded.select("origin", "origin_idx", "origin_ohe").distinct().orderBy("origin_idx").show(4, truncate=False)
```

`OneHotEncoder` output is a **sparse vector**: `(11, [0], [1.0])` means "11 positions, position 0 is 1, the rest 0". Twelve airports give 11 positions because the last is dropped.

### 3.2 Linear regression: predicting air time

Air time depends on distance — and the data was generated as roughly `distance / 8 + 20` minutes plus noise. Can linear regression recover that?

```python
data = VectorAssembler(inputCols=["distance"], outputCol="features").transform(encoded)
train, test = data.randomSplit([0.8, 0.2], seed=42)

lin = LinearRegression(featuresCol="features", labelCol="air_time").fit(train)
print(f"intercept {lin.intercept:.2f}   minutes per mile {lin.coefficients[0]:.4f}  (true: 20 and 0.125)")

pred = lin.transform(test)
rmse = RegressionEvaluator(labelCol="air_time", metricName="rmse").evaluate(pred)
r2 = RegressionEvaluator(labelCol="air_time", metricName="r2").evaluate(pred)
print(f"test RMSE {rmse:.2f} minutes   R² {r2:.3f}")
```

- The intercept is the fixed time (taxi, climb, descent); the coefficient is minutes per mile — about 8 miles a minute, 480 mph cruising speed.
- The model recovers the truth almost exactly (intercept about 20.0, 0.1250 minutes per mile), with RMSE about 7.98 and R² about 0.99. RMSE equal to the noise level built into the data (8 minutes) means the model has found all the pattern there is; nothing else can do better.

### 3.3 Adding categorical features

```python
data2 = VectorAssembler(inputCols=["distance", "origin_ohe"], outputCol="features").transform(encoded)
train2, test2 = data2.randomSplit([0.8, 0.2], seed=42)
lin2 = LinearRegression(featuresCol="features", labelCol="air_time").fit(train2)
rmse2 = RegressionEvaluator(labelCol="air_time", metricName="rmse").evaluate(lin2.transform(test2))
print(f"RMSE with origin dummies: {rmse2:.2f}")
print("origin coefficients:", [round(float(c), 2) for c in lin2.coefficients.toArray()[1:]])
```

Origin doesn't affect air time in the simulation, so its coefficients are small (all within a quarter of a minute) and RMSE stays at 7.98. In real data, airport-specific taxi times would show up here.

### 3.4 Bucketizing

`Bucketizer` turns a continuous column into bins — useful when the effect isn't a straight line:

```python
buckets = Bucketizer(splits=[0, 9, 13, 17, 21, 24], inputCol="dep_hour", outputCol="hour_bucket")
bucketed = buckets.transform(flights)
bucketed.groupBy("hour_bucket").agg(F.round(F.avg("dep_delay"), 1).alias("avg_delay"), F.count("*").alias("n")) \
    .orderBy("hour_bucket").show()
```

`splits` are the bin edges: [0, 9) is bucket 0 (early morning), [9, 13) bucket 1, and so on. A bucket index is categorical, so one-hot encode it before a linear model — then each time of day gets its own coefficient, with no assumption that the effect grows evenly by hour.

### 3.5 Regularization

Regularization (Courses 1 and 3) shrinks coefficients to fight overfitting. In Spark, `regParam` is the strength and `elasticNetParam` mixes the two penalties:

| `elasticNetParam` | Penalty |
|---|---|
| 0 | Ridge (L2): shrinks all coefficients |
| 1 | Lasso (L1): shrinks, and sets some exactly to zero |
| between | Elastic net: a blend |

Predict departure delay from many features — some useful, some noise:

```python
dhour = OneHotEncoder(inputCol="hour_bucket", outputCol="hour_ohe").fit(bucketed).transform(bucketed)
cidx = StringIndexer(inputCols=["carrier", "origin", "dest"], outputCols=["c_idx", "o_idx", "d_idx"]).fit(dhour).transform(dhour)
cohe = OneHotEncoder(inputCols=["c_idx", "o_idx", "d_idx"], outputCols=["c_ohe", "o_ohe", "d_ohe"]).fit(cidx).transform(cidx)
cohe = cohe.withColumn("peak_month", F.col("month").isin(6, 7, 12).cast("int")) \
           .withColumn("month_ohe_src", F.col("month").cast("double"))
mohe = OneHotEncoder(inputCol="month_ohe_src", outputCol="month_ohe").fit(cohe).transform(cohe)

delay_data = VectorAssembler(inputCols=["hour_ohe", "month_ohe", "c_ohe", "o_ohe", "d_ohe", "distance"],
                             outputCol="features").transform(mohe)
dtrain, dtest = delay_data.randomSplit([0.8, 0.2], seed=42)

for name, reg, mix in [("none", 0.0, 0.0), ("ridge", 0.5, 0.0), ("lasso", 0.1, 1.0)]:
    m = LinearRegression(featuresCol="features", labelCol="dep_delay", regParam=reg, elasticNetParam=mix).fit(dtrain)
    coefs = m.coefficients.toArray()
    rmse = RegressionEvaluator(labelCol="dep_delay", metricName="rmse").evaluate(m.transform(dtest))
    print(f"{name:>5}: test RMSE {rmse:.3f}   coefficients {len(coefs)}, exactly zero {(coefs == 0).sum()}")
```

The lasso zeros out 26 of 44 coefficients — destination airports, distance and most origins and carriers, which played no part in generating departure delays — giving a much smaller model with about the same accuracy (RMSE 12.09 vs 12.05). With 200,000 rows and about 50 features, overfitting isn't a real risk, so regularization doesn't improve RMSE here; its value grows when features are many and rows are few.

### Chapter 3 exercises

**Exercise 3.1 — Residuals.** For the air-time model, compute residuals (`air_time - prediction`), convert a 2,000-row sample to pandas, and plot residuals against distance. Is there any pattern left?

**Exercise 3.2 — Which features survive?** For the lasso model, print the names of the features whose coefficients are non-zero. Build the names from the encoders' label lists.

```python
lasso = LinearRegression(featuresCol="features", labelCol="dep_delay", regParam=0.1, elasticNetParam=1.0).fit(dtrain)
# TODO: build a list of feature names in the same order as the VectorAssembler input,
#       then print the names with non-zero coefficients
```

> Hint: the hour and month encoders' categories are numbers (bucket and month indexes); the `StringIndexer` model's `labelsArray` gives the airline and airport names. Remember `dropLast`.

**Exercise 3.3 — The regularization path.** Train lasso models with `regParam` in [0.01, 0.05, 0.1, 0.3, 1, 3]. Plot the number of non-zero coefficients and test RMSE against `regParam`. At what point does the model start losing accuracy?

### Chapter 3 quiz

1. What does `(11, [0], [1.0])` mean?
2. Why did adding origin dummies not improve the air-time model?
3. What does `Bucketizer` do, and when is it useful?
4. What do `regParam` and `elasticNetParam` control?
5. Why didn't regularization improve test RMSE here?

### Chapter 3 solutions

**Exercise 3.1**

```python
import matplotlib.pyplot as plt

res = lin.transform(test).withColumn("residual", F.col("air_time") - F.col("prediction"))
sample = res.select("distance", "residual").sample(fraction=2000 / res.count(), seed=1).toPandas()
plt.scatter(sample["distance"], sample["residual"], s=4, alpha=0.4)
plt.axhline(0, color="black"); plt.xlabel("distance (miles)"); plt.ylabel("residual (minutes)")
plt.show()
print("residual std:", round(sample["residual"].std(), 2))
```

*Why:* the residuals form a flat band around zero with a spread of about 8 minutes at every distance — pure noise, no curve or funnel. That's what a correctly specified model looks like. `sample` keeps the plot small; never `toPandas()` the full test set at real scale.

**Exercise 3.2**

```python
lasso = LinearRegression(featuresCol="features", labelCol="dep_delay", regParam=0.1, elasticNetParam=1.0).fit(dtrain)
sidx = StringIndexer(inputCols=["carrier", "origin", "dest"], outputCols=["c_idx", "o_idx", "d_idx"]).fit(dhour)
carriers, origins, dests = sidx.labelsArray
months = sorted(r[0] for r in mohe.select("month").distinct().collect())
names = ([f"hour_bucket={b}" for b in range(4)] +                 # 5 buckets, last dropped
         [f"month={m}" for m in range(0, 12)] +                    # month values 1–12 → vector size 12, index 12 dropped
         [f"carrier={c}" for c in carriers[:-1]] + [f"origin={o}" for o in origins[:-1]] +
         [f"dest={d}" for d in dests[:-1]] + ["distance"])
coefs = lasso.coefficients.toArray()
assert len(names) == len(coefs), (len(names), len(coefs))
for name, c in zip(names, coefs):
    if c != 0:
        print(f"{name:>16}: {c:+.2f}")
```

*Why:* the vector lengths must match exactly — `OneHotEncoder` on a numeric column creates one position per value from 0 up to the maximum, then drops the last. Month values run 1–12, so positions 0–11 exist after dropping 12, and position 0 (month "0") never occurs, so its coefficient is zero. The survivors are exactly the effects built into the simulation: the hour buckets (early morning about 7 minutes less delay than the evening reference bucket), carrier B6 (about +4.7), origins ORD and JFK (about +3.6 each), and the months. December is the dropped reference, so the month coefficients read "compared with December": June and July about +1.8, every other month about −3.4 — the summer and December peaks. Destinations, distance and the other airports and carriers are zeroed out.

**Exercise 3.3**

```python
import numpy as np
regs = [0.01, 0.05, 0.1, 0.3, 1, 3]
nonzero, rmses = [], []
for r in regs:
    m = LinearRegression(featuresCol="features", labelCol="dep_delay", regParam=r, elasticNetParam=1.0).fit(dtrain)
    nonzero.append(int((m.coefficients.toArray() != 0).sum()))
    rmses.append(RegressionEvaluator(labelCol="dep_delay", metricName="rmse").evaluate(m.transform(dtest)))
    print(f"regParam {r:>5}: non-zero {nonzero[-1]:>2}   RMSE {rmses[-1]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(regs, nonzero, marker="o"); ax[0].set_xscale("log"); ax[0].set_title("non-zero coefficients")
ax[1].plot(regs, rmses, marker="o"); ax[1].set_xscale("log"); ax[1].set_title("test RMSE")
plt.show()
```

*Why:* as the penalty grows, more coefficients hit zero: 34 non-zero at 0.01, 18 at 0.1, 7 at 1, none at 3 (the model predicts the mean). RMSE barely moves up to about 0.1 (12.05 → 12.09) — the dropped features were noise — then rises once the penalty starts removing real effects (12.63 at 1). The best `regParam` is the largest one before RMSE climbs: the simplest model that's still as accurate.

**Quiz answers**

1. A sparse vector of length 11 with a 1.0 at position 0 and zeros elsewhere.
2. Origin had no effect on air time in the data, so its dummies carry no signal.
3. Bins a continuous column at given split points; useful when the effect isn't linear (time of day, age bands).
4. `regParam` is the penalty strength; `elasticNetParam` mixes ridge (0) and lasso (1).
5. There are far more rows than features, so the unregularized model doesn't overfit; regularization mainly simplified the model.

---

# Chapter 4 — Ensembles and pipelines

### 4.1 Pipelines

So far each step was fitted by hand, and each one had to be applied to train and test separately — easy to get wrong. A **Pipeline** chains the steps; fitting it fits every stage in order on the training data, and the fitted `PipelineModel` applies them all to new data:

```python
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = (SparkSession.builder.master("local[*]").appName("ml-pipelines")
         .config("spark.sql.shuffle.partitions", "8").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

flights = (spark.read.parquet("flights.parquet")
           .filter(F.col("cancelled") == 0)
           .withColumn("month", F.month("flight_date"))
           .withColumn("peak_month", F.col("month").isin(6, 7, 12).cast("int"))
           .withColumn("late", (F.col("arr_delay") > 15).cast("int"))
           .select("month", "peak_month", "dep_hour", "carrier", "origin", "dest", "distance", "late"))
train, test = flights.randomSplit([0.8, 0.2], seed=42)
train.cache(); test.cache()

indexer = StringIndexer(inputCols=["carrier", "origin", "dest"], outputCols=["c_idx", "o_idx", "d_idx"],
                        handleInvalid="keep")
encoder = OneHotEncoder(inputCols=["c_idx", "o_idx", "d_idx"], outputCols=["c_ohe", "o_ohe", "d_ohe"],
                        handleInvalid="keep")
assembler = VectorAssembler(inputCols=["dep_hour", "peak_month", "distance", "c_ohe", "o_ohe", "d_ohe"],
                            outputCol="features")
logreg = LogisticRegression(featuresCol="features", labelCol="late")

pipeline = Pipeline(stages=[indexer, encoder, assembler, logreg])
pipe_model = pipeline.fit(train)                     # fits every stage on train only
evaluator = BinaryClassificationEvaluator(labelCol="late")
print(f"pipeline test AUC {evaluator.evaluate(pipe_model.transform(test)):.3f}")
```

- `handleInvalid="keep"` puts categories never seen in training (a new airport) into an extra "unknown" bucket instead of crashing — essential for a model that will meet new data.
- Fitting the whole pipeline on training data only means nothing about the test set leaks into the encoders — the same reason you use scikit-learn pipelines (Course 8).

### 4.2 Cross-validation and grid search

`ParamGridBuilder` defines the grid; `CrossValidator` runs k-fold cross-validation over it (Courses 11 and 12):

```python
grid = (ParamGridBuilder()
        .addGrid(logreg.regParam, [0.0, 0.01, 0.1])
        .addGrid(logreg.elasticNetParam, [0.0, 1.0])
        .build())
cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,
                    numFolds=3, parallelism=2, seed=42)
cv_model = cv.fit(train)

for params, score in zip(grid, cv_model.avgMetrics):
    print({p.name: v for p, v in params.items()}, f"CV AUC {score:.4f}")
best = cv_model.bestModel
print("best stage:", best.stages[-1], " test AUC", round(evaluator.evaluate(best.transform(test)), 4))
```

- 6 combinations × 3 folds = 18 fits, plus one final refit on all training data.
- `parallelism=2` trains two models at once.
- Passing the whole **pipeline** as the estimator means the encoders are refit inside each fold — no leakage.
- One combination scores exactly 0.5: lasso with `regParam=0.1` zeroes **every** coefficient for this classification problem, leaving a model that predicts the same probability for every flight. The rest tie at about 0.639 — with 160,000 rows and 36 features, regularization has little to do.
- `bestModel` is a `PipelineModel` refit on all training data with the best parameters. `TrainValidationSplit` is the cheaper alternative: one train/validation split instead of k folds.

### 4.3 Random forests

Random forests (Course 4) in Spark. Trees don't need one-hot encoding, so the pipeline uses indexes directly:

```python
tree_assembler = VectorAssembler(inputCols=["dep_hour", "month", "distance", "c_idx", "o_idx", "d_idx"],
                                 outputCol="features")
rf = RandomForestClassifier(featuresCol="features", labelCol="late", numTrees=50, maxDepth=6, seed=42)
rf_pipeline = Pipeline(stages=[indexer, tree_assembler, rf])
rf_model = rf_pipeline.fit(train)
print(f"random forest test AUC {evaluator.evaluate(rf_model.transform(test)):.4f}")

names = tree_assembler.getInputCols()
for name, imp in sorted(zip(names, rf_model.stages[-1].featureImportances.toArray()), key=lambda x: -x[1]):
    print(f"{name:>9}: {imp:.3f}")
```

Note that the forest uses raw `month`, not `peak_month` — trees find the summer/December pattern on their own by splitting, one advantage over linear models.

### 4.4 Gradient-boosted trees

```python
gbt = GBTClassifier(featuresCol="features", labelCol="late", maxIter=50, maxDepth=4, stepSize=0.1, seed=42)
gbt_model = Pipeline(stages=[indexer, tree_assembler, gbt]).fit(train)
print(f"GBT test AUC {evaluator.evaluate(gbt_model.transform(test)):.4f}")
```

`maxIter` is the number of trees and `stepSize` the learning rate (Course 5). Spark's GBT builds trees one after another, so it's slower than a random forest, which builds trees in parallel. For gradient boosting at scale, many teams use **XGBoost's Spark integration** (`xgboost.spark.SparkXGBClassifier`) or LightGBM's (SynapseML), which are faster and have more features than MLlib's GBT.

### 4.5 Saving and loading models

```python
best.write().overwrite().save("late_flight_model")
loaded = PipelineModel.load("late_flight_model")
new_flights = spark.createDataFrame(
    [(7, 1, 20, "B6", "JFK", "BOS", 187.0), (2, 0, 6, "AS", "SEA", "SFO", 679.0), (7, 1, 18, "AA", "ORD", "XYZ", 900.0)],
    ["month", "peak_month", "dep_hour", "carrier", "origin", "dest", "distance"])
loaded.transform(new_flights).select("carrier", "origin", "dest", "dep_hour", "probability", "prediction").show(truncate=False)
```

The saved pipeline contains every stage — indexers, encoder, assembler and model — so new raw data goes straight in. The third flight has an unknown destination, "XYZ", and still gets a prediction thanks to `handleInvalid="keep"`. The evening JetBlue flight out of JFK in July gets a late probability around 0.68, against about 0.13 for the early-morning Alaska flight in February.

### Chapter 4 exercises

**Exercise 4.1 — Tune the forest.** Cross-validate the random forest pipeline over `numTrees` [20, 50] and `maxDepth` [4, 8], with 3 folds. Report each combination's CV AUC and the best model's test AUC. Time the run.

**Exercise 4.2 — Pipeline without handleInvalid.** Rebuild the indexer without `handleInvalid="keep"`, fit the pipeline, and transform the three new flights. What happens? Why is this a production bug waiting to happen?

**Exercise 4.3 — Model comparison table.** Put logistic regression (best CV model), random forest and GBT in one table with test AUC and training time. Which would you deploy, and why?

```python
import time
results = []
for name, pipe in [("logistic", ___), ("random forest", ___), ("GBT", ___)]:
    t0 = time.perf_counter()
    # TODO: fit on train, evaluate on test, record AUC and seconds
```

### Chapter 4 quiz

1. Why is fitting a whole Pipeline safer than fitting stages by hand?
2. What does `handleInvalid="keep"` do?
3. How many models does a 6-combination grid with 3-fold CV train?
4. Why did the random forest not need one-hot encoding or `peak_month`?
5. What does a saved `PipelineModel` contain?

### Chapter 4 solutions

**Exercise 4.1**

```python
import time
rf_grid = (ParamGridBuilder().addGrid(rf.numTrees, [20, 50]).addGrid(rf.maxDepth, [4, 8]).build())
t0 = time.perf_counter()
rf_cv = CrossValidator(estimator=rf_pipeline, estimatorParamMaps=rf_grid, evaluator=evaluator,
                       numFolds=3, parallelism=2, seed=42).fit(train)
print(f"took {time.perf_counter() - t0:.0f}s")
for params, score in zip(rf_grid, rf_cv.avgMetrics):
    print({p.name: v for p, v in params.items()}, f"CV AUC {score:.4f}")
print(f"best test AUC {evaluator.evaluate(rf_cv.bestModel.transform(test)):.4f}")
```

*Why:* 4 combinations × 3 folds = 12 forests plus the refit. Deeper trees help a little because the delay effects interact (summer *and* evening); more trees mostly add stability. On a cluster, `parallelism` and more executors cut the wall-clock time; locally, two cores limit it.

**Exercise 4.2**

```python
strict = StringIndexer(inputCols=["carrier", "origin", "dest"], outputCols=["c_idx", "o_idx", "d_idx"])
strict_model = Pipeline(stages=[strict, tree_assembler, rf]).fit(train)
try:
    strict_model.transform(new_flights).show()
except Exception as e:
    reason = next((line for line in str(e).splitlines() if "Unseen label" in line), str(e).splitlines()[0])
    print("Failed:", reason.strip()[:160])
```

*Why:* the default `handleInvalid="error"` fails when it meets a label it didn't see in training. On Spark 4 the exception you catch only says a function inside `StringIndexerModel` failed (`FAILED_EXECUTE_UDF`); the root cause, `Unseen label: XYZ`, appears in the Spark log printed above it — read both when debugging. Because Spark is lazy, the error appears only when an action runs — possibly in a nightly scoring job, months after deployment, the first time a new airport or carrier shows up. `"keep"` (or `"skip"`, which drops those rows) makes the behavior explicit.

**Exercise 4.3**

```python
import time
results = []
for name, pipe in [("logistic", pipeline), ("random forest", rf_pipeline),
                   ("GBT", Pipeline(stages=[indexer, tree_assembler, gbt]))]:
    t0 = time.perf_counter()
    model = pipe.fit(train)
    secs = time.perf_counter() - t0
    results.append((name, round(evaluator.evaluate(model.transform(test)), 4), round(secs, 1)))
import pandas as pd
print(pd.DataFrame(results, columns=["model", "test AUC", "train seconds"]))
```

*Why:* on a laptop you'll see something like logistic 0.637 AUC in about 2 seconds, random forest 0.628 in about 6, GBT 0.639 in about 20. GBT wins by a hair; the random forest actually loses to logistic regression, because the logistic model got a hand-made `peak_month` feature and the delay effects here are mostly additive — exactly what a linear model captures. I'd deploy logistic regression: 0.002 AUC isn't worth ten times the training cost and a far harder model to explain. Delays are mostly noise here, so no model gets far — knowing when you've hit the ceiling is part of the skill.

**Quiz answers**

1. Every stage is fit on training data only and applied identically to new data, preventing leakage and mismatched preprocessing.
2. Puts unseen categories into an extra index instead of raising an error.
3. 18 (6 × 3), plus one final refit with the best parameters.
4. Trees split on raw values and indexes, and can isolate specific months by splitting, so they find the pattern themselves.
5. Every fitted stage — indexers, encoders, assembler and model — so raw data can be scored directly.

---

# Course project — Taxi Fares at Scale

### The brief

Build a model that predicts the fare of an NYC taxi trip at pickup time — the estimate shown to a rider before the trip — trained on millions of trips with Spark.

### Data

The cleaned NYC TLC yellow-taxi Parquet data from your Course 19 project, plus the taxi-zone lookup.

### Steps

1. **Repo and README** (`taxi-fare-spark-ml`): the question, what's known at pickup time, and the metric (RMSE in dollars, and the share of predictions within \$2).
2. **Target and features.** Target: `fare_amount`. Features known at pickup: pickup and dropoff zones, hour, weekday, month, passenger count, estimated trip distance. Exclude tips, tolls, total amount and actual duration — leakage!
3. **Split by time:** train on the earlier months, test on the last month (Course 11's time-based validation).
4. **Baseline:** the average fare per pickup-zone/dropoff-zone pair.
5. **Linear pipeline:** `StringIndexer` + `OneHotEncoder` for zones, `Bucketizer` for hours, `VectorAssembler`, `LinearRegression` with elastic net; tune with `CrossValidator` on a sample.
6. **Tree pipeline:** `RandomForestRegressor` and `GBTRegressor` with indexed zones (raise `maxBins` above the number of zones — about 265).
7. **Compare** RMSE, within-\$2 share and training time in one table; check residuals by borough and hour.
8. **Scale test:** train the best pipeline on 1, 3 and 6 months; plot training time and RMSE against data size. Does more data help?
9. **Save** the best `PipelineModel`; write a batch scoring script that reads a month of trips and writes predictions to Parquet.
10. **README:** results, the leakage you avoided, and how the scoring job would run on a schedule.

### What "done" looks like

| Area | Done when… |
|---|---|
| Leakage | Only pickup-time features; reasons written down |
| Validation | Time-based split; baseline beaten |
| Pipelines | Every model is a Pipeline; unseen zones handled |
| Comparison | Linear vs. forest vs. GBT with RMSE, within-\$2 and time |
| Scale | Data-size experiment with a chart |
| Deployment | Saved model + batch scoring script |

### Stretch goals

- Train with `xgboost.spark.SparkXGBRegressor` and compare with MLlib's GBT.
- Track runs with **MLflow** (parameters, metrics, the saved model) — Capstone 3 builds on this.
- Run the scoring job on AWS EMR Serverless or Glue on a monthly schedule, reading from and writing to S3.

---

# Cheat sheet

```python
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, Bucketizer
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, CountVectorizer, IDF
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, GBTClassifier
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.tuning import CrossValidator, TrainValidationSplit, ParamGridBuilder

StringIndexer(inputCols=[...], outputCols=[...], handleInvalid="keep")
OneHotEncoder(inputCols=[...], outputCols=[...])                 # drops last category by default
VectorAssembler(inputCols=[...], outputCol="features")
Bucketizer(splits=[0, 9, 13, 17, 21, 24], inputCol="h", outputCol="h_bucket")
train, test = df.randomSplit([0.8, 0.2], seed=42)
LinearRegression(labelCol="y", regParam=0.1, elasticNetParam=1.0)   # 0 ridge, 1 lasso
model.coefficients; model.intercept; model.featureImportances; lr_model.setThreshold(0.3)

pipe = Pipeline(stages=[indexer, encoder, assembler, estimator]); pm = pipe.fit(train); pm.transform(test)
grid = ParamGridBuilder().addGrid(est.regParam, [0.0, 0.1]).build()
cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=ev, numFolds=3, parallelism=2)
cvm = cv.fit(train); cvm.avgMetrics; cvm.bestModel
pm.write().overwrite().save(path); PipelineModel.load(path)
```

| Situation | Reach for |
|---|---|
| Categorical for trees | `StringIndexer` (raise `maxBins` for many categories) |
| Categorical for linear models | `StringIndexer` + `OneHotEncoder` |
| Non-linear numeric effect in a linear model | `Bucketizer` + one-hot |
| Huge text vocabulary | `HashingTF` + `IDF` |
| Need to read the words | `CountVectorizer` + `IDF` |
| Many weak features | Lasso (`elasticNetParam=1`) |
| Tuning | `CrossValidator` over a Pipeline (or `TrainValidationSplit` for speed) |
| New categories at scoring time | `handleInvalid="keep"` |

# Glossary

- **Spark MLlib / `pyspark.ml`:** Spark's machine learning library / its DataFrame-based API.
- **Transformer / estimator:** has `transform` / has `fit`, returning a transformer.
- **Pipeline / PipelineModel:** a chain of stages / the fitted chain.
- **Feature vector:** one column holding all of a row's features; can be **dense** or **sparse**.
- **StringIndexer / OneHotEncoder:** categories → indexes / indexes → dummy vectors.
- **VectorAssembler:** combines columns into a feature vector.
- **Bucketizer:** bins a continuous column at given splits.
- **HashingTF / hashing trick:** counts words into a fixed number of positions via a hash function.
- **Hash collision:** two different words mapped to the same position.
- **IDF / TF-IDF:** inverse document frequency weighting / term frequency × IDF.
- **regParam / elasticNetParam:** regularization strength / the ridge–lasso mix.
- **CrossValidator / TrainValidationSplit / ParamGridBuilder:** k-fold tuning / single-split tuning / the parameter grid.
- **handleInvalid:** what to do with unseen or invalid values: `error`, `skip` or `keep`.

**Next:** Course 21 — Winning a Kaggle Competition in Python.
