# Course 19 — Introduction to PySpark

*Part 5: Big data and competitions · My version of DataCamp's "Introduction to PySpark"*

| | |
|---|---|
| Time | 6–8 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | pandas (Course 8) and basic SQL (`SELECT`, `WHERE`, `GROUP BY`, `JOIN`) |
| You'll use | PySpark 3.5+ (tested on 4.x), pandas, NumPy |
| You'll finish with | An analysis of multi-gigabyte NYC taxi data in its own Git repo |

---

## How to use this course

Same structure as before, with three chapters. Everything so far has used **pandas**, which keeps a whole table in one computer's memory. That works up to a few gigabytes. Beyond that — or when data arrives continuously from many sources — you need **distributed** processing: split the data across many machines (or many CPU cores) and process the pieces in parallel. **Apache Spark** is the most widely used engine for this, and **PySpark** is its Python interface.

For a platform engineer, Spark is also where data work meets infrastructure: it runs on clusters you'll be asked to provision (AWS EMR, Databricks, Glue, Kubernetes).

### Setup

```bash
pip install pyspark pandas numpy pyarrow
```

Spark runs on the Java virtual machine, so you also need **Java 17 or 21** installed (`java -version` to check; on a Mac, `brew install openjdk@21`; on Linux, your package manager's OpenJDK). Everything in this course runs in **local mode** — Spark uses your laptop's CPU cores as if they were a small cluster. The same code runs unchanged on a real cluster.

### Data

Chapter 1 generates two realistic files you'll use throughout:

- **`flights.csv`** — 200,000 domestic flights: date, carrier, origin, destination, departure delay, arrival delay, distance, air time, with some missing values (cancelled flights).
- **`airports.csv`** — airport codes, names, cities, states and time zones.

### Learning goals

By the end of this course you can:

- Explain how Spark distributes work, and what **lazy evaluation** means.
- Create a **SparkSession**, read CSV and Parquet files, and define **schemas**.
- Select, filter, create and rename columns; handle **missing values**; **aggregate** and **join**.
- Write **UDFs** and faster **pandas UDFs**.
- Query DataFrames with **Spark SQL**, use **window functions**, and work with **RDDs**.
- Speed jobs up with **caching**, **broadcast joins**, partitioning, and reading **execution plans**.

---

# Chapter 1 — Introduction to Apache Spark and PySpark

### 1.1 Distributed computing in one paragraph

Spark splits a dataset into **partitions** — chunks that can be processed independently. A **driver** program (your Python session) plans the work; **executors** (worker processes on cluster machines, or CPU cores in local mode) each process some partitions in parallel. Results are combined at the end. Operations that need data from many partitions — grouping, joining, sorting — require a **shuffle**: moving rows between executors over the network. Shuffles are the expensive part of most Spark jobs.

### 1.2 Generate the course data

Run this once. It writes the two CSV files used in all three chapters:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
airports = pd.DataFrame({
    "code": ["ATL", "DFW", "DEN", "ORD", "LAX", "JFK", "SEA", "SFO", "MIA", "BOS", "PHX", "IAH"],
    "name": ["Hartsfield-Jackson", "Dallas/Fort Worth", "Denver", "O'Hare", "Los Angeles", "John F. Kennedy",
             "Seattle-Tacoma", "San Francisco", "Miami", "Logan", "Phoenix Sky Harbor", "George Bush"],
    "city": ["Atlanta", "Dallas", "Denver", "Chicago", "Los Angeles", "New York", "Seattle", "San Francisco",
             "Miami", "Boston", "Phoenix", "Houston"],
    "state": ["GA", "TX", "CO", "IL", "CA", "NY", "WA", "CA", "FL", "MA", "AZ", "TX"],
    "tz": ["America/New_York", "America/Chicago", "America/Denver", "America/Chicago", "America/Los_Angeles",
           "America/New_York", "America/Los_Angeles", "America/Los_Angeles", "America/New_York",
           "America/New_York", "America/Phoenix", "America/Chicago"],
})
coords = {"ATL": (33.6, -84.4), "DFW": (32.9, -97.0), "DEN": (39.9, -104.7), "ORD": (42.0, -87.9),
          "LAX": (33.9, -118.4), "JFK": (40.6, -73.8), "SEA": (47.4, -122.3), "SFO": (37.6, -122.4),
          "MIA": (25.8, -80.3), "BOS": (42.4, -71.0), "PHX": (33.4, -112.0), "IAH": (30.0, -95.3)}

def miles(a, b):
    (la1, lo1), (la2, lo2) = np.radians(coords[a]), np.radians(coords[b])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(h))

n = 200_000
codes = airports["code"].to_numpy()
origin = rng.choice(codes, n)
dest = np.array([rng.choice(codes[codes != o]) for o in origin])
carrier = rng.choice(["AA", "DL", "UA", "WN", "B6", "AS"], n, p=[0.22, 0.22, 0.2, 0.2, 0.08, 0.08])
date = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
dep_hour = rng.integers(5, 23, n)
distance = np.array([miles(o, d) for o, d in zip(origin, dest)]).round()
air_time = (distance / 8 + 20 + rng.normal(0, 8, n)).round()
base_delay = rng.exponential(12, n) - 6 + 0.9 * (dep_hour - 12).clip(0) + np.where(date.month.isin([6, 7, 12]), 6, 0)
base_delay += np.where(carrier == "B6", 5, 0) + np.where(np.isin(origin, ["ORD", "JFK"]), 4, 0)
dep_delay = base_delay.round()
arr_delay = (dep_delay + rng.normal(-3, 7, n)).round()
cancelled = rng.random(n) < 0.015
flights = pd.DataFrame({
    "flight_date": date.strftime("%Y-%m-%d"), "carrier": carrier, "flight_num": rng.integers(100, 3000, n),
    "origin": origin, "dest": dest, "dep_hour": dep_hour,
    "dep_delay": np.where(cancelled, np.nan, dep_delay), "arr_delay": np.where(cancelled, np.nan, arr_delay),
    "air_time": np.where(cancelled, np.nan, air_time), "distance": distance, "cancelled": cancelled.astype(int),
})
flights.to_csv("flights.csv", index=False)
airports.to_csv("airports.csv", index=False)
print(flights.shape, flights.head(3))
```

The delays are simulated with realistic patterns — later flights in the day, summer and December, some carriers and congested hubs are delayed more — so your analysis has something real to find. The CSV is about 11 MB: small enough for a laptop, large enough to feel the difference between Spark and plain Python loops. The project uses gigabytes of real data.

### 1.3 The SparkSession

Every PySpark program starts by creating a **SparkSession**, the entry point to Spark:

```python
from pyspark.sql import SparkSession

spark = (SparkSession.builder
         .master("local[*]")                          # use all local CPU cores
         .appName("intro-pyspark")
         .config("spark.sql.shuffle.partitions", "8")  # small data: fewer shuffle partitions
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
print(spark.version)
```

- `master("local[*]")` runs Spark on your machine with one worker thread per core. On a cluster, this is set by the platform (EMR, Databricks…) instead.
- `getOrCreate()` reuses a session if one exists — safe to run twice in a notebook.
- `spark.sql.shuffle.partitions` defaults to 200, which is right for big clusters but wasteful for small local data.
- `setLogLevel("ERROR")` hides Spark's very chatty informational messages.

While a session is running, the **Spark UI** at http://localhost:4040 shows every job, stage and task — the main tool for understanding performance.

### 1.4 Reading data and DataFrames

A Spark **DataFrame** is like a pandas DataFrame — named, typed columns — but split into partitions and processed in parallel.

```python
flights = spark.read.csv("flights.csv", header=True, inferSchema=True)
flights.printSchema()
flights.show(5)
print("Rows:", flights.count(), " Partitions:", flights.rdd.getNumPartitions())
```

- `header=True` uses the first line as column names; `inferSchema=True` scans the data to guess types (otherwise every column is a string).
- `show(5)` prints the first 5 rows; `printSchema()` prints column names and types.

### 1.5 Lazy evaluation

Spark operations come in two kinds:

- **Transformations** (`select`, `filter`, `withColumn`, `groupBy`, `join`…) describe what to do and return a new DataFrame — **instantly, without processing any data**.
- **Actions** (`show`, `count`, `collect`, `write`, `toPandas`…) actually run the computation.

```python
import time
t0 = time.perf_counter()
late = flights.filter(flights.dep_delay > 60).select("carrier", "origin", "dep_delay")
print(f"Transformation took {time.perf_counter() - t0:.4f}s — nothing ran yet")

t0 = time.perf_counter()
print("Late flights:", late.count())
print(f"Action took {time.perf_counter() - t0:.2f}s")
```

Being lazy lets Spark see the whole chain before running it, so it can **optimize** — for example, reading only the columns you need, or filtering early. Chapter 3 shows those optimized plans.

### 1.6 Basic operations

```python
from pyspark.sql import functions as F

(flights
 .select("flight_date", "carrier", "origin", "dest", "dep_delay")
 .filter((F.col("origin") == "ORD") & (F.col("dep_delay") > 30))
 .orderBy(F.col("dep_delay").desc())
 .show(5))
```

- `F.col("name")` refers to a column; `&` (and), `|` (or), `~` (not) combine conditions — with parentheses around each.
- `pyspark.sql.functions`, imported as `F`, holds hundreds of functions: math, strings, dates, aggregation.

### 1.7 Aggregation

```python
(flights
 .groupBy("carrier")
 .agg(F.count("*").alias("flights"),
      F.round(F.avg("dep_delay"), 1).alias("avg_dep_delay"),
      F.round(F.expr("percentile_approx(dep_delay, 0.9)"), 1).alias("p90_delay"),
      F.round(F.avg("cancelled") * 100, 2).alias("pct_cancelled"))
 .orderBy("avg_dep_delay", ascending=False)
 .show())
```

- `alias` names the result column.
- `F.expr` lets you write any SQL expression; `percentile_approx` computes an approximate percentile — exact percentiles need sorting everything, which is expensive at scale.
- Averages ignore missing values (cancelled flights have no delay).

### 1.8 Schemas

`inferSchema=True` reads the data twice and guesses. For production jobs, **define the schema** explicitly: faster, and it catches bad data instead of silently changing types.

```python
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

schema = StructType([
    StructField("flight_date", StringType(), True),
    StructField("carrier", StringType(), True),
    StructField("flight_num", IntegerType(), True),
    StructField("origin", StringType(), True),
    StructField("dest", StringType(), True),
    StructField("dep_hour", IntegerType(), True),
    StructField("dep_delay", DoubleType(), True),
    StructField("arr_delay", DoubleType(), True),
    StructField("air_time", DoubleType(), True),
    StructField("distance", DoubleType(), True),
    StructField("cancelled", IntegerType(), True),
])
flights = spark.read.csv("flights.csv", header=True, schema=schema)
flights = flights.withColumn("flight_date", F.to_date("flight_date"))
flights.printSchema()
```

The third argument of `StructField` says whether the column may contain nulls. `F.to_date` converts the text date into a real date type.

### 1.9 DataFrames vs. RDDs

Underneath every DataFrame is an **RDD** (resilient distributed dataset): Spark's original, lower-level collection of Python objects. RDDs give full control but no automatic optimization; DataFrames know their columns and types, so Spark's optimizer can plan efficient execution. **Use DataFrames** unless you need something they can't express (Chapter 3 shows RDD basics).

### 1.10 Writing results: Parquet

CSV is slow to read and loses types. **Parquet** is a compressed, **columnar** file format: Spark can read only the columns a query needs, and types are stored with the data. It's the standard format for analytics data on S3 and data lakes.

```python
flights.write.mode("overwrite").parquet("flights.parquet")
pq = spark.read.parquet("flights.parquet")
pq.printSchema()
```

`mode("overwrite")` replaces any existing output. Spark writes a **folder** of part files (one per partition), not a single file — that's how parallel writing works.

### Chapter 1 exercises

**Exercise 1.1 — Busiest routes.** Find the 10 busiest routes (origin → destination pairs) by number of flights, with their average arrival delay. Show the result.

**Exercise 1.2 — Delays by hour.** Compute the average departure delay and the share of flights delayed more than 15 minutes for each departure hour. Convert the result to pandas with `toPandas()` and plot it.

```python
by_hour = (flights
           .groupBy("dep_hour")
           .agg(___)          # TODO: average delay and share delayed > 15 minutes
           .orderBy("dep_hour"))
```

> Hint: the share delayed is `F.avg((F.col("dep_delay") > 15).cast("int"))`. Only call `toPandas()` on **small** results — it pulls everything onto the driver.

**Exercise 1.3 — CSV vs. Parquet.** Time reading the data and computing the average distance per carrier from (a) the CSV with `inferSchema=True`, (b) the CSV with the explicit schema, (c) the Parquet folder. Compare the sizes on disk of the CSV file and the Parquet folder.

### Chapter 1 quiz

1. What's a partition, and what's a shuffle?
2. What does `getOrCreate()` do?
3. What's the difference between a transformation and an action? Give two examples of each.
4. Why define a schema instead of using `inferSchema`?
5. Why is Parquet usually better than CSV for analytics?

### Chapter 1 solutions

**Exercise 1.1**

```python
(flights.groupBy("origin", "dest")
 .agg(F.count("*").alias("flights"), F.round(F.avg("arr_delay"), 1).alias("avg_arr_delay"))
 .orderBy(F.desc("flights"))
 .show(10))
```

*Why:* grouping by two columns gives one row per route. `F.desc("flights")` sorts largest first. In this generated data the routes are spread evenly; in real data a few hub-to-hub routes dominate.

**Exercise 1.2**

```python
import matplotlib.pyplot as plt

by_hour = (flights
           .groupBy("dep_hour")
           .agg(F.round(F.avg("dep_delay"), 1).alias("avg_delay"),
                F.round(F.avg((F.col("dep_delay") > 15).cast("int")), 3).alias("share_late"))
           .orderBy("dep_hour"))
pdf = by_hour.toPandas()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].bar(pdf["dep_hour"], pdf["avg_delay"]); ax[0].set_title("average departure delay (min)")
ax[1].bar(pdf["dep_hour"], pdf["share_late"]); ax[1].set_title("share delayed > 15 min")
plt.show()
```

*Why:* casting a True/False condition to an integer and averaging gives the share of rows where it's true. Delays build up through the day as earlier delays cascade — visible in both charts. The aggregated table has 18 rows, so `toPandas()` is safe; never call it on the raw 200,000 (or 200 million) rows.

**Exercise 1.3**

```python
import os, time

def timed(label, make_df):
    t0 = time.perf_counter()
    make_df().groupBy("carrier").agg(F.avg("distance")).collect()
    print(f"{label:>22}: {time.perf_counter() - t0:.2f}s")

timed("CSV, inferSchema", lambda: spark.read.csv("flights.csv", header=True, inferSchema=True))
timed("CSV, explicit schema", lambda: spark.read.csv("flights.csv", header=True, schema=schema))
timed("Parquet", lambda: spark.read.parquet("flights.parquet"))

csv_mb = os.path.getsize("flights.csv") / 1e6
pq_mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk("flights.parquet") for f in fs) / 1e6
print(f"CSV {csv_mb:.1f} MB vs Parquet {pq_mb:.1f} MB")
```

*Why:* inferring the schema needs an extra pass over the data, so it's slowest (about 1s vs 0.4s here). Parquet is about a sixth of the CSV's size (roughly 2 MB vs 11 MB). At this tiny size it reads about as fast as the CSV with an explicit schema (both well under a second); as files grow it pulls ahead, because Spark reads only the two columns the query uses. At gigabyte scale these differences become minutes and real money on a cloud bill.

**Quiz answers**

1. A partition is a chunk of the data processed independently; a shuffle moves rows between executors so related rows end up together (for grouping, joining, sorting).
2. Returns the existing SparkSession or creates one if none exists.
3. Transformations describe a new DataFrame without running anything (`filter`, `select`, `groupBy`, `join`); actions run the computation (`count`, `show`, `collect`, `write`).
4. It's faster (no extra pass), guarantees the right types, and catches malformed data instead of silently changing a column's type.
5. It's compressed, stores types, and is columnar — queries read only the columns they need.

---

# Chapter 2 — PySpark in Python

### 2.1 Handling missing data

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.master("local[*]").appName("pyspark-python") \
    .config("spark.sql.shuffle.partitions", "8").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

flights = spark.read.parquet("flights.parquet")
airports = spark.read.csv("airports.csv", header=True, inferSchema=True)

missing = flights.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in flights.columns])
missing.show()
```

The list comprehension builds one "count of nulls" expression per column, all computed in a single pass.

Options mirror pandas (Course 10):

```python
completed = flights.dropna(subset=["dep_delay", "arr_delay"])        # drop cancelled flights for delay analysis
print("Rows after dropna:", completed.count())

filled = flights.fillna({"dep_delay": 0, "arr_delay": 0})             # or fill with chosen values
flights.filter(F.col("cancelled") == 1).select("dep_delay").distinct().show()   # only null
```

Here the missing delays aren't random: they're exactly the cancelled flights. Filling them with 0 would quietly turn cancellations into on-time flights — a classic analysis error. Decide based on **why** the values are missing.

### 2.2 Creating and renaming columns

```python
flights2 = (flights
            .withColumn("speed_mph", F.round(F.col("distance") / (F.col("air_time") / 60), 1))
            .withColumn("month", F.month("flight_date"))
            .withColumn("weekday", F.date_format("flight_date", "E"))
            .withColumn("is_late", (F.col("arr_delay") > 15).cast("int"))
            .withColumn("delay_band",
                        F.when(F.col("dep_delay").isNull(), "cancelled")
                         .when(F.col("dep_delay") <= 0, "early/on time")
                         .when(F.col("dep_delay") <= 30, "minor")
                         .otherwise("major"))
            .withColumnRenamed("dep_hour", "departure_hour"))
flights2.select("flight_date", "weekday", "distance", "air_time", "speed_mph", "delay_band").show(5)
flights2.groupBy("delay_band").count().orderBy("count", ascending=False).show()
```

- `withColumn` adds or replaces one column; chains read top to bottom like pandas method chaining (Course 10).
- `F.when(...).when(...).otherwise(...)` is Spark's if/elif/else, evaluated in order.
- DataFrames are **immutable**: every operation returns a new DataFrame, and the original is unchanged.

### 2.3 Joins

Add airport details to each flight:

```python
origin_info = airports.select(F.col("code").alias("origin"), F.col("city").alias("origin_city"),
                              F.col("state").alias("origin_state"))
dest_info = airports.select(F.col("code").alias("dest"), F.col("city").alias("dest_city"),
                            F.col("state").alias("dest_state"))

enriched = flights2.join(origin_info, on="origin", how="left").join(dest_info, on="dest", how="left")
enriched.select("origin", "origin_city", "dest", "dest_city", "arr_delay").show(5)
```

- Renaming columns before joining avoids two columns both called `city`.
- `how` can be `"inner"` (only matching rows), `"left"` (keep all flights), `"right"`, `"outer"`, `"left_anti"` (rows with **no** match — great for finding data problems), and more.

```python
missing_airports = flights.join(airports.withColumnRenamed("code", "origin"), on="origin", how="left_anti")
print("Flights from unknown airports:", missing_airports.count())
```

Joins usually shuffle **both** tables so matching keys meet on the same executor. When one table is small (like airports), Spark can skip that — Chapter 3, broadcast joins.

### 2.4 UDFs

Sometimes there's no built-in function for what you need. A **user-defined function (UDF)** wraps ordinary Python:

```python
from pyspark.sql.types import StringType

def distance_class(miles):
    if miles is None:
        return None
    return "short" if miles < 600 else "medium" if miles < 1500 else "long"

distance_class_udf = F.udf(distance_class, StringType())
enriched.withColumn("haul", distance_class_udf("distance")).groupBy("haul").count().show()
```

- You must declare the return type.
- Handle `None` — Spark passes nulls through to your function.

**The catch:** a plain UDF ships every row from the Java side of Spark to a Python process and back, one at a time. It's often 10–100× slower than built-in functions, and Spark's optimizer can't see inside it. Always check whether `F.when`, `F.expr` or another built-in can do the job first — here `F.when` could.

### 2.5 Pandas UDFs

A **pandas UDF** (also called a vectorized UDF) receives **whole batches** of rows as pandas Series, transferred efficiently with Apache Arrow. Much faster than a plain UDF, and you write normal pandas code:

```python
import pandas as pd
from pyspark.sql.functions import pandas_udf

@pandas_udf("double")
def delay_zscore(delays: pd.Series) -> pd.Series:
    return (delays - 10.0) / 20.0          # e.g. standardize with known constants

enriched.select("dep_delay", delay_zscore("dep_delay").alias("delay_z")).show(5)
```

The type hint `pd.Series -> pd.Series` tells Spark how to call it; `"double"` is the return type. Pandas UDFs are the right tool when you need Python libraries (NumPy, SciPy, a trained scikit-learn model) inside a Spark job — for example, scoring millions of rows with a model you trained in an earlier course.

Compare the speed of all three approaches:

```python
import time
for name, expr in [
    ("built-in", F.when(F.col("distance") < 600, "short").when(F.col("distance") < 1500, "medium").otherwise("long")),
    ("Python UDF", distance_class_udf("distance")),
]:
    t0 = time.perf_counter()
    enriched.withColumn("haul", expr).groupBy("haul").count().collect()
    print(f"{name:>11}: {time.perf_counter() - t0:.2f}s")
```

Even on this small data the Python UDF takes about twice as long (roughly 1.0s vs 0.5s); the gap grows with data size and with the number of columns passed to the UDF.

### Chapter 2 exercises

**Exercise 2.1 — Delay by state pair.** Using `enriched`, find the five origin-state → destination-state pairs with the highest average arrival delay (with at least 1,000 flights each).

> Hint: aggregate, then `filter(F.col("flights") >= 1000)` on the result.

**Exercise 2.2 — Find data problems with joins.** Add a few bad rows with `flights.union(...)` — flights from an airport code `"XXX"` — and use a `left_anti` join to find them. Then use an `inner` join and show that the bad rows silently disappear. Why is that dangerous?

```python
import datetime
bad = spark.createDataFrame(
    [(datetime.date(2025, 3, 1), "AA", 1, "XXX", "DFW", 10, 5.0, 3.0, 100.0, 500.0, 0)],
    schema=flights.schema,      # reuse the real table's column names and types
)
# TODO: union with flights; left_anti join to find them; inner join and compare counts
```

**Exercise 2.3 — A pandas UDF with real logic.** Write a pandas UDF `minutes_bucket` that turns `dep_delay` into the labels "≤0", "1–15", "16–60" and ">60" using `pd.cut`. Use it to count flights per bucket. Then rewrite it with `F.when` and confirm the counts match.

### Chapter 2 quiz

1. Why was filling missing delays with 0 a bad idea here?
2. What does `F.when(...).otherwise(...)` do?
3. What does a `left_anti` join return?
4. Why are plain Python UDFs slow?
5. When should you use a pandas UDF?

### Chapter 2 solutions

**Exercise 2.1**

```python
(enriched.groupBy("origin_state", "dest_state")
 .agg(F.count("*").alias("flights"), F.round(F.avg("arr_delay"), 1).alias("avg_arr_delay"))
 .filter(F.col("flights") >= 1000)
 .orderBy(F.desc("avg_arr_delay"))
 .show(5))
```

*Why:* filtering on the aggregated column after `agg` is like SQL's `HAVING`. The minimum count protects against tiny groups with extreme averages. In this data, routes leaving the congested hubs (IL, NY) sit near the top — the pattern built into the simulation.

**Exercise 2.2**

```python
import datetime
bad = spark.createDataFrame(
    [(datetime.date(2025, 3, 1), "AA", 1, "XXX", "DFW", 10, 5.0, 3.0, 100.0, 500.0, 0)],
    schema=flights.schema,      # reuse the real table's column names and types
)
with_bad = flights.unionByName(bad)

codes = airports.withColumnRenamed("code", "origin").select("origin")
print("left_anti finds:", with_bad.join(codes, on="origin", how="left_anti").count(), "bad rows")
print("rows before inner join:", with_bad.count(), " after:", with_bad.join(codes, on="origin", how="inner").count())
```

*Why:* `unionByName` matches columns by name rather than position — safer than `union`. An inner join drops rows with no match **without any warning**, so a typo in a reference table can silently remove data from every downstream report. Checking with `left_anti` before an inner join (or counting rows before and after) is a cheap, important habit.

**Exercise 2.3**

```python
@pandas_udf("string")
def minutes_bucket(delay: pd.Series) -> pd.Series:
    labels = pd.cut(delay, bins=[-float("inf"), 0, 15, 60, float("inf")], labels=["≤0", "1–15", "16–60", ">60"])
    return labels.astype("string")

a = flights.dropna(subset=["dep_delay"]).groupBy(minutes_bucket("dep_delay").alias("bucket")).count()
b = flights.dropna(subset=["dep_delay"]).groupBy(
    F.when(F.col("dep_delay") <= 0, "≤0").when(F.col("dep_delay") <= 15, "1–15")
     .when(F.col("dep_delay") <= 60, "16–60").otherwise(">60").alias("bucket")).count()
a.orderBy("bucket").show(); b.orderBy("bucket").show()
```

*Why:* `pd.cut` with `-inf` and `inf` edges covers every value; its bins include the right edge, matching the `<=` conditions in the `F.when` version. Both give identical counts (about 108,000 flights in 1–15 and only about 1,300 over an hour) — but the built-in version is faster, so the pandas UDF is only worth it when pandas does something Spark can't.

**Quiz answers**

1. Missing delays are exactly the cancelled flights; filling with 0 would count cancellations as on-time departures.
2. Conditional logic: returns the first matching `when` value, or the `otherwise` value.
3. The rows of the left table that have **no** match in the right table.
4. Each row is sent from Spark's Java engine to a Python process and back, and the optimizer can't see inside the function.
5. When you need Python or pandas logic (or a Python model) that has no built-in Spark equivalent.

---

# Chapter 3 — Introduction to PySpark SQL

### 3.1 RDDs: the low-level API

```python
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder.master("local[*]").appName("pyspark-sql") \
    .config("spark.sql.shuffle.partitions", "8").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
sc = spark.sparkContext

flights = spark.read.parquet("flights.parquet")
airports = spark.read.csv("airports.csv", header=True, inferSchema=True)

numbers = sc.parallelize(range(1, 11), numSlices=4)
print(numbers.map(lambda x: x * x).filter(lambda x: x % 2 == 0).collect())

pairs = flights.select("carrier", "dep_delay").dropna().rdd.map(lambda row: (row.carrier, (row.dep_delay, 1)))
sums = pairs.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
print(sorted((k, round(s / n, 1)) for k, (s, n) in sums.collect()))
```

- `parallelize` turns a Python collection into an RDD split into `numSlices` partitions.
- `map`, `filter` and `reduceByKey` are the classic **MapReduce** operations: transform each item, then combine items that share a key.

The average delay per carrier needed manual sums and counts. With DataFrames it's one line, and Spark optimizes it. RDDs are mainly for unstructured data or custom logic; prefer DataFrames for tables.

### 3.2 Spark SQL and temporary views

Register a DataFrame as a **temporary view**, then query it with plain SQL:

```python
flights.createOrReplaceTempView("flights")
airports.createOrReplaceTempView("airports")

spark.sql("""
    SELECT a.city, COUNT(*) AS departures, ROUND(AVG(f.dep_delay), 1) AS avg_delay
    FROM flights f
    JOIN airports a ON f.origin = a.code
    WHERE f.cancelled = 0
    GROUP BY a.city
    ORDER BY avg_delay DESC
""").show()
```

SQL and DataFrame code compile to the **same** optimized plan — use whichever reads better. Many teams write transformations in SQL and orchestration in Python. A temporary view exists only in the current session.

### 3.3 Window functions

**Window functions** compute values across a group of related rows without collapsing them into one row — rankings, running totals, comparisons with the previous row:

```python
daily = (flights.groupBy("origin", "flight_date")
         .agg(F.round(F.avg("dep_delay"), 1).alias("avg_delay"), F.count("*").alias("departures")))

w_rank = Window.partitionBy("origin").orderBy(F.desc("avg_delay"))
w_roll = Window.partitionBy("origin").orderBy("flight_date").rowsBetween(-6, 0)
w_prev = Window.partitionBy("origin").orderBy("flight_date")

result = (daily
          .withColumn("worst_day_rank", F.rank().over(w_rank))
          .withColumn("delay_7day_avg", F.round(F.avg("avg_delay").over(w_roll), 1))
          .withColumn("change_vs_prev_day", F.round(F.col("avg_delay") - F.lag("avg_delay").over(w_prev), 1)))

result.filter(F.col("worst_day_rank") <= 3).orderBy("origin", "worst_day_rank").show(9)
result.filter(F.col("origin") == "ORD").orderBy("flight_date").select(
    "flight_date", "avg_delay", "delay_7day_avg", "change_vs_prev_day").show(5)
```

- `partitionBy` defines the groups; `orderBy` orders rows within each group.
- `rowsBetween(-6, 0)` means "this row and the 6 before it" — a 7-day rolling window, like Course 9's `rolling(7)`.
- `F.lag` looks at the previous row; `F.lead` at the next.

The same in SQL:

```python
spark.sql("""
    SELECT origin, flight_date, avg_delay,
           RANK() OVER (PARTITION BY origin ORDER BY avg_delay DESC) AS worst_day_rank
    FROM (SELECT origin, flight_date, AVG(dep_delay) AS avg_delay FROM flights GROUP BY origin, flight_date)
    QUALIFY worst_day_rank = 1
    ORDER BY avg_delay DESC
""").show(5)
```

`QUALIFY` filters on a window function's result, avoiding another nested query (it's newer SQL syntax; on older Spark versions, wrap the query and filter in an outer `WHERE`).

### 3.4 Execution plans

`explain()` shows how Spark will run a query:

```python
query = (flights.filter(F.col("origin") == "DFW")
         .groupBy("carrier").agg(F.avg("arr_delay"))
         .select("carrier"))
query.explain()
```

Read the physical plan from the bottom up. Look for:

- **FileScan parquet** with `PushedFilters` — the filter is applied while reading, so less data is loaded.
- **ReadSchema** — only the columns actually needed are read (column pruning).
- **Exchange** — a shuffle. Fewer exchanges usually means a faster job.

### 3.5 Broadcast joins

When one side of a join is small, Spark can **broadcast** it — send a full copy to every executor — and join without shuffling the big table:

```python
from pyspark.sql.functions import broadcast

joined = flights.join(broadcast(airports.withColumnRenamed("code", "origin")), on="origin")
joined.explain()
```

The plan shows `BroadcastHashJoin` instead of a shuffle-based `SortMergeJoin`. Spark broadcasts small tables automatically when it knows their size (below `spark.sql.autoBroadcastJoinThreshold`, 10 MB by default); the `broadcast()` hint forces it. Don't broadcast large tables — every executor must hold a copy in memory.

### 3.6 Caching and persisting

Because Spark is lazy, a DataFrame used by several actions is **recomputed each time**. **Caching** keeps it in memory after the first computation:

```python
import time
expensive = (flights.join(broadcast(airports.withColumnRenamed("code", "origin")), on="origin")
             .withColumn("late", (F.col("arr_delay") > 15).cast("int")))

def run_three_actions(df):
    t0 = time.perf_counter()
    df.count(); df.groupBy("state").avg("late").collect(); df.groupBy("carrier").avg("late").collect()
    return time.perf_counter() - t0

print(f"Not cached: {run_three_actions(expensive):.2f}s")
expensive.cache()
expensive.count()                                  # the first action fills the cache
print(f"Cached:     {run_three_actions(expensive):.2f}s")
expensive.unpersist()
```

On 200,000 rows the gain is modest (about 1.1s → 0.8s on a laptop) because the uncached work is already cheap; with gigabytes read from S3 and an expensive join, caching can turn minutes into seconds.

- `cache()` is itself lazy: the data is stored when the next action runs.
- `persist(StorageLevel.MEMORY_AND_DISK)` lets you choose where to keep it.
- `unpersist()` frees the memory. Cache only what you reuse; caching everything wastes memory and can slow jobs down.

### 3.7 Partitioning

```python
print("Partitions now:", flights.rdd.getNumPartitions())
print("After repartition(16):", flights.repartition(16).rdd.getNumPartitions())
print("After coalesce(2):", flights.coalesce(2).rdd.getNumPartitions())

(flights.withColumn("month", F.month("flight_date"))
 .write.mode("overwrite").partitionBy("month").parquet("flights_by_month"))
july = spark.read.parquet("flights_by_month").filter(F.col("month") == 7)
july.explain()
```

- `repartition(n)` reshuffles into `n` roughly equal partitions (a full shuffle); `coalesce(n)` merges partitions without a shuffle — good for reducing the number of output files.
- `partitionBy("month")` when writing creates a folder per month. Queries that filter on `month` then read only the matching folders (**partition pruning** — look for `PartitionFilters` in the plan). Partition by columns you often filter on, with a moderate number of distinct values (dates, regions), not by IDs.

Rules of thumb: aim for partitions of roughly 100–200 MB on a cluster, at least 2–4 partitions per CPU core, and watch for **skew** — one huge partition makes one executor do most of the work while the rest wait.

### Chapter 3 exercises

**Exercise 3.1 — SQL vs. DataFrame.** Write the same query twice — once in SQL, once with the DataFrame API: for each carrier, the share of flights delayed more than 15 minutes on arrival, per month, ordered by carrier and month. Use `explain()` on both and confirm the physical plans match.

**Exercise 3.2 — Running totals.** With a window function, compute each carrier's cumulative number of cancellations through the year (by date). Show the last row for each carrier and check it equals the carrier's total cancellations.

```python
daily_cancel = flights.groupBy("carrier", "flight_date").agg(F.sum("cancelled").alias("cancelled"))
w = Window.partitionBy("carrier").orderBy("flight_date").rowsBetween(Window.unboundedPreceding, 0)
# TODO: cumulative sum over w; then the last date per carrier
```

**Exercise 3.3 — Find the skew.** Create a skewed dataset: make 60% of rows have origin `"ATL"` (use `F.when` with `F.rand()`). Look at the per-partition row counts after `repartition(12, "origin")` (`df.rdd.glom().map(len).collect()`). What happens to the partition sizes, and why would this slow a cluster job?

### Chapter 3 quiz

1. What do `map` and `reduceByKey` do on an RDD?
2. Do SQL queries and DataFrame code run differently in Spark?
3. What's the difference between a window function and a `groupBy`?
4. When should you broadcast a table in a join?
5. Why is `cache()` lazy, and when should you cache?

### Chapter 3 solutions

**Exercise 3.1**

```python
sql_q = spark.sql("""
    SELECT carrier, MONTH(flight_date) AS month, ROUND(AVG(CAST(arr_delay > 15 AS INT)), 3) AS share_late
    FROM flights WHERE cancelled = 0
    GROUP BY carrier, MONTH(flight_date)
    ORDER BY carrier, month
""")
df_q = (flights.filter(F.col("cancelled") == 0)
        .groupBy("carrier", F.month("flight_date").alias("month"))
        .agg(F.round(F.avg((F.col("arr_delay") > 15).cast("int")), 3).alias("share_late"))
        .orderBy("carrier", "month"))
sql_q.show(4); df_q.show(4)
sql_q.explain(); df_q.explain()
```

*Why:* both are turned into the same logical plan and optimized by the same engine (Catalyst), so the physical plans are equivalent and performance is identical. Choose for readability; mixing both in one project is common.

**Exercise 3.2**

```python
daily_cancel = flights.groupBy("carrier", "flight_date").agg(F.sum("cancelled").alias("cancelled"))
w = Window.partitionBy("carrier").orderBy("flight_date").rowsBetween(Window.unboundedPreceding, 0)
running = daily_cancel.withColumn("cumulative", F.sum("cancelled").over(w))

last = Window.partitionBy("carrier").orderBy(F.desc("flight_date"))
final_rows = running.withColumn("rn", F.row_number().over(last)).filter("rn = 1").select("carrier", "cumulative")
totals = flights.groupBy("carrier").agg(F.sum("cancelled").alias("total"))
final_rows.join(totals, "carrier").show()
```

*Why:* `unboundedPreceding` to `0` means "from the first row up to this one" — a running total. `row_number` over a descending date order picks each carrier's last day. The cumulative value matches the total, confirming the window covers every row.

**Exercise 3.3**

```python
skewed = flights.withColumn("origin", F.when(F.rand(seed=1) < 0.6, F.lit("ATL")).otherwise(F.col("origin")))
sizes = skewed.repartition(12, "origin").rdd.glom().map(len).collect()
print("Rows per partition:", sorted(sizes, reverse=True))
```

*Why:* `repartition(12, "origin")` sends all rows with the same origin to the same partition. One partition gets about 126,000 rows (60% of the data, plus any other airport whose key hashes to the same place) while the rest get 7,000–27,000 — and several get **none**, because 12 keys hashed into 12 buckets rarely land one per bucket. (Without the explicit 12, Spark's adaptive execution merges small partitions after the shuffle, so you'd see just two lopsided partitions — still skewed.) On a cluster, the executor with the giant partition runs far longer than the rest, and the whole stage waits for it — sometimes running out of memory. Fixes include **salting** (adding a random suffix to hot keys so they spread out), broadcast joins, and Spark's adaptive query execution (`spark.sql.adaptive.enabled`, on by default in recent versions), which splits skewed partitions automatically in joins.

**Quiz answers**

1. `map` transforms each element; `reduceByKey` combines all values that share a key with a function.
2. No — both compile to the same optimized plan.
3. A window function computes over related rows but keeps every row; `groupBy` collapses each group into one row.
4. When one table is small enough to fit comfortably in each executor's memory (lookup and dimension tables).
5. It stores data when the next action computes it; cache DataFrames that several actions reuse, and unpersist when done.

---

# Course project — Taxi Trip Analytics

### The brief

A city transport team wants to understand taxi demand and tipping across the city, from data too big to handle comfortably in pandas. Build a reproducible Spark analysis.

### Data

**NYC Taxi & Limousine Commission (TLC) Trip Record Data** — monthly Parquet files of yellow-taxi trips (about 3 million rows per month), plus the **Taxi Zone Lookup** CSV (zone names and boroughs). Download 6–12 months — several gigabytes in total.

### Steps

1. **Repo and README** (`taxi-spark-analytics`), questions first: busiest zones and hours, tipping patterns, airport trips.
2. **Session and reading.** Local Spark with sensible memory (`spark.driver.memory`, e.g. "6g"); read all months at once with a wildcard path. Check the schema — column types sometimes change between months; fix with explicit casts and `unionByName(allowMissingColumns=True)`.
3. **Quality checks.** Nulls per column; impossible values (negative fares, zero distance with a large fare, trips longer than 24 hours, dropoff before pickup). Count them and decide what to drop, with reasons.
4. **Enrich.** Join the zone lookup (broadcast!) for pickup and dropoff zones and boroughs; derive hour, weekday, trip duration, speed, tip percentage.
5. **Analysis with SQL and DataFrames:** demand by hour × weekday; top 20 pickup zones; average tip % by payment type, borough and hour; airport trips (JFK, LaGuardia, Newark) vs. others.
6. **Window functions:** each zone's busiest hour; a 7-day rolling average of daily trips per borough.
7. **Performance:** compare query times on the raw files vs. a cleaned copy written as Parquet partitioned by month. Use `explain()` and the Spark UI to show pruning and broadcast joins. Try caching the cleaned data.
8. **Outputs:** small aggregated tables saved as CSV and a few charts (via `toPandas()` on aggregates only).
9. **Leakage of a different kind:** tips are only recorded for card payments (Course 8!) — make sure your tipping analysis says so.
10. **README** for the transport team: key findings with charts, data-quality decisions, and how to rerun the job on new months.

### What "done" looks like

| Area | Done when… |
|---|---|
| Scale | Several months (millions of rows) processed in Spark, not pandas |
| Quality | Bad records counted, rules documented |
| Joins | Zone lookup broadcast; plans checked with `explain()` |
| Analysis | Demand, zones, tipping and airport questions answered |
| Performance | Raw vs. partitioned Parquet timings, with plan evidence |
| README | Findings for a non-technical team, plus rerun instructions |

### Stretch goals

- Run the same job on **AWS EMR Serverless** or **AWS Glue** reading from S3; compare time and cost with your laptop.
- Schedule it with an orchestrator (Airflow, AWS Step Functions) to process each new month automatically.
- Write the cleaned data as a **Delta Lake** or **Apache Iceberg** table and use time travel to see an earlier version.

---

# Cheat sheet

```python
spark = SparkSession.builder.master("local[*]").appName("x").config("spark.sql.shuffle.partitions", "8").getOrCreate()
df = spark.read.csv(path, header=True, schema=schema)    # or .parquet(path)
df.printSchema(); df.show(5); df.count(); df.columns; df.rdd.getNumPartitions()

from pyspark.sql import functions as F
df.select("a", "b").filter((F.col("a") > 1) & (F.col("b") == "x")).orderBy(F.desc("a"))
df.withColumn("new", F.when(cond, v).otherwise(v2)).withColumnRenamed("old", "new")
df.groupBy("k").agg(F.count("*").alias("n"), F.avg("v"), F.expr("percentile_approx(v, 0.9)"))
df.dropna(subset=[...]); df.fillna({"col": 0})
df.join(other, on="key", how="left"); df.join(broadcast(small), "key"); df.join(other, "key", how="left_anti")
my_udf = F.udf(func, StringType())
@pandas_udf("double")
def f(s: pd.Series) -> pd.Series: ...

df.createOrReplaceTempView("t"); spark.sql("SELECT ... FROM t")
w = Window.partitionBy("g").orderBy("t").rowsBetween(-6, 0); F.avg("v").over(w); F.lag("v").over(w); F.rank().over(w)
df.explain(); df.cache(); df.unpersist(); df.repartition(n); df.coalesce(n)
df.write.mode("overwrite").partitionBy("month").parquet(path)
```

| Situation | Reach for |
|---|---|
| Data bigger than memory, or growing | Spark DataFrames |
| Storing analytics data | Parquet, partitioned by common filter columns |
| Join with a small lookup table | Broadcast join |
| Reused intermediate result | `cache()` (then `unpersist()`) |
| Custom Python logic | Built-in functions first, then pandas UDF, then plain UDF |
| Rankings, running totals, lags | Window functions |
| Slow job | `explain()` + Spark UI: look for shuffles, skew, missing pruning |

# Glossary

- **Apache Spark / PySpark:** a distributed data-processing engine / its Python interface.
- **Driver / executor:** the program that plans work / the processes that run it.
- **Partition / shuffle:** a chunk of data processed independently / moving rows between executors.
- **SparkSession:** the entry point to Spark.
- **DataFrame / RDD:** a distributed table with named, typed columns / Spark's lower-level distributed collection.
- **Transformation / action / lazy evaluation:** describes a result / triggers computation / nothing runs until an action.
- **Schema:** column names, types and nullability.
- **Parquet:** a compressed, columnar file format.
- **UDF / pandas UDF:** a Python function applied row by row / applied to batches as pandas Series.
- **Temporary view:** a name for a DataFrame that SQL queries can use.
- **Window function:** a calculation across related rows that keeps every row.
- **Execution plan / Catalyst:** how Spark will run a query / Spark's query optimizer.
- **Broadcast join:** copying a small table to every executor to avoid shuffling the big one.
- **Caching / persisting:** keeping computed data in memory (or disk) for reuse.
- **Partition pruning / predicate pushdown:** skipping folders / filtering while reading.
- **Skew:** uneven partition sizes that leave some executors doing most of the work.

**Next:** Course 20 — Machine Learning with PySpark.
