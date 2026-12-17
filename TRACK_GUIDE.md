# Machine Learning Scientist with Python — DataCamp Track Guide

Source: https://www.datacamp.com/tracks/machine-learning-scientist-with-python
Compiled: 2026-12-13 from the track page and each course/project page.

---

## Track at a glance

| | |
|---|---|
| Total time | 85 hours (20 courses × 4 hr + 1 course × 5 hr) |
| Contents | 21 courses, 3 bonus projects (~1 hr each), 1 bonus skill assessment |
| Track prerequisites | None stated (individual courses do list some — see below) |
| Certificates | Each course gives a Statement of Accomplishment |
| Approx. total course XP | ~86,000 (sum of per-course XP below) |

### Outside prerequisites (courses not in this track)

Several courses assume DataCamp courses that aren't part of the track. Make sure you already know these topics:

- **Intermediate Python** (Cluster Analysis)
- **Python Toolbox** (NLP in Python, spaCy, Intro to Deep Learning with PyTorch, Image Processing)
- **Introduction to NumPy** (Intro to Deep Learning with PyTorch)
- **Data Manipulation with pandas** (Intro to PySpark, spaCy)
- **Introduction to SQL** (Intro to PySpark)
- **Introduction to Statistics in Python** (Supervised Learning with scikit-learn, spaCy)
- **Cleaning Data in Python** (Preprocessing for ML)
- **Manipulating Time Series Data in Python** and **Visualizing Time Series Data in Python** (ML for Time Series)
- **Introduction to Natural Language Processing in Python** (archived; Feature Engineering for NLP)

---

## Summary table

| # | Item | Type | Hours | Level | Lessons | XP | Instructor | Prerequisites |
|---|---|---|---|---|---|---|---|---|
| 1 | Supervised Learning with scikit-learn | Course | 4 | Intermediate | 49 | 4,050 | George Boorman | Intro to Statistics in Python |
| P1 | Predictive Modeling for Agriculture | Project | 1 | Intermediate | 1 task | 1,500 | Mohammed Abufouda | Course 1 |
| 2 | Unsupervised Learning in Python | Course | 4 | Intermediate | 52 | 4,150 | Benjamin Wilson | Course 1 |
| P2 | Clustering Antarctic Penguin Species | Project | 1 | Intermediate | 1 task | 1,500 | Amir Parizi | Course 2 |
| 3 | Linear Classifiers in Python | Course | 4 (~2.5 typical) | Intermediate | 44–45 | 3,150 | Mike Gelbart | Course 1 |
| 4 | ML with Tree-Based Models in Python | Course | 5 | Intermediate | 57 | ~4,650 | Elie Kawerk | Course 1 |
| P3 | Predicting Movie Rental Durations | Project | 1 | Intermediate | 1 task | 1,500 | Rohan Chatterjee | Course 4 |
| 5 | Extreme Gradient Boosting with XGBoost | Course | 4 | Intermediate | 49 | 3,750 | Sergey Fogelson | Course 1 |
| 6 | Cluster Analysis in Python | Course | 4 | Intermediate | 46 | 3,750 | Shaumik Daityari | Intermediate Python |
| 7 | Dimensionality Reduction in Python | Course | 4 | Intermediate | 58 | ~4,900 | Jeroen Boeye | Course 1 |
| 8 | Preprocessing for ML in Python | Course | 4 (~3 typical) | Intermediate | 62–70 | 4,700 | James Chapman | Cleaning Data in Python; Course 1 |
| 9 | ML for Time Series Data in Python | Course | 4 | Advanced | 53 | 4,550 | Chris Holdgraf | Manipulating + Visualizing Time Series; Course 1 |
| 10 | Feature Engineering for ML in Python | Course | 4 | Intermediate | 53 | 4,350 | Robert O'Callaghan | Course 1 |
| 11 | Model Validation in Python | Course | 4 | Intermediate | 47 | 3,700 | Kasey Jones | Course 1 |
| 12 | Hyperparameter Tuning in Python | Course | 4 | Intermediate | 44 | 3,400 | Alex Scriven | Course 1 |
| A | ML Fundamentals in Python | Skill assessment | — | — | — | — | — | — |
| 13 | NLP in Python | Course | 4 | Intermediate | 42 | 3,550 | Fouad Trad | Python Toolbox |
| 14 | NLP with spaCy | Course | 4 | Intermediate/Advanced | 15 videos, 53 exercises | 4,450 | Azadeh Mobasher | Course 1; Python Toolbox (+ others) |
| 15 | Feature Engineering for NLP in Python | Course | 4 | Intermediate/Advanced | 15 videos, 52 exercises | 4,200 | Rounak Banik | Intro to NLP (archived); Course 1 |
| 16 | Intro to Deep Learning with PyTorch | Course | 4 | Intermediate | 49 | 3,900 | Jasmin Ludolf, Thomas Hossler | Course 1; Intro to NumPy; Python Toolbox |
| 17 | Intermediate Deep Learning with PyTorch | Course | 4 | Intermediate | 51 | 4,050 | Michał Oleszak | Course 16 |
| 18 | Image Processing in Python | Course | 4 | Intermediate | 54 | ~4,450 | Rebeca Gonzalez | Python Toolbox |
| 19 | Introduction to PySpark | Course | 4 | Intermediate | 36 | 2,850 | Ben Schmidt | Intro to SQL; Data Manipulation with pandas |
| 20 | Machine Learning with PySpark | Course | 4 | Advanced | 55 | ~4,500 | Andrew Collier | Course 1; Course 19 |
| 21 | Winning a Kaggle Competition in Python | Course | 4 | Advanced | 52 | 4,100 | Yauhen Babakhin | Course 5 |

Notes: "Lessons" counts the XP-earning items in each course outline (videos + exercises) unless the page gave a separate split. A "~" means the XP total was summed from per-lesson values rather than stated on the page.

---

## Part 1 — Core supervised and unsupervised learning

### 1. Supervised Learning with scikit-learn
- **Level / length:** Intermediate, 4 hr · updated 12/2025 · 49 items · 4,050 XP
- **Instructor:** George Boorman (Senior Data Analyst, Wayflyer)
- **Prerequisite:** Introduction to Statistics in Python
- **Datasets:** Telecom Churn, Music, Advertising and Sales, Diabetes
- **About:** Training models on labeled data with scikit-learn: predicting customer churn, detecting diabetes, classifying song genres. Build models, tune parameters, and evaluate on unseen data.
- **Learning outcomes:** train/test splits, k-fold CV, GridSearchCV/RandomizedSearchCV; accuracy, precision, recall, F1, ROC-AUC, R², MSE, RMSE; over/underfitting via k in KNN and alpha in regularized regression; choosing algorithms by problem type; dummy encoding, imputation, scaling, pipelines.

**Chapters**
1. **Classification** (10 items, 800 XP) — the supervised learning workflow (split, fit, predict, score); k-Nearest Neighbors on churn data; measuring accuracy; overfitting vs. underfitting; visualizing model complexity.
2. **Regression** (13 items, 1,100 XP) — predicting sales from ad spend; linear regression mechanics; R² and RMSE; k-fold cross-validation; regularization with Ridge and Lasso; Lasso for feature importance.
3. **Fine-Tuning Your Model** (10 items, 800 XP) — choosing a primary metric; assessing a diabetes classifier; logistic regression; ROC curve and ROC AUC; hyperparameter tuning with GridSearchCV and RandomizedSearchCV.
4. **Preprocessing and Pipelines** (16 items, 1,350 XP) — dummy variables; regression with categorical features; dropping/imputing missing data; pipelines for song genre and song popularity; centering and scaling; comparing multiple models; visualizing performance; predicting on the test set.

### Bonus project P1 — Predictive Modeling for Agriculture
- **Length / XP:** 1 hr, 1 task, 1,500 XP · Intermediate (FAQ says beginner-friendly) · updated 04/2024
- **Instructor:** Mohammed Abufouda · **Prerequisite:** Supervised Learning with scikit-learn
- **Scenario:** A farmer can afford to measure only one of four soil metrics (nitrogen, phosphorous, potassium, pH). Find the single feature that best predicts the right crop.
- **Skills:** feature selection (two techniques introduced), classification. Dataset not named on the page.

### 2. Unsupervised Learning in Python
- **Level / length:** Intermediate, 4 hr · updated 12/2025 · 52 exercises · 4,150 XP
- **Instructor:** Benjamin Wilson (Director of Research, lateral.io)
- **Prerequisite:** Supervised Learning with scikit-learn
- **Tools:** scikit-learn, SciPy
- **About:** Finding structure in unlabeled data, from clustering to dimension reduction to matrix factorization, ending with a recommender system for musical artists.

**Chapters**
1. **Clustering for Dataset Exploration** (12 ex, 1,000 XP) — k-means on 2D points; inspecting/evaluating clusterings (inertia); clustering grain and fish data with feature scaling; clustering companies by stock price movements.
2. **Visualization with Hierarchical Clustering and t-SNE** (12 ex, 900 XP) — dendrograms; merge distances and linkage methods; extracting flat cluster labels; t-SNE 2D maps of grain and stock data.
3. **Decorrelating Your Data and Dimension Reduction** (13 ex, 1,050 XP) — PCA, decorrelation, principal components; intrinsic dimension from explained variance; compression and noise reduction; tf-idf word-frequency arrays; clustering Wikipedia articles.
4. **Discovering Interpretable Features** (15 ex, 1,200 XP) — non-negative matrix factorization (NMF); topics in Wikipedia articles; parts of LED digit images; NMF vs. PCA; cosine-similarity recommenders for articles and musical artists.

### Bonus project P2 — Clustering Antarctic Penguin Species
- **Length / XP:** 1 hr, 1 task, 1,500 XP · Intermediate · updated 06/2024
- **Instructor:** Amir Parizi (Data Scientist, Staples US Retail) · **Prerequisite:** Unsupervised Learning in Python
- **Goal:** Use unsupervised learning (K-means) on a curated penguin dataset to find clusters that correspond to species.

### 3. Linear Classifiers in Python
- **Level / length:** Intermediate, 4 hr (most finish in ~2.5 hr) · updated 10/2023 · ~45 exercises · 3,150 XP
- **Instructor:** Mike Gelbart (University of British Columbia)
- **Prerequisite:** Supervised Learning with scikit-learn (plus pandas and intro statistics)
- **About:** Logistic regression and support vector machines in scikit-learn: how to use them, the ideas behind them, and how to train, test and tune them.

**Chapters**
1. **Applying logistic regression and SVM** (10 ex, 650 XP) — scikit-learn refresher; KNN; comparing models; overfitting; movie review sentiment analysis; visualizing decision boundaries.
2. **Loss functions** (10 ex, 700 XP) — model coefficients and predictions; what a loss function is; 0-1 loss; minimizing a loss; logistic vs. hinge loss; implementing logistic regression yourself.
3. **Logistic regression** (13 ex, 1,050 XP) — regularization; interpreting coefficients; feature selection; most positive/negative words; class probabilities; easy vs. hard examples; multi-class logistic regression; one-vs-rest.
4. **Support Vector Machines** (11 ex, 750 XP) — support vectors; effect of removing examples; kernel SVMs; tuning gamma and C jointly with GridSearchCV; logistic regression vs. SVM; SGDClassifier.

### 4. Machine Learning with Tree-Based Models in Python
- **Level / length:** Intermediate, 5 hr · updated 12/2025 · 57 lessons · ~4,650 XP
- **Instructor:** Elie Kawerk (Senior Data Scientist)
- **Prerequisite:** Supervised Learning with scikit-learn
- **Datasets:** Wisconsin Breast Cancer, Auto-mpg, Bike Sharing Demand, Indian Liver Patient
- **About:** Decision trees and tree ensembles in scikit-learn; trees' flexibility vs. tendency to memorize noise; how ensembles fix that; tuning key hyperparameters.

**Chapters**
1. **Classification and Regression Trees** (12, 1,000 XP) — CART; classification trees; entropy vs. Gini; growing trees; regression trees; trees vs. linear/logistic regression.
2. **The Bias-Variance Tradeoff** (12, 900 XP) — generalization error, complexity, bias, variance; diagnosing over/underfitting; 10-fold CV error; Voting Classifier ensembles.
3. **Bagging and Random Forests** (10, 850 XP) — bagging; out-of-bag (OOB) evaluation vs. test score; random forests; RF regressor; feature importances.
4. **Boosting** (12, 1,050 XP) — AdaBoost; Gradient Boosting; Stochastic Gradient Boosting — define, train, evaluate each.
5. **Model Tuning** (11, 850 XP) — tuning CART and random forest hyperparameters with grid search CV.

### Bonus project P3 — Predicting Movie Rental Durations
- **Length / XP:** 1 hr, 1 task, 1,500 XP · Intermediate · updated 10/2026
- **Instructor:** Rohan Chatterjee (Risk Modeler) · **Prerequisite:** ML with Tree-Based Models in Python
- **Scenario:** A DVD rental company wants to predict how many days a customer keeps a DVD, to plan inventory. Run several regression models and recommend the best one.

### 5. Extreme Gradient Boosting with XGBoost
- **Level / length:** Intermediate, 4 hr · updated 03/2026 · 49 items · 3,750 XP
- **Instructor:** Sergey Fogelson (Head of Data Science, TelevisaUnivision)
- **Prerequisite:** Supervised Learning with scikit-learn
- **About:** XGBoost with pandas and scikit-learn to build and tune models for classification and regression.

**Chapters**
1. **Classification with XGBoost** (12, 800 XP) — boosted learners; customer churn; decision trees; boosting; accuracy and AUC; when to use XGBoost.
2. **Regression with XGBoost** (10, 800 XP) — Ames, Iowa house prices; tree vs. linear base learners; objective/loss functions; regularization; visualizing trees and feature importances.
3. **Fine-tuning your XGBoost model** (13, 1,000 XP) — when tuning is worth it; boosting rounds and early stopping; eta, max_depth, colsample_bytree; grid vs. random search and their limits.
4. **Using XGBoost in pipelines** (14, 1,150 XP) — scikit-learn pipelines; LabelEncoder, OneHotEncoder, DictVectorizer; XGBoost in a pipeline with CV; chronic kidney disease case study (categorical imputation, FeatureUnion); tuning inside the pipeline.

### 6. Cluster Analysis in Python
- **Level / length:** Intermediate, 4 hr · updated 04/2026 · 46 items · 3,750 XP
- **Instructor:** Shaumik Daityari (Business Analyst, American Express)
- **Prerequisite:** Intermediate Python
- **About:** Clustering with SciPy: preprocessing, hierarchical and k-means clustering, using FIFA 18 player statistics.

**Chapters**
1. **Introduction to Clustering** (11, 900 XP) — unsupervised learning basics; Pokémon sightings with hierarchical and k-means; normalizing data; FIFA 18 normalization.
2. **Hierarchical Clustering** (13, 1,100 XP) — ward, single, complete linkage; visualizing with matplotlib/seaborn; dendrograms to pick cluster count; runtime and limits; comic-con data; FIFA 18 defenders.
3. **K-Means Clustering** (10, 800 XP) — k-means basics and runtime; elbow method on distinct vs. uniform data; limitations and random seeds.
4. **Clustering in Real World** (12, 950 XP) — dominant colors in images (RGB); document clustering with TF-IDF on movie plots; clustering with many features; sanity checks on clusters.

---

## Part 2 — Data preparation, features and validation

### 7. Dimensionality Reduction in Python
- **Level / length:** Intermediate, 4 hr · updated 01/2023 · 58 lessons · ~4,900 XP
- **Instructor:** Jeroen Boeye (ML Engineer, Faktion)
- **Prerequisite:** Supervised Learning with scikit-learn
- **Datasets:** Pima Indians Diabetes, Pokemon, grocery sales, Boston Public Schools, ANSUR (body measurements)
- **About:** Visualizing high-dimensional data; dropping uninformative or irrelevant features; feature extraction with PCA.

**Chapters**
1. **Exploring High Dimensional Data** (10, 700 XP) — feature selection vs. extraction; zero-variance features; spotting redundant features; t-SNE on ANSUR data.
2. **Feature Selection I — Selecting for Feature Information** (15, 1,300 XP) — curse of dimensionality; variance thresholds; missing-value filters; correlation matrices; removing highly correlated features; correlation vs. causation.
3. **Feature Selection II — Selecting for Model Accuracy** (16, 1,500 XP) — Recursive Feature Elimination (RFE); random-forest feature selection; Lasso and LassoCV; combining several selectors by vote.
4. **Feature Extraction** (17, 1,400 XP) — principal components, explained variance, interpreting components; PCA in pipelines; choosing number of components; PCA for image compression.

### 8. Preprocessing for Machine Learning in Python
- **Level / length:** Intermediate, 4 hr (most finish in ~3 hr) · updated 12/2025 · 5 chapters, ~62–70 exercises · 4,700 XP
- **Instructor:** James Chapman (AI Curriculum Team Lead, DataCamp)
- **Prerequisites:** Cleaning Data in Python; Supervised Learning with scikit-learn
- **About:** The step between cleaning data and fitting a model: standardizing, creating and selecting features, with a UFO-sightings capstone.

**Chapters**
1. **Introduction to Data Preprocessing** (9, 600 XP) — missing data; data types; train/test split; class imbalance; stratified sampling.
2. **Standardizing Data** (12, 850 XP) — when to standardize; log normalization; checking variance; scaling; KNN on scaled vs. unscaled data.
3. **Feature Engineering** (13, 1,000 XP) — binary and one-hot encoding; aggregating numeric features; datetime components; text features (string patterns, vectorizing, TF-IDF classification).
4. **Selecting Features for Modeling** (13, 1,000 XP) — removing redundant/correlated features; selecting from text vectors; Naive Bayes with feature selection; PCA.
5. **Putting It All Together** (15, 1,250 XP) — full UFO sightings workflow: types, missing data, extracting numbers from strings, scaling, encoding, dates, text vectors, selection, modeling and evaluation.

### 9. Machine Learning for Time Series Data in Python
- **Level / length:** Advanced, 4 hr · updated 02/2026 · 53 lessons · 4,550 XP
- **Instructor:** Chris Holdgraf (Fellow, Berkeley Institute for Data Science)
- **Prerequisites:** Manipulating Time Series Data in Python; Visualizing Time Series Data in Python; Supervised Learning with scikit-learn
- **About:** Feature engineering and ML for time series, including spectrograms; classifying heartbeat sounds and predicting stock prices.

**Chapters**
1. **Time Series and Machine Learning Primer** (12, 1,000 XP) — types and uses of time series; plotting; simple classification and regression models.
2. **Time Series as Inputs to a Model** (12, 1,050 XP) — repetition and time invariance; signal envelope; tempogram; spectrogram of heartbeat audio; spectral features; combining features in one classifier.
3. **Predicting Time Series Data** (13, 1,150 XP) — exploring before modeling; regression and visualizing predictions; imputing, transforming, outliers; rolling-window features, percentiles, partial functions, date features.
4. **Validating and Inspecting Time Series Models** (16, 1,350 XP) — time-shifted / auto-regressive features; coefficients; CV with and without shuffling; time-series CV; stationarity; bootstrapped confidence intervals; non-stationarity.

### 10. Feature Engineering for Machine Learning in Python
- **Level / length:** Intermediate, 4 hr · updated 07/2026 · 53 lessons · 4,350 XP
- **Instructor:** Robert O'Callaghan (Director of Data Science, Ordergroove)
- **Prerequisite:** Supervised Learning with scikit-learn
- **Datasets:** Stack Overflow Developer Survey; US presidential inauguration addresses
- **About:** Preparing categorical, continuous and unstructured (text) data as features for ML.

**Chapters**
1. **Creating Features** (9, 750 XP) — data types; one-hot vs. dummy encoding; rare categories; binarizing; binning.
2. **Dealing with Messy Data** (13, 1,050 XP) — why values go missing; sparsity; listwise deletion; constant fills; imputation (incl. in predictive models); stray characters; method chaining.
3. **Conforming to Statistical Assumptions** (15, 1,200 XP) — distributions; normalization, standardization, log transforms; percentage-based and statistical outlier removal; applying the same transforms to train and test.
4. **Dealing with Text Data** (16, 1,350 XP) — cleaning text; word counts; limiting features; tf-idf; transforming unseen data; n-grams.

### 11. Model Validation in Python
- **Level / length:** Intermediate, 4 hr · updated 03/2026 · 47 items · 3,700 XP
- **Instructor:** Kasey Jones (Research Data Scientist)
- **Prerequisite:** Supervised Learning with scikit-learn
- **Datasets:** tic-tac-toe endgames (classification); FiveThirtyEight Halloween candy rankings (regression)

**Chapters**
1. **Basic Modeling in scikit-learn** (10, 800 XP) — seen vs. unseen data; regression and classification models; parameters; feature importances; random forest classifier.
2. **Validation Basics** (15, 1,250 XP) — train/validation/test sets; holdout sets; MAE and MSE; confusion matrix; precision vs. recall; bias-variance tradeoff.
3. **Cross Validation** (12, 900 XP) — limits of holdout sets; KFold; cross_val_score; Leave-One-Out CV and when to use it.
4. **Selecting the best model with Hyperparameter tuning** (10, 750 XP) — hyperparameter grids; RandomizedSearchCV; choosing the final model by accuracy or precision.

### 12. Hyperparameter Tuning in Python
- **Level / length:** Intermediate, 4 hr · updated 04/2023 · 44 exercises · 3,400 XP
- **Instructor:** Alex Scriven (Senior Data Scientist, Atlassian)
- **Prerequisite:** Supervised Learning with scikit-learn
- **Dataset:** credit card default data
- **About:** Hyperparameters vs. parameters, then grid search, random search and informed search (Bayesian, genetic algorithms).

**Chapters**
1. **Hyperparameters and Parameters** (11, 850 XP) — extracting parameters from logistic regression, random forest, KNN; choosing what to tune; learning curves.
2. **Grid Search** (12, 900 XP) — building grid search by hand; counting models trained; GridSearchCV inputs and outputs.
3. **Random Search** (11, 850 XP) — sampling hyperparameters; RandomizedSearchCV; visualizing results; grid vs. random comparison.
4. **Informed Search** (10, 800 XP) — coarse-to-fine; Bayesian optimization with Hyperopt; genetic algorithms with TPOT; comparing all methods.

### Bonus skill assessment — Machine Learning Fundamentals in Python
- URL: https://assessment-v2.datacamp.com/model-development-python
- The page loads with JavaScript only, so I couldn't read its length or topics. Judging by where it sits in the track, it tests the model-development material from courses 1–12.

---

## Part 3 — Natural language processing

### 13. Natural Language Processing (NLP) in Python
- **Level / length:** Intermediate, 4 hr · updated 07/2025 · 42 exercises · 3,550 XP
- **Instructor:** Fouad Trad (ML Engineer)
- **Prerequisite:** Python Toolbox
- **Dataset:** product_reviews.csv
- **Tools:** nltk, scikit-learn, gensim, Hugging Face transformers
- **About:** From text preprocessing to numeric features to pretrained transformer models for classification and generation.

**Chapters**
1. **Text Processing Fundamentals** (10, 850 XP) — NLP workflow; sentence/word tokenization; stop words and punctuation; lowercasing, stemming, lemmatization.
2. **Feature Extraction from Text** (11, 950 XP) — Bag-of-Words; word frequency plots; TF-IDF vs. BoW; word embeddings (Word2Vec, GloVe) and visualizing them.
3. **Text Classification with Hugging Face** (10, 850 XP) — sentiment pipelines (single and batch); comparing models; zero-shot classification; natural language inference (QNLI); question similarity and duplicates; grammatical acceptability.
4. **Token Classification and Text Generation** (11, 900 XP) — NER on headlines; POS tagging; extractive and abstractive QA; summarization; translation; language modeling; a search-completion system.

### 14. Natural Language Processing with spaCy
- **Level / length:** Intermediate (FAQ says advanced), 4 hr · updated 07/2025 · 15 videos, 53 exercises · 4,450 XP
- **Instructor:** Azadeh Mobasher (Principal Data Scientist)
- **Prerequisites:** Supervised Learning with scikit-learn; Python Toolbox (FAQ also mentions Intermediate Python, pandas, Intro to Statistics)
- **About:** spaCy for tokenization, sentence segmentation, parsing and NER; Doc/Span/Token; word vectors and similarity; rule-based matching; custom pipelines; training models.

**Chapters**
1. **Introduction to NLP and spaCy** — Doc container; tokenization; running a pipeline; lemmatization; sentence segmentation; POS tagging; NER.
2. **spaCy Linguistic Annotations and Word Vectors** — word-sense disambiguation; dependency parsing; vocabulary and vectors; analogies; projecting vectors; Doc/Span similarity; categorizing text by similarity.
3. **Data Analysis with spaCy** — pipeline components; adding/analyzing pipes; EntityRuler; regex with spaCy; Matcher and PhraseMatcher; extended pattern syntax.
4. **Customizing spaCy Models** — when pretrained models fail; training data format and annotation; training an existing NER model; training from scratch.

### 15. Feature Engineering for NLP in Python
- **Level / length:** Intermediate (FAQ says advanced), 4 hr · updated 11/2024 · 15 videos, 52 exercises · 4,200 XP
- **Instructor:** Rounak Banik (Data Scientist, Fractal Analytics)
- **Prerequisites:** Introduction to NLP in Python (archived); Supervised Learning with scikit-learn
- **About:** Turning text into ML features: POS tags, NER, readability, n-grams, tf-idf, document similarity, using scikit-learn and spaCy. Projects include movie-review sentiment, movie and TED Talk recommenders.

**Chapters**
1. **Basic features and readability scores** (10, 800 XP) — word/char counts; average word length; hashtags and mentions; readability tests.
2. **Text preprocessing, POS tagging and NER** (14, 1,150 XP) — tokenizing, lemmatizing, cleaning; POS tagging; counting nouns (e.g., in fake news); NER.
3. **N-Gram models** (12, 1,000 XP) — bag-of-words; vocabulary and dimensionality; Naive Bayes sentiment classifier; higher-order n-grams.
4. **TF-IDF and similarity scores** (16, 1,250 XP) — tf-idf vectors; cosine similarity and dot products; linear_kernel vs. cosine_similarity; plot-based and TED Talk recommenders; intro to word vectors.

---

## Part 4 — Deep learning and computer vision

### 16. Introduction to Deep Learning with PyTorch
- **Level / length:** Intermediate, 4 hr · updated 01/2026 · 49 exercises · 3,900 XP
- **Instructors:** Jasmin Ludolf, Thomas Hossler
- **Prerequisites:** Supervised Learning with scikit-learn; Introduction to NumPy; Python Toolbox
- **Datasets:** Water Potability, Face Mask
- **About:** Building, training, evaluating and improving neural networks in PyTorch for tabular and image data.

**Chapters**
1. **Introduction to PyTorch** (10, 800 XP) — tensors; PyTorch data structures; a first network with linear layers; counting parameters.
2. **Neural Network Architecture and Hyperparameters** (13, 1,050 XP) — sigmoid and softmax; forward pass; binary, multi-class and regression heads; cross-entropy and one-hot labels; gradients and the optimizer.
3. **Training a Neural Network with PyTorch** (13, 1,050 XP) — TensorDataset and DataLoader; training loops; MSELoss; ReLU, leaky ReLU, vanishing gradients; learning rate and momentum.
4. **Evaluating and Improving Models** (13, 1,000 XP) — layer initialization; transfer learning, fine-tuning, freezing layers; evaluation loops; TorchMetrics; dropout and overfitting; random-search tuning.

### 17. Intermediate Deep Learning with PyTorch
- **Level / length:** Intermediate, 4 hr · 51 items · 4,050 XP
- **Instructor:** Michał Oleszak (ML Engineer)
- **Prerequisite:** Introduction to Deep Learning with PyTorch
- **Datasets:** Water Potability, Electricity Consumption, Omniglot, Clouds
- **About:** Robust training, CNNs for images, RNNs for sequences, and multi-input/multi-output models.

**Chapters**
1. **Training Robust Neural Networks** (12, 1,050 XP) — OOP datasets and models; DataLoaders; optimizers; vanishing/exploding gradients; initialization; ReLU vs. ELU; batch normalization.
2. **Images & Convolutional Neural Networks** (14, 1,050 XP) — image datasets; data augmentation; convolutional layers; training and evaluating image classifiers; per-class metrics.
3. **Sequences & Recurrent Neural Networks** (13, 1,050 XP) — sequential datasets; RNN, LSTM, GRU; electricity-consumption forecasting; evaluating forecasts.
4. **Multi-Input & Multi-Output Architectures** (12, 900 XP) — multi-input and multi-output datasets and models; evaluating multi-output models; loss weighting.

### 18. Image Processing in Python
- **Level / length:** Intermediate, 4 hr · updated 05/2024 · 54 exercises · ~4,450 XP
- **Instructor:** Rebeca Gonzalez (Data Scientist, Hiberus Tecnologia)
- **Prerequisite:** Python Toolbox
- **Tool:** scikit-image
- **About:** Processing and transforming images: restoration, noise reduction, smart resizing, counting dice dots, face detection.

**Chapters**
1. **Introducing Image Processing and scikit-image** (11, 900 XP) — images as NumPy arrays; RGB to grayscale; flipping; histograms; thresholding.
2. **Filters, Contrast, Transformation and Morphology** (15, 1,250 XP) — edge detection; blurring; contrast enhancement; rotation, rescaling, resizing, aliasing; morphology.
3. **Image Restoration, Noise, Segmentation and Contours** (14, 1,150 XP) — inpainting; removing logos; noise and denoising; superpixel segmentation; contours (counting dice dots).
4. **Advanced Operations, Detecting Faces and Features** (14, 1,150 XP) — Canny edges; corner detection; face detection; privacy blurring; photo restoration.

---

## Part 5 — Big data and competitions

### 19. Introduction to PySpark
- **Level / length:** Intermediate, 4 hr · updated 01/2026 · 36 exercises · 2,850 XP
- **Instructor:** Ben Schmidt (Data Engineer)
- **Prerequisites:** Introduction to SQL; Data Manipulation with pandas
- **About:** Distributed processing with Spark: SparkSession, RDDs, DataFrames, filtering/grouping/joining, Spark SQL, schemas, UDFs, caching, performance tuning.

**Chapters**
1. **Introduction to Apache Spark and PySpark** (10, 800 XP) — distributed computing basics; SparkSession; census data; DataFrames vs. RDDs; reading CSVs; aggregations; schemas.
2. **PySpark in Python** (10, 750 XP) — missing data; creating/renaming columns; joins (flights and airports); UDFs and Pandas UDFs.
3. **Introduction to PySpark SQL** (16, 1,300 XP) — RDDs; temp views; SQL on DataFrames; complex aggregations; broadcasting; performance at scale; capstone exercises.
- **Outcomes:** when to use joins, unions, UDFs; DataFrames vs. RDDs vs. SQL views; caching, persisting, broadcast joins, execution plans.

### 20. Machine Learning with PySpark
- **Level / length:** Advanced, 4 hr · updated 11/2026 · 55 items · ~4,500 XP
- **Instructor:** Andrew Collier (Data Scientist, Exegetic Analytics)
- **Prerequisites:** Supervised Learning with scikit-learn; Introduction to PySpark
- **Datasets:** SMS spam, flights
- **About:** Spark ML: loading data, linear regression, classifiers, pipelines, ensembles.

**Chapters**
1. **Introduction** (9, 550 XP) — Spark and cluster components; Spark master; SparkSession; loading CSVs.
2. **Classification** (16, 1,400 XP) — preparing data; assembling feature columns; decision trees; logistic regression; text to features (tokens, stopwords, hashing) for a spam classifier.
3. **Regression** (14, 1,150 XP) — one-hot encoding; flight-duration linear regression; interpreting coefficients; bucketing; regularization.
4. **Ensembles & Pipelines** (16, 1,400 XP) — pipelines; cross-validation; grid search; gradient-boosted trees and random forests for flight delays.

### 21. Winning a Kaggle Competition in Python
- **Level / length:** Advanced, 4 hr · updated 05/2026 · 52 exercises · 4,100 XP
- **Instructor:** Yauhen Babakhin (Kaggle Grandmaster)
- **Prerequisite:** Extreme Gradient Boosting with XGBoost
- **Datasets:** demand forecasting, house prices, taxi rides
- **About:** Structuring a competition: local validation, avoiding overfitting, advanced feature engineering, ensembling.

**Chapters**
1. **Kaggle competitions process** (11, 750 XP) — training and submitting; public vs. private leaderboard; overfitting with XGBoost.
2. **Dive into the Competition** (13, 1,050 XP) — problem type and metric; EDA; K-fold, stratified and time-based validation; data leakage.
3. **Feature Engineering** (13, 1,100 XP) — arithmetic and date features; label, one-hot, target and mean-target encoding; out-of-fold target encoding; missing data.
4. **Modeling** (15, 1,200 XP) — baselines; replicating validation scores; grid search; blending and stacking; choosing final submissions.

---

## My projects plan — a project for every course

DataCamp has only 3 bonus projects, all early in the track. This plan gives every course its own hands-on project and adds 3 capstones that combine several courses and end with something deployed.

### Ground rules for every project
- **2–4 hours**, done after finishing the course.
- **New data:** use a different public dataset from the one the course used, so you can't copy the course code.
- **A scenario, not steps:** each project gives a problem and a decision to make; you choose the approach.
- **Its own Git repo** with a README: problem, data, approach, results (with numbers), what didn't work, next steps.
- **Reusable code:** cleaning and evaluation helpers go into a shared `mlkit` package you build up across projects.
- Datasets listed are suggestions; any similar public dataset works.

### Course projects

#### Part 1 — Core supervised and unsupervised learning

| # | Course | Project | Scenario | Suggested data | Deliverable | Skills proven |
|---|---|---|---|---|---|---|
| 1 | Supervised Learning with scikit-learn | **Loan Default Predictor** | A lender wants to flag risky applicants before approval. | Home Credit Default Risk or Lending Club (Kaggle) | Notebook comparing KNN, logistic regression, Ridge/Lasso; chosen metric justified | Split/CV, metrics, pipelines, tuning |
| 2 | Unsupervised Learning in Python | **Customer Segments + Recommender** | An online shop wants customer groups for marketing and "customers like you bought" suggestions. | UCI Online Retail | Segment profiles + NMF/cosine-similarity recommender | k-means, hierarchical, t-SNE, PCA, NMF |
| 3 | Linear Classifiers in Python | **Explainable Spam Filter** | An email team wants a spam filter whose decisions it can explain. | SMS Spam Collection or Enron spam | Logistic regression vs. SVM; top spam/ham words from coefficients | Loss functions, regularization, kernels |
| 4 | ML with Tree-Based Models | **Bike-Share Demand Forecast** | A bike-share operator needs hourly demand to rebalance bikes. | UCI Bike Sharing or Capital Bikeshare | Tree vs. random forest vs. gradient boosting; feature importances | CART, bagging, OOB, boosting, bias-variance |
| 5 | Extreme Gradient Boosting with XGBoost | **Credit Card Fraud Detector** | A bank needs to catch fraud where under 1% of transactions are fraudulent. | Credit Card Fraud Detection (Kaggle, ULB) | Tuned XGBoost pipeline; precision-recall tradeoff with a chosen threshold | Early stopping, tuning, imbalanced data |
| 6 | Cluster Analysis in Python | **City Climate Clusters** | A relocation site wants to group US cities by climate. | NOAA climate normals | Clusters with a justified k (elbow + dendrogram), map of results | SciPy linkage, k-means, normalization |

#### Part 2 — Data preparation, features and validation

| # | Course | Project | Scenario | Suggested data | Deliverable | Skills proven |
|---|---|---|---|---|---|---|
| 7 | Dimensionality Reduction | **Sensor Compression Study** | A wearables company wants fewer sensor features without losing accuracy. | UCI Human Activity Recognition (561 features) | Accuracy vs. number of features chart; variance, RFE, Lasso and PCA compared | Feature selection, PCA, t-SNE |
| 8 | Preprocessing for ML | **Messy Data Cleaning Pipeline** | A used-car marketplace has listings full of bad and missing values. | Craigslist Used Cars (Kaggle) | Reusable scikit-learn preprocessing pipeline + price model | Imputation, scaling, encoding, text vectors |
| 9 | ML for Time Series Data | **Electricity Load Forecast** | A utility needs next-day hourly load forecasts. | PJM Hourly Energy Consumption (Kaggle) | Lag/rolling features, time-based CV, forecast vs. actual plots | Time-series features, time-aware validation |
| 10 | Feature Engineering for ML | **Airbnb Price Model** | A host wants to know what drives nightly price. | Inside Airbnb (any city) | Baseline vs. engineered-feature model; show the gain from features | Binning, outliers, transforms, text features |
| 11 | Model Validation | **Model Audit** | Your manager asks how much to trust an earlier model. | Your project 1, 4 or 10 model | Audit report: leakage check, CV, confidence intervals, error analysis | Holdout vs. CV, LOOCV, bias-variance |
| 12 | Hyperparameter Tuning | **Tuning Showdown** | Decide whether fancy tuning is worth the compute. | Same data as project 5 | Grid vs. random vs. Bayesian (Hyperopt/Optuna): time vs. score chart | Search strategies, cost/benefit |

#### Part 3 — Natural language processing

| # | Course | Project | Scenario | Suggested data | Deliverable | Skills proven |
|---|---|---|---|---|---|---|
| 13 | NLP in Python | **Support Ticket Router** | A help desk wants tickets routed to the right team automatically. | Customer support ticket datasets (Kaggle/Hugging Face) | TF-IDF baseline vs. zero-shot vs. fine-tuned transformer | Tokenizing, embeddings, Hugging Face pipelines |
| 14 | NLP with spaCy | **News Entity Extractor** | An analyst wants companies, people and money amounts pulled from news. | BBC News or CC-News | spaCy pipeline + a custom-trained entity type | NER, Matcher/EntityRuler, training spaCy |
| 15 | Feature Engineering for NLP | **Book Recommender** | A reading app wants "more like this" from book descriptions. | CMU Book Summary or Goodreads | Recommender with tf-idf + cosine similarity; sample recommendations | Readability, n-grams, tf-idf, similarity |

#### Part 4 — Deep learning and computer vision

| # | Course | Project | Scenario | Suggested data | Deliverable | Skills proven |
|---|---|---|---|---|---|---|
| 16 | Intro to Deep Learning with PyTorch | **Neural Net vs. XGBoost** | Does a neural network beat boosting on tabular data? | Same data as project 5 | PyTorch model with training loop; honest comparison write-up | Tensors, training loops, loss functions, dropout |
| 17 | Intermediate Deep Learning with PyTorch | **Image Classifier + Forecaster** | Two small models: classify scenes, forecast a time series. | Intel Image Classification; project 9 data | CNN with augmentation; LSTM/GRU compared with project 9 | CNNs, RNNs, LSTM/GRU, batch norm |
| 18 | Image Processing in Python | **Document Scanner** | Turn phone photos of documents into clean flat scans. | Your own phone photos | Script: detect edges, fix perspective, denoise, threshold | Filters, contours, edges, transforms |

#### Part 5 — Big data and competitions

| # | Course | Project | Scenario | Suggested data | Deliverable | Skills proven |
|---|---|---|---|---|---|---|
| 19 | Introduction to PySpark | **Taxi Trip Analytics** | Analyze a dataset too big for comfortable pandas use. | NYC TLC Trip Records (several months) | Spark SQL analysis: busiest zones, tips, trip patterns | DataFrames, Spark SQL, joins, caching |
| 20 | Machine Learning with PySpark | **Taxi Fare Model at Scale** | Predict fare or trip duration across the full dataset. | Same as project 19 | Spark ML pipeline with CV and gradient-boosted trees | Spark ML pipelines, encoding, tuning |
| 21 | Winning a Kaggle Competition | **Live Kaggle Entry** | Compete for real. | Current Kaggle Playground Series competition | Submission + write-up on validation strategy and ensembling | Validation, target encoding, stacking |

### Capstones

#### Capstone 1 — Prediction Service in Production (after courses 1–12)
- **Goal:** take one of your Part 1–2 models from notebook to a running service.
- **Build:** training script → saved model → FastAPI endpoint → Docker image → deployed on AWS (Lambda container or ECS) → request logging and a simple drift check.
- **Shows:** that you can ship a model, not just train one.

#### Capstone 2 — Document Q&A Assistant (after courses 13–15)
- **Goal:** answer questions about a large public text collection, with sources.
- **Suggested data:** SEC 10-K filings or a Wikipedia subset.
- **Build:** chunking → embeddings → vector store → retrieval → LLM answer with citations → evaluation set of questions to measure answer quality.
- **Shows:** embeddings, RAG and evaluation — the gaps the DataCamp track leaves.

#### Capstone 3 — Self-Retraining Pipeline (after courses 16–21)
- **Goal:** a model that retrains on fresh data and only replaces the live version if it's better.
- **Build:** scheduled data pull → Spark or pandas features → training with experiment tracking (MLflow) → model registry → automatic comparison with the live model → deploy if better.
- **Shows:** MLOps: tracking, versioning, automated retraining.

### Portfolio checklist
- [ ] 21 course projects, each in its own repo with a README
- [ ] Shared `mlkit` helper package
- [ ] 3 capstones, at least 2 deployed with a public demo or API
- [ ] One portfolio page linking everything, with a one-line result for each project

---

## Notes for building my own version of this curriculum

- **Library coverage:** scikit-learn (most courses), SciPy, XGBoost, pandas, nltk, gensim, spaCy, Hugging Face transformers, PyTorch, TorchMetrics, scikit-image, PySpark, Hyperopt, TPOT.
- **Repeated topics across courses** (good candidates to teach once and reuse): train/test split and cross-validation (courses 1, 4, 11, 12, 21); grid/random search (1, 4, 5, 11, 12, 20, 21); PCA (2, 7, 8); tf-idf and text vectorizing (2, 6, 8, 10, 13, 15); k-means and hierarchical clustering (2, 6); encoding categorical data (1, 5, 8, 10, 21).
- **Gaps for an AI/agentic focus:** no LLM fine-tuning, embeddings/vector databases, RAG, prompt engineering, attention/transformer internals, MLOps or deployment. Deep learning is two courses.
- **Page inconsistencies spotted:** Linear Classifiers lists 45 exercises but its outline shows 44; Preprocessing lists 70 exercises but its outline shows 62; spaCy and Feature Engineering for NLP say Intermediate in the header and advanced in the FAQ.
