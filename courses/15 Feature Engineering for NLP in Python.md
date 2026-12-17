# Course 15 — Feature Engineering for NLP in Python

*Part 3: Natural language processing · My version of DataCamp's "Feature Engineering for NLP in Python"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Courses 13 and 14 (spaCy), and Course 10 (feature engineering) |
| You'll use | spaCy, scikit-learn, pandas, NumPy, matplotlib |
| You'll finish with | A book recommender built on description similarity, in its own Git repo |

---

## How to use this course

Same structure as before. Courses 13 and 14 were about understanding and extracting from text. This course is about turning text into **features for machine-learning models**: simple statistics, readability, linguistic counts, n-grams and tf-idf — and using those vectors for **classification** and **similarity-based recommendation**.

### Setup

```bash
pip install spacy scikit-learn pandas numpy matplotlib
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md
```

### Data

- Short social-media posts and product descriptions written in the lessons.
- A **generated set of 800 product reviews** for the n-gram chapter. It's built from varied phrases with negations, mixed opinions and 8% label noise so it isn't trivially easy — but it's still synthetic; the project uses real data. Generating data also lets you experiment freely with size and difficulty.
- A small catalog of made-up talks and films for the recommenders.

### Learning goals

By the end of this course you can:

- Compute basic text features: lengths, counts, hashtags and mentions.
- Calculate **readability scores** (Flesch reading ease, Flesch–Kincaid grade, Gunning fog) and explain what they measure.
- Build features from **POS tags** and **named entities**.
- Use **bag of words** and **n-grams**, control vocabulary size, and train a **Naive Bayes** classifier.
- Build **tf-idf** vectors, compute **cosine similarity** efficiently, and build **content-based recommenders**.
- Use **word vectors** as an alternative representation.

---

# Chapter 1 — Basic Features and Readability Scores

### 1.1 Numbers from text

Machine-learning models need numeric features. Before any word counting, simple **statistics** of a text can be surprisingly predictive: spam is often short and full of capitals and links; formal documents have long words and sentences.

```python
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

posts = pd.DataFrame({"text": [
    "Loving the new #Pulse headphones from @AcmeAudio!!! Best purchase this year #music #tech",
    "Our quarterly report is now available. Revenue grew 12% year over year.",
    "@support my order still hasn't arrived. Third time asking. #fail",
    "WIN A FREE PHONE!!! Click the link NOW #giveaway #free #win",
    "Reading about transformer architectures this weekend. Fascinating stuff.",
    "Can't believe the game last night 😂 #overtime @CityFC",
    "Reminder: the office will be closed on Monday for the public holiday.",
    "Who else is hyped for the launch?? #launchday #AcmeX @AcmeRobotics @techreview",
]})
```

### 1.2 Character and word counts

```python
features = pd.DataFrame({
    "n_chars": posts["text"].str.len(),
    "n_words": posts["text"].str.split().str.len(),
})
features["avg_word_len"] = (posts["text"].str.replace(r"\s+", "", regex=True).str.len()
                            / features["n_words"])
print(features.round(2))
```

`str.len()` counts every character, including spaces; for average word length we remove whitespace first so spaces don't inflate it.

### 1.3 Special features: hashtags, mentions, capitals, punctuation

```python
features["n_hashtags"] = posts["text"].str.count(r"#\w+")
features["n_mentions"] = posts["text"].str.count(r"@\w+")
features["n_exclaim"] = posts["text"].str.count("!")
features["caps_share"] = posts["text"].apply(lambda s: sum(c.isupper() for c in s) / max(sum(c.isalpha() for c in s), 1))
features["has_number"] = posts["text"].str.contains(r"\d").astype(int)
print(features.round(2))
```

- `#\w+` matches a "#" followed by one or more word characters — a hashtag.
- `caps_share` divides by the number of **letters**, not all characters, so punctuation doesn't dilute it.

The "WIN A FREE PHONE" post stands out on capitals, exclamation marks and hashtags — exactly what a spam model would pick up.

To list the hashtags themselves (for topic analysis), use `findall`:

```python
print(posts["text"].str.findall(r"#\w+").explode().str.lower().value_counts().head())
```

### 1.4 Readability tests

**Readability scores** estimate how hard a text is to read, from sentence length and word length (measured in syllables). They're used to check public information, contracts, medical leaflets and teaching material — and as features: a news site's clickbait and its long-form journalism differ sharply in readability.

| Score | Formula | Reading |
|---|---|---|
| **Flesch reading ease** | 206.835 − 1.015 × (words/sentences) − 84.6 × (syllables/words) | 0–100+; **higher = easier** (60–70 is plain English) |
| **Flesch–Kincaid grade** | 0.39 × (words/sentences) + 11.8 × (syllables/words) − 15.59 | U.S. school grade needed |
| **Gunning fog** | 0.4 × (words/sentences + 100 × complex words/words) | years of education; "complex" = 3+ syllables |

Counting syllables exactly needs a pronunciation dictionary; a simple rule — count groups of vowels, with a few fixes — is accurate enough for these scores:

```python
def count_syllables(word):
    word = word.lower()
    word = re.sub(r"[^a-z]", "", word)
    if not word:
        return 0
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1                      # silent final 'e' (make, phone)
    return max(count, 1)

for w in ["cat", "phone", "readability", "simple", "beautiful", "the"]:
    print(w, count_syllables(w))
```

Now the scores:

```python
def text_stats(text):
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z']+", text)
    syllables = [count_syllables(w) for w in words]
    n_sent, n_words = max(len(sentences), 1), max(len(words), 1)
    complex_words = sum(s >= 3 for s in syllables)
    return n_sent, n_words, sum(syllables), complex_words

def readability(text):
    n_sent, n_words, n_syll, n_complex = text_stats(text)
    wps, spw = n_words / n_sent, n_syll / n_words
    return {
        "flesch_ease": 206.835 - 1.015 * wps - 84.6 * spw,
        "fk_grade": 0.39 * wps + 11.8 * spw - 15.59,
        "gunning_fog": 0.4 * (wps + 100 * n_complex / n_words),
    }

samples = {
    "children's story": "The dog ran to the park. He saw a red ball. He was very happy.",
    "news": "The city council approved a new budget on Tuesday, increasing funding for public transport by ten percent.",
    "academic": ("Contemporary epistemological frameworks necessitate a comprehensive reconsideration of "
                 "methodological assumptions underlying quantitative experimentation."),
}
print(pd.DataFrame({k: readability(v) for k, v in samples.items()}).T.round(1))
```

The children's story scores highest on reading ease and lowest on grade level; the academic sentence scores far below zero on reading ease — that's allowed and just means "very hard". For production use, the `textstat` package implements dozens of these scores with a proper syllable dictionary.

Keep their limits in mind: readability formulas only see sentence and word **length**. "The cat sat" and "Ennui gripped the vizier" score almost the same despite very different difficulty, and none of them knows whether a text makes sense.

### Chapter 1 exercises

**Exercise 1.1 — Feature function.** Write `basic_features(series)` that returns a DataFrame with every feature from 1.2–1.3 for any Series of texts, and add a `n_urls` feature (count of `http://` or `https://` links). Test it on the posts plus two posts of your own that contain links.

**Exercise 1.2 — Check the syllable counter.** Compare `count_syllables` with the correct counts for these words: `["queue", "rhythm", "create", "business", "people", "table", "every", "doesn't", "fire", "naive"]` (correct: 1, 2, 2, 2, 2, 2, 3, 2, 1, 2). Which rules fail? Improve the function for at least two of them without breaking the earlier examples.

**Exercise 1.3 — Readability across sources.** Write or paste three paragraphs: a product description, a legal-style terms-and-conditions paragraph, and a social-media post. Compute all three scores. Do they rank the texts the way you'd expect? Which score seems most useful?

### Chapter 1 quiz

1. Why divide by letters rather than characters when computing the share of capitals?
2. Which inputs do readability formulas use?
3. In Flesch reading ease, does a higher score mean easier or harder text?
4. What counts as a "complex word" in the Gunning fog index?
5. Name one limitation of readability scores.

### Chapter 1 solutions

**Exercise 1.1**

```python
def basic_features(texts):
    texts = pd.Series(texts)
    f = pd.DataFrame({"n_chars": texts.str.len(), "n_words": texts.str.split().str.len()})
    f["avg_word_len"] = texts.str.replace(r"\s+", "", regex=True).str.len() / f["n_words"].clip(lower=1)
    f["n_hashtags"] = texts.str.count(r"#\w+")
    f["n_mentions"] = texts.str.count(r"@\w+")
    f["n_exclaim"] = texts.str.count("!")
    f["caps_share"] = texts.apply(lambda s: sum(c.isupper() for c in s) / max(sum(c.isalpha() for c in s), 1))
    f["has_number"] = texts.str.contains(r"\d").astype(int)
    f["n_urls"] = texts.str.count(r"https?://\S+")
    return f

extra = ["Our new blog post is live: https://example.com/blog/launch #news",
         "Deals today only http://bit.ly/x1 and https://shop.example.com/sale!!!"]
print(basic_features(pd.concat([posts["text"], pd.Series(extra)], ignore_index=True)).tail(3).round(2))
```

*Why:* `https?` means "http" with an optional "s"; `\S+` takes everything up to the next space. `clip(lower=1)` guards against dividing by zero for empty texts. A function like this, kept in a module, can become a `FunctionTransformer` in a pipeline (Course 8).

**Exercise 1.2**

```python
truth = {"queue": 1, "rhythm": 2, "create": 2, "business": 2, "people": 2,
         "table": 2, "every": 3, "doesn't": 2, "fire": 1, "naive": 2}
for w, n in truth.items():
    got = count_syllables(w)
    print(f"{w:>8}: got {got}, correct {n} {'✗' if got != n else ''}")

def count_syllables_v2(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    count = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and count > 1:
        count -= 1
    if word.lower().endswith("n't"):
        count += 1                                    # doesn't, isn't: "n't" adds a syllable
    if re.search(r"[aeiou][aeiou]", w) and w in {"naive", "create", "react"}:
        count += 1                                    # known two-vowel splits
    return max(count, 1)

for w, n in truth.items():
    print(f"{w:>8}: v2 {count_syllables_v2(w)}, correct {n}")
```

*Why:* vowel-group counting fails on vowel pairs pronounced separately ("cre-ate", "na-ive"), "-n't" contractions, words like "rhythm" whose only vowel is "y", and silent letters ("bus-i-ness" is said "biz-ness"). Version 2 fixes three of them; "rhythm" and "business" are still wrong. Every fix is a special case — which is why real tools use a pronunciation dictionary and only fall back to rules for unknown words. For readability *features*, small syllable errors average out over a paragraph.

**Exercise 1.3** — example approach:

```python
texts3 = {
    "product": "These wireless headphones deliver rich sound and up to 30 hours of battery. Fold them flat for travel.",
    "terms": ("Notwithstanding any provision herein to the contrary, the licensee shall indemnify the licensor "
              "against all liabilities arising from unauthorized utilization of the proprietary materials."),
    "social": "omg the new headphones are SO good 😍 battery lasts forever lol",
}
print(pd.DataFrame({k: readability(v) for k, v in texts3.items()}).T.round(1))
```

*Why:* the legal paragraph comes out hardest on all three scores, as expected. The surprise is that the product description scores *easier* than the casual social post (Flesch about 69 vs. 65): the post is one long "sentence" with no full stop, which the formulas read as hard. Grade-level scores (Flesch–Kincaid, fog) are easiest to explain to non-specialists ("needs a college reading level"). Social posts break the formulas' assumptions (no full stops, emoji), so treat their scores with caution.

**Quiz answers**

1. So spaces, digits and punctuation don't dilute the share.
2. Counts of sentences, words and syllables (and complex words for fog).
3. Easier.
4. A word with three or more syllables.
5. Any one of: they only measure length, not meaning or vocabulary difficulty; syllable counting is approximate; they assume normal sentences and punctuation.

---

# Chapter 2 — Text Preprocessing, POS Tagging and NER

### 2.1 A spaCy cleaning function

Course 13 covered tokenizing, lemmatizing and stop words. Here's a reusable version for feature engineering, with `nlp.pipe` for speed:

```python
import numpy as np
import pandas as pd
import spacy

nlp = spacy.load("en_core_web_sm")

def clean_texts(texts, keep={"not", "no", "never"}):
    out = []
    for doc in nlp.pipe(texts, disable=["parser", "ner"]):
        out.append(" ".join(t.lemma_.lower() for t in doc
                            if t.is_alpha and (not t.is_stop or t.lower_ in keep)))
    return out

blurbs = [
    "The Pulse Pro headphones were launched in Berlin by Acme Audio on Monday.",
    "I absolutely LOVED these! Not cheap, but worth it.",
    "Shares of Acme Robotics rose 4% after the company announced a $2 billion contract with NASA.",
]
for raw, clean in zip(blurbs, clean_texts(blurbs)):
    print(f"{raw}\n   → {clean}")
```

Lemmatization needs the tagger, so we only disable the parser and NER here.

### 2.2 POS tags as features

Counts of parts of speech capture **style**: news articles are heavy on proper nouns; opinion pieces on adjectives and pronouns; instructions on verbs.

```python
def pos_profile(texts):
    rows = []
    for doc in nlp.pipe(texts, disable=["ner"]):
        n = max(sum(not t.is_punct for t in doc), 1)
        counts = pd.Series([t.pos_ for t in doc if not t.is_punct]).value_counts()
        rows.append({p: counts.get(p, 0) / n for p in ["NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "NUM"]})
    return pd.DataFrame(rows)

print(pos_profile(blurbs).round(2))
```

Using **shares** (count ÷ number of words) rather than raw counts makes texts of different lengths comparable.

A classic example: one study of fake vs. real news found fake headlines used more proper nouns and fewer function words. You can test ideas like that cheaply with POS features.

### 2.3 Named entities as features

How many people, organizations, places or money amounts a text mentions says a lot about what kind of text it is:

```python
def entity_counts(texts, labels=("PERSON", "ORG", "GPE", "MONEY", "DATE", "PERCENT")):
    rows = []
    for doc in nlp.pipe(texts):
        counts = pd.Series([e.label_ for e in doc.ents]).value_counts()
        rows.append({lab: int(counts.get(lab, 0)) for lab in labels})
    return pd.DataFrame(rows)

print(entity_counts(blurbs))
```

The financial sentence is full of ORG, MONEY and PERCENT; the review should have none — though the small model tags the shouted "LOVED" as an ORG, a reminder that NER trained on news makes mistakes on informal text. A text classifier can use such counts alongside word features.

### 2.4 Combining features

Build one feature table from several sources, ready for any model:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

texts = blurbs + ["Great value for money, the battery lasts all day.",
                  "Acme Robotics hired 300 engineers in Austin last year."]
cleaned = clean_texts(texts)
tfidf = TfidfVectorizer().fit(cleaned)
X_words = tfidf.transform(cleaned)
X_extra = pd.concat([pos_profile(texts), entity_counts(texts)], axis=1)

X_all = hstack([X_words, csr_matrix(X_extra.to_numpy(dtype=float))]).tocsr()
print("Word features:", X_words.shape[1], " extra:", X_extra.shape[1], " total:", X_all.shape[1])
```

`hstack` joins sparse matrices side by side; `csr_matrix` converts the dense extra features so they can be joined. In a real project, do this inside a `ColumnTransformer` with `FunctionTransformer`s (Course 8) so everything is fitted on training data only — Exercise 2.3.

### Chapter 2 exercises

**Exercise 2.1 — Proper nouns in headlines.** Write ten headlines of each of two kinds — hard news ("Central bank raises rates to 5%") and celebrity/clickbait ("You won't believe what this star did next"). Compare their average proper-noun share, pronoun share and number of entities. Which feature separates them best?

**Exercise 2.2 — Lemma vs. stem features.** Using the posts from Chapter 1, compare the vocabulary size after (a) lower-casing only, (b) lemmatizing with spaCy, (c) stemming with NLTK's `PorterStemmer` (no downloads needed). Print five words where the stem and the lemma differ.

**Exercise 2.3 — A pipeline with linguistic features.** Wrap `pos_profile` and `entity_counts` in `FunctionTransformer`s and build a `ColumnTransformer` that applies tf-idf to the text and both linguistic feature sets to the same column. Fit it on the ten headlines from 2.1 and print the output shape.

> Hint: a `ColumnTransformer` can send the same column to several transformers: `[("words", TfidfVectorizer(), "text"), ("pos", FunctionTransformer(...), "text"), ...]`. The functions receive a Series, so convert with `.tolist()` inside them if needed.

### Chapter 2 quiz

1. Why use shares rather than raw counts for POS features?
2. Which pipeline components can you disable when you only need lemmas?
3. Give an example where entity counts would help a classifier.
4. What does `hstack` do?
5. Why should linguistic feature extraction live inside a pipeline?

### Chapter 2 solutions

**Exercise 2.1** — example approach:

```python
news = ["Central bank raises rates to 5%", "Germany and France sign energy deal in Brussels",
        "Apple reports record revenue for third quarter", "Floods force thousands to evacuate in Bangladesh",
        "Senate passes infrastructure bill after long debate", "Toyota recalls 1 million vehicles in Japan",
        "WHO warns of new flu strain in Asia", "Unemployment falls to 3.6% in March",
        "Microsoft completes $69 billion Activision purchase", "Paris marathon draws 50,000 runners"]
clickbait = ["You won't believe what this star did next", "This one trick will change your life",
             "She thought it was a normal day until this happened", "We tried it so you don't have to",
             "Here's why everyone is talking about it", "They had no idea what was coming",
             "This is the best thing you'll see today", "What happened next will shock you",
             "I can't stop laughing at this", "He said it, and nobody expected it"]
for name, group in [("news", news), ("clickbait", clickbait)]:
    pp = pos_profile(group)
    ec = entity_counts(group).sum(axis=1)
    print(f"{name:>9}: PROPN {pp['PROPN'].mean():.2f}  PRON {pp['PRON'].mean():.2f}  entities/headline {ec.mean():.1f}")
```

*Why:* hard news is packed with proper nouns and entities; clickbait leans on pronouns ("you", "this", "she") and has almost no named entities. Either feature alone separates these two groups well — and with real data you'd confirm that with cross-validation, not by eye.

**Exercise 2.2**

```python
from nltk.stem import PorterStemmer
posts = pd.DataFrame({"text": [
    "Loving the new #Pulse headphones from @AcmeAudio!!! Best purchase this year #music #tech",
    "Our quarterly report is now available. Revenue grew 12% year over year.",
    "@support my order still hasn't arrived. Third time asking. #fail",
    "WIN A FREE PHONE!!! Click the link NOW #giveaway #free #win",
    "Reading about transformer architectures this weekend. Fascinating stuff.",
]})
stemmer = PorterStemmer()
words = [t for doc in nlp.pipe(posts["text"], disable=["parser", "ner"]) for t in doc if t.is_alpha]
lower = {t.lower_ for t in words}
lemma = {t.lemma_.lower() for t in words}
stem = {stemmer.stem(t.lower_) for t in words}
print("lower-case:", len(lower), " lemmas:", len(lemma), " stems:", len(stem))
diffs = [(t.lower_, t.lemma_.lower(), stemmer.stem(t.lower_)) for t in words
         if t.lemma_.lower() != stemmer.stem(t.lower_)]
print(diffs[:5])
```

*Why:* on these five short posts all three vocabularies have the same size (44) — almost no word appears in two different forms, so there's nothing to merge. The printed pairs still show how the two methods differ: stems are chopped ("purchas", "avail") while lemmas stay readable. On a real corpus, both shrink the vocabulary noticeably, stemming usually a little more. Readable lemmas matter when you want to inspect features or explain a model.

**Exercise 2.3**

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

def pos_features(frame):
    return pos_profile(frame.iloc[:, 0].tolist())        # frame is a one-column DataFrame

def entity_features(frame):
    return entity_counts(frame.iloc[:, 0].tolist())

frame = pd.DataFrame({"text": news + clickbait})
features_ct = ColumnTransformer([
    ("words", TfidfVectorizer(), "text"),
    ("pos", FunctionTransformer(pos_features), ["text"]),
    ("ents", FunctionTransformer(entity_features), ["text"]),
])
out = features_ct.fit_transform(frame)
print(out.shape)
```

*Why:* the tf-idf vectorizer gets the column as a plain string (`"text"`), because text vectorizers expect a 1-D column. The `FunctionTransformer`s get `["text"]` — a one-column DataFrame — so the helper functions take its first column with `iloc[:, 0]`. Mixing up those two input types is one of the most common pipeline bugs. Named functions (not lambdas) also let you save the fitted transformer with `joblib`.

**Quiz answers**

1. So texts of different lengths are comparable.
2. The parser and NER (keep the tagger and lemmatizer).
3. For example, separating financial news (many ORG, MONEY, PERCENT) from product reviews (few entities).
4. Joins sparse matrices side by side, column-wise.
5. So the same steps are applied to new data, and anything learned (like vocabularies) comes from training data only.

---

# Chapter 3 — N-Gram Models

### 3.1 A dataset to experiment with

We'll generate 800 product reviews from varied phrases, including negations and mixed opinions, then flip 8% of labels to simulate noisy real-world labels:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

rng = np.random.default_rng(42)
products = ["headphones", "blender", "laptop", "kettle", "phone", "speaker", "camera", "vacuum"]
pos_phrases = ["works great", "really love it", "excellent quality", "very easy to use", "worth the money",
               "battery lasts forever", "super fast delivery", "highly recommend", "sound is amazing",
               "looks beautiful", "best purchase this year", "exceeded my expectations"]
neg_phrases = ["stopped working", "complete waste of money", "very poor quality", "hard to set up",
               "broke after a week", "battery dies quickly", "arrived damaged", "would not recommend",
               "sound is awful", "feels cheap", "customer service ignored me", "returned it immediately"]
negated_pos = ["not great", "not worth the money", "not easy to use", "not very good"]
negated_neg = ["not bad at all", "never had a problem", "not disappointed", "no complaints"]
fillers = ["I bought this", "After a month", "Overall", "Honestly", "For the price", "My wife says",
           "Compared to my old one", "Out of the box"]

def make_review(label):
    good, bad = (pos_phrases, neg_phrases) if label == 1 else (neg_phrases, pos_phrases)
    negs = negated_neg if label == 1 else negated_pos
    parts = [rng.choice(fillers), f"the {rng.choice(products)}"]
    parts += list(rng.choice(good, size=rng.integers(1, 3), replace=False))
    if rng.random() < 0.35:
        parts.append(rng.choice(negs))
    if rng.random() < 0.3:
        parts.append("but " + rng.choice(bad))                 # mixed opinion
    return " ".join(parts) + "."

labels = rng.integers(0, 2, size=800)
reviews = [make_review(lab) for lab in labels]
noisy = labels.copy()
flip = rng.random(800) < 0.08
noisy[flip] = 1 - noisy[flip]

data = pd.DataFrame({"text": reviews, "label": noisy})
print(data.head())
print(data["label"].value_counts())
```

The generated reviews are simple, but they contain the features that make sentiment hard: negations ("not great"), mixed opinions ("…but feels cheap"), and mislabeled examples.

### 3.2 Bag of words, again — and its size

```python
vec = CountVectorizer()
X = vec.fit_transform(data["text"])
print("Documents x vocabulary:", X.shape)
print("Share of non-zero cells:", round(X.nnz / (X.shape[0] * X.shape[1]), 3))
```

Even 800 short reviews give dozens of columns; real corpora give tens of thousands. `X.nnz` counts the non-zero entries — most cells are empty, which is why sparse storage matters.

### 3.3 Naive Bayes for text

**Multinomial Naive Bayes** is a classic text classifier. It estimates, for each class, how likely each word is, then combines those per-word probabilities for a document — "naively" assuming words appear independently of each other. Despite that unrealistic assumption, it works well on word counts: it's fast, needs little data, and makes a strong baseline.

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline

X_train, X_test, y_train, y_test = train_test_split(data["text"], data["label"], test_size=0.25,
                                                    random_state=0, stratify=data["label"])
nb = make_pipeline(CountVectorizer(), MultinomialNB()).fit(X_train, y_train)
print("Test accuracy:", round(nb.score(X_test, y_test), 3))

clf = nb[-1]
words = nb[0].get_feature_names_out()
log_ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
ranked = pd.Series(log_ratio, index=words).sort_values()
print("Most negative:", ranked.head(6).index.tolist())
print("Most positive:", ranked.tail(6).index.tolist())
```

`feature_log_prob_` holds the log-probability of each word in each class; the difference shows which words push toward positive or negative. Notice that "not" alone is ambiguous: it appears in "not great" (negative) and "not bad at all" (positive).

### 3.4 N-grams

An **n-gram** is a sequence of n consecutive words: "not" is a unigram, "not great" a bigram, "not worth the" a trigram. Adding n-grams lets a word-count model see short phrases — and so tell "not great" from "great".

```python
for ngram in [(1, 1), (1, 2), (1, 3)]:
    pipe = make_pipeline(CountVectorizer(ngram_range=ngram), MultinomialNB())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    acc = cross_val_score(pipe, data["text"], data["label"], cv=skf).mean()
    n_feats = CountVectorizer(ngram_range=ngram).fit(data["text"]).vocabulary_.__len__()
    print(f"ngram_range={ngram}: {n_feats:>5} features, CV accuracy {acc:.3f}")
```

Bigrams improve accuracy clearly by catching negations and phrases. Trigrams help a little more here — the generated phrases are three or four words long — but triple the number of features. On real text, the gain from trigrams is usually smaller still. Since 8% of labels are flipped, accuracy can't go much above about 92% whatever the model.

### 3.5 Controlling dimensionality

N-grams multiply the vocabulary. Keep it manageable:

```python
vec_big = CountVectorizer(ngram_range=(1, 3))
vec_small = CountVectorizer(ngram_range=(1, 3), min_df=5, max_features=500)
print("Unrestricted:", len(vec_big.fit(data["text"]).vocabulary_))
print("min_df=5, max_features=500:", len(vec_small.fit(data["text"]).vocabulary_))

pipe = make_pipeline(vec_small, MultinomialNB())
print("CV accuracy:", cross_val_score(pipe, data["text"], data["label"],
                                      cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean().round(3))
```

Dropping rare n-grams (which appear too seldom to learn from reliably) makes models smaller and faster, often at little cost. Here it costs something: 0.879 against 0.897 for all 1,843 features — about the bigram model's score. Check the trade-off with cross-validation rather than assuming it's free.

### Chapter 3 exercises

**Exercise 3.1 — Make it harder.** Regenerate the data with 20% label noise and with `"but " + bad` mixed opinions in 60% of reviews. How do unigram and bigram accuracy change? What's the best accuracy you could expect with 20% noise?

> Hint: change the probability in `if rng.random() < 0.3:` and the `0.08` noise rate; reset `rng = np.random.default_rng(42)` first so the run is repeatable.

**Exercise 3.2 — Naive Bayes vs. logistic regression.** Compare `MultinomialNB` and `LogisticRegression(max_iter=2000)` with unigrams+bigrams, using 5-fold CV, on training sets of 50, 100, 200, 400 and all 600 training reviews. Plot accuracy against training size. Which does better with little data?

```python
from sklearn.linear_model import LogisticRegression

sizes = [50, 100, 200, 400, 600]
for name, model in [("NB", MultinomialNB()), ("LogReg", LogisticRegression(max_iter=2000))]:
    accs = []
    for n in sizes:
        # TODO: fit on the first n training reviews, score on X_test
        pass
```

**Exercise 3.3 — Which n-grams matter?** For the bigram Naive Bayes model, list the ten bigrams with the largest positive and negative log ratios. Do any of them capture negation?

### Chapter 3 quiz

1. What does the "naive" in Naive Bayes refer to?
2. What's a bigram? Give an example from a review.
3. Why do n-grams help with negation?
4. What happens to the number of features as you go from unigrams to trigrams?
5. Why can't any model reach 100% accuracy on the generated data?

### Chapter 3 solutions

**Exercise 3.1**

```python
rng = np.random.default_rng(42)

def make_review_hard(label):
    good, bad = (pos_phrases, neg_phrases) if label == 1 else (neg_phrases, pos_phrases)
    negs = negated_neg if label == 1 else negated_pos
    parts = [rng.choice(fillers), f"the {rng.choice(products)}"]
    parts += list(rng.choice(good, size=rng.integers(1, 3), replace=False))
    if rng.random() < 0.35:
        parts.append(rng.choice(negs))
    if rng.random() < 0.6:
        parts.append("but " + rng.choice(bad))
    return " ".join(parts) + "."

labels_h = rng.integers(0, 2, size=800)
texts_h = [make_review_hard(lab) for lab in labels_h]
noisy_h = labels_h.copy()
flip_h = rng.random(800) < 0.20
noisy_h[flip_h] = 1 - noisy_h[flip_h]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for ngram in [(1, 1), (1, 2)]:
    acc = cross_val_score(make_pipeline(CountVectorizer(ngram_range=ngram), MultinomialNB()),
                          texts_h, noisy_h, cv=skf).mean()
    print(f"{ngram}: {acc:.3f}")
```

*Why:* with 20% of labels flipped, even a perfect reader would be scored wrong on about 20% of reviews, so ~80% is the ceiling. More mixed opinions make reviews genuinely ambiguous, and both models drop. Label quality limits every model — on real projects, cleaning labels often helps more than changing the algorithm.

**Exercise 3.2**

```python
from sklearn.linear_model import LogisticRegression

sizes = [50, 100, 200, 400, 600]
plt.figure()
for name, model in [("NB", MultinomialNB()), ("LogReg", LogisticRegression(max_iter=2000))]:
    accs = []
    for n in sizes:
        p = make_pipeline(CountVectorizer(ngram_range=(1, 2)), model).fit(X_train[:n], y_train[:n])
        accs.append(p.score(X_test, y_test))
    plt.plot(sizes, accs, "o-", label=name)
plt.xlabel("Training reviews"); plt.ylabel("Test accuracy"); plt.legend(); plt.show()
```

*Why:* Naive Bayes typically learns faster from very little data, because it estimates simple per-word probabilities; logistic regression often catches up or overtakes it with more data, because it can weigh correlated words properly. That's why Naive Bayes is a good first baseline on small text datasets.

**Exercise 3.3**

```python
nb2 = make_pipeline(CountVectorizer(ngram_range=(2, 2)), MultinomialNB()).fit(X_train, y_train)
words2 = nb2[0].get_feature_names_out()
ratio2 = pd.Series(nb2[-1].feature_log_prob_[1] - nb2[-1].feature_log_prob_[0], index=words2).sort_values()
print("Negative:", ratio2.head(10).index.tolist())
print("Positive:", ratio2.tail(10).index.tolist())
```

*Why:* `ngram_range=(2, 2)` keeps bigrams only, so the list isn't crowded by single words. "not very" (from "not very good") leans negative, while "not bad", "at all", "never had" and "no complaints" lean positive — the negated phrases unigrams couldn't capture. You'll also see bigrams that span phrase boundaries ("good but", "up not"): artifacts of how the reviews were stitched together, but genuinely informative, because "but" signals a turn in opinion.

**Quiz answers**

1. The assumption that words occur independently of each other within a class.
2. A pair of consecutive words, e.g. "not great".
3. They keep the negating word together with the word it negates, so "not great" becomes its own feature.
4. It grows a lot — each extra n adds many more combinations.
5. 8% of labels were deliberately flipped, so some "correct" answers are wrong.

---

# Chapter 4 — TF-IDF and Similarity Scores

### 4.1 TF-IDF vectors

**TF-IDF** (Courses 2, 10 and 13) weights words that are frequent in a document but rare across the collection. scikit-learn computes it as term frequency × (log of inverse document frequency + 1), then normalizes each document's vector to length 1.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel

talks = pd.DataFrame({
    "title": ["The future of electric cars", "How batteries will power the grid", "Why sleep matters",
              "The science of habits", "Inside the race for self-driving cars", "Ocean plastic and what to do about it",
              "Building habits that last", "The hidden life of trees", "Solar power for everyone",
              "What dreams tell us about the brain", "Saving the coral reefs", "The psychology of motivation"],
    "description": [
        "Electric vehicles are getting cheaper and their batteries last longer. What changes when every car is electric?",
        "Grid-scale batteries can store solar and wind energy for the night. Here is how the power grid is changing.",
        "Sleep repairs the brain and body. Missing it harms memory, mood and health.",
        "Habits are loops of cue, routine and reward. Understanding the loop helps you change your behavior.",
        "Self-driving cars use sensors and machine learning to navigate roads. How close are we to driverless taxis?",
        "Millions of tons of plastic reach the ocean each year, harming fish, birds and coral.",
        "Small daily routines compound. Learn how to design habits and keep motivation when rewards are slow.",
        "Trees share water and nutrients through underground fungal networks in the forest.",
        "Rooftop solar panels and cheap batteries let households produce and store their own power.",
        "Dreams may help the brain process memory and emotion during sleep.",
        "Warming oceans bleach coral reefs. Scientists are breeding heat-resistant coral to save them.",
        "Motivation depends on goals, rewards and a sense of progress. Why do we keep going?",
    ],
})

tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(talks["description"])
print(X.shape)
print("Row lengths (all 1 after normalization):", np.sqrt(X.multiply(X).sum(axis=1)).A.ravel().round(3)[:4])
```

### 4.2 Cosine similarity

**Cosine similarity** measures the angle between two vectors: 1 means the same direction (same mix of words), 0 means no words in common. It ignores length, so a long and a short document on the same topic still score high.

```python
a, b = np.array([1, 2, 0]), np.array([2, 4, 0])
print("Same direction, different length:", a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

sim = cosine_similarity(X)
print(pd.DataFrame(sim, index=talks["title"], columns=talks["title"]).iloc[:4, :4].round(2))
```

For vectors already normalized to length 1 — as tf-idf vectors are by default — cosine similarity equals the plain **dot product**. `linear_kernel` computes dot products, skipping the normalization step, which makes it faster:

```python
import time
big = TfidfVectorizer().fit_transform(talks["description"].tolist() * 300)   # 3,600 documents
for name, fn in [("cosine_similarity", cosine_similarity), ("linear_kernel", linear_kernel)]:
    t0 = time.perf_counter()
    m = fn(big)
    print(f"{name:>17}: {time.perf_counter() - t0:.2f}s")
print("Same results:", np.allclose(cosine_similarity(big[:50]), linear_kernel(big[:50])))
```

### 4.3 A content-based recommender

Recommend items similar to one a user liked, based on their **content** (here, descriptions) — no other users' behavior needed:

```python
sim = linear_kernel(X, X)
index_of = pd.Series(talks.index, index=talks["title"])

def recommend(title, n=3):
    i = index_of[title]
    scores = pd.Series(sim[i], index=talks["title"]).drop(title)
    return scores.sort_values(ascending=False).head(n).round(3)

print(recommend("The science of habits"))
print(recommend("Solar power for everyone"))
```

"The science of habits" is matched with "Building habits that last" (shared word: "habits"), and solar with batteries and electric cars ("batteries", "power"). But look at the scores: for the habits talk, everything after the top match scores exactly 0 (those talks are listed in table order, not by relevance), and solar has only two non-zero matches.

That's the weakness: tf-idf needs **identical words**. "The science of habits" and "The psychology of motivation" are closely related, yet one says "reward" and the other "rewards" — different words to tf-idf, so their similarity is 0. Lemmatizing first (Chapter 2) would fix that case; word vectors fix many more.

### 4.4 Word vectors as an alternative

Word vectors (Course 13) let similar **meanings** match even without shared words. spaCy's medium model gives each document an averaged vector:

```python
import spacy
nlp = spacy.load("en_core_web_md")

doc_vecs = np.array([nlp(d).vector for d in talks["description"]])
sim_vec = cosine_similarity(doc_vecs)

def recommend_vec(title, n=3):
    i = index_of[title]
    return pd.Series(sim_vec[i], index=talks["title"]).drop(title).sort_values(ascending=False).head(n).round(3)

for title in ["Why sleep matters", "Ocean plastic and what to do about it"]:
    print(f"\n{title}\n  tf-idf:  {recommend(title).index.tolist()}\n  vectors: {recommend_vec(title).index.tolist()}")
```

Averaged vectors capture general topic and tone. Their scores are all fairly high (averaging blurs differences), so compare rankings rather than absolute values. Modern **sentence-embedding** models, trained specifically for similarity, do much better — they power the semantic search in Capstone 2.

### 4.5 A plot-based film recommender

The same tools work for any catalog with text. Combine title words, genres and plot into one text field — a simple way to weight what matters:

```python
films = pd.DataFrame({
    "title": ["Night Shift", "Red Planet Rising", "Summer in Lisbon", "The Last Witness",
              "Starfall", "Second Chances", "Cold Case Files", "Orbit"],
    "genre": ["crime thriller", "science fiction", "romance", "crime drama",
              "science fiction", "romance drama", "crime mystery", "science fiction thriller"],
    "plot": ["A detective hunts a killer through the city at night.",
             "Astronauts fight to survive after their ship crashes on Mars.",
             "Two strangers fall in love during a summer holiday.",
             "A lawyer protects the only witness to a murder.",
             "A pilot discovers an alien signal from deep space.",
             "A widower finds love again after years alone.",
             "Police reopen an unsolved murder from twenty years ago.",
             "A space station crew must stop a rogue satellite."],
})
films["soup"] = (films["genre"] + " ") * 2 + films["plot"]          # repeat genre to give it more weight
film_X = TfidfVectorizer(stop_words="english").fit_transform(films["soup"])
film_sim = linear_kernel(film_X, film_X)
film_index = pd.Series(films.index, index=films["title"])

def similar_films(title, n=2):
    i = film_index[title]
    return pd.Series(film_sim[i], index=films["title"]).drop(title).sort_values(ascending=False).head(n).round(3)

print(similar_films("Night Shift"))
print(similar_films("Orbit"))
```

Repeating the genre twice in the combined text (the "soup") doubles its term counts, so genre counts more than any single plot word — a quick, transparent way to weight fields.

### Chapter 4 exercises

**Exercise 4.1 — Bigram tf-idf.** Rebuild the talk recommender with `ngram_range=(1, 2)`. Do any recommendations change? Print the five highest-weighted terms for "Building habits that last" with both settings.

**Exercise 4.2 — Blend two similarities.** Create a combined score: `0.6 × tf-idf similarity + 0.4 × vector similarity`. Show recommendations for three talks. Then explain when you'd raise the weight of each part.

**Exercise 4.3 — Recommend from several liked items.** Write `recommend_for_user(liked_titles, n=3)` that averages the tf-idf vectors of all liked talks, finds the most similar talks, and excludes the ones already liked. Test with `["Why sleep matters", "The science of habits"]`.

```python
def recommend_for_user(liked_titles, n=3):
    idx = [index_of[t] for t in liked_titles]
    profile = np.asarray(X[idx].mean(axis=0))          # the user's average vector
    # TODO: similarity of profile to every talk (linear_kernel or cosine_similarity)
    # TODO: drop liked titles, return the top n
```

### Chapter 4 quiz

1. Why is cosine similarity preferred to straight-line distance for comparing documents?
2. When are cosine similarity and the dot product the same?
3. What's a content-based recommender, and what does it not need?
4. What's the main weakness of tf-idf similarity?
5. Why repeat the genre in the film "soup"?

### Chapter 4 solutions

**Exercise 4.1**

```python
tf2 = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X2 = tf2.fit_transform(talks["description"])
sim2 = linear_kernel(X2, X2)
i = index_of["Building habits that last"]
print("Recommendations (1,2):", pd.Series(sim2[i], index=talks["title"]).drop("Building habits that last")
      .sort_values(ascending=False).head(3).index.tolist())
for name, vec, mat in [("unigrams", tfidf, X), ("uni+bigrams", tf2, X2)]:
    row = pd.Series(mat[i].toarray().ravel(), index=vec.get_feature_names_out())
    print(name, row.nlargest(5).round(3).to_dict())
```

*Why:* bigrams add phrase features ("daily routines", "design habits"), but with short descriptions they rarely appear in two documents, so recommendations barely change. Bigrams pay off with longer texts where phrases repeat.

**Exercise 4.2**

```python
blend = 0.6 * sim + 0.4 * sim_vec
for title in ["Why sleep matters", "Saving the coral reefs", "The psychology of motivation"]:
    i = index_of[title]
    top = pd.Series(blend[i], index=talks["title"]).drop(title).sort_values(ascending=False).head(3)
    print(title, "→", top.index.tolist())
```

*Why:* tf-idf rewards specific shared terms (good when exact topics matter: "coral" should find "coral"); vectors reward general relatedness (good when wording varies). Raise the tf-idf weight for catalogs with precise vocabulary (legal, medical, technical); raise the vector weight for casual, varied writing. Tune the weight against real user clicks if you have them.

**Exercise 4.3**

```python
def recommend_for_user(liked_titles, n=3):
    idx = [index_of[t] for t in liked_titles]
    profile = np.asarray(X[idx].mean(axis=0))
    scores = pd.Series(cosine_similarity(profile, X).ravel(), index=talks["title"])
    return scores.drop(liked_titles).sort_values(ascending=False).head(n).round(3)

print(recommend_for_user(["Why sleep matters", "The science of habits"]))
```

*Why:* averaging the liked items builds a **user profile** in the same space as the items. The averaged vector is no longer length 1, so `cosine_similarity` (which normalizes) is used rather than `linear_kernel`. Recommendations now mix both interests — dreams and the brain (from the sleep talk) and building habits (from the habits talk). Only those two score above zero, though: tf-idf still needs shared words.

**Quiz answers**

1. It compares the mix of words regardless of document length.
2. When both vectors have length 1 (as tf-idf rows do by default).
3. A recommender that matches items by their content; it doesn't need data about other users' behavior.
4. It only matches shared words, missing related items worded differently.
5. To give genre more weight than individual plot words.

---

# Course project — Book Recommender

### The brief

A small online bookshop wants **"more like this"** recommendations on every book page, and a short reading-difficulty label for each book. They have titles, authors, genres and descriptions — but no purchase history yet.

### Data

**CMU Book Summary Dataset** (about 16,500 plot summaries with titles, authors, publication dates and genres, from Wikipedia), or a Goodreads books dataset with descriptions from Kaggle.

### Steps

1. **Repo and README** (`book-recommender`), problem statement first.
2. **Clean.** Parse the genre field (stored as JSON in the CMU dataset), drop books without summaries, remove duplicates.
3. **Basic features.** Length, average word length and the three readability scores for each summary. Create a difficulty label ("easy", "medium", "hard") from Flesch–Kincaid grade bins, and sanity-check it on books you know.
4. **Linguistic features.** POS shares and entity counts per summary (spaCy with `nlp.pipe`). Which genres stand out?
5. **TF-IDF.** On cleaned, lemmatized summaries, with `min_df`, `max_df` and bigrams. Report vocabulary size.
6. **Recommender v1.** `linear_kernel` similarity on tf-idf; `similar_books(title, n=5)`.
7. **Recommender v2.** Add genres and author to a weighted "soup"; compare recommendations for ten books you know.
8. **Recommender v3.** spaCy document vectors (or a sentence-embedding model from the Hub, as a stretch) blended with tf-idf.
9. **Evaluate.** Without purchase data, use a proxy: for each book, is the top recommendation from the **same genre**? Compute that rate for v1–v3, and also judge 20 cases by hand.
10. **README** for the shop owner: how recommendations are made, example results, the difficulty label, and limitations.

### What "done" looks like

| Area | Done when… |
|---|---|
| Features | Readability, POS and entity features computed for all books |
| Difficulty label | Defined from readability bins and sanity-checked |
| Recommenders | Three versions, each with a function and examples |
| Evaluation | Same-genre rate for all versions plus 20 hand-judged cases |
| Speed | Similarity computed efficiently (sparse tf-idf, `linear_kernel`) |
| README | Written for a non-technical shop owner |

### Stretch goals

- **Classify genre** from the summary with tf-idf + Naive Bayes or logistic regression; compare with adding readability and POS features.
- For the full 16,500 × 16,500 similarity matrix, compute only each book's top-10 neighbors in chunks to save memory.
- Build "recommend for a user" from several liked books (Exercise 4.3) and a tiny web page to try it.

---

# Cheat sheet

```python
# Basic features
s.str.len(); s.str.split().str.len(); s.str.count(r"#\w+"); s.str.count(r"@\w+"); s.str.count(r"https?://\S+")

# Readability (syllables approximate)
flesch_ease = 206.835 - 1.015 * words/sents - 84.6 * syllables/words
fk_grade    = 0.39 * words/sents + 11.8 * syllables/words - 15.59
fog         = 0.4 * (words/sents + 100 * complex_words/words)

# Linguistic features with spaCy
for doc in nlp.pipe(texts, disable=["parser"]): [t.pos_ for t in doc], [e.label_ for e in doc.ents]

# N-grams and Naive Bayes
CountVectorizer(ngram_range=(1, 2), min_df=5, max_features=5000)
make_pipeline(CountVectorizer(...), MultinomialNB())

# Similarity
X = TfidfVectorizer(stop_words="english").fit_transform(docs)
linear_kernel(X, X)          # = cosine for length-1 rows; faster
cosine_similarity(A, B)      # use when vectors aren't normalized
```

| Situation | Reach for |
|---|---|
| Spam, style, genre signals | Length, punctuation, capitals, hashtags, URLs |
| How hard is this text? | Readability scores (with their limits in mind) |
| Style or text type | POS shares, entity counts |
| Small labeled dataset | Naive Bayes with counts (+ bigrams) |
| Negation and phrases | Bigrams |
| "More like this" without user data | Content-based recommender: tf-idf (+ vectors) |

# Glossary

- **Basic text features:** simple statistics such as lengths and counts.
- **Readability score:** an estimate of reading difficulty from sentence and word length.
- **Syllable:** a unit of pronunciation; counted approximately by vowel groups.
- **POS share / entity counts:** proportion of words with each part of speech / number of entities of each type.
- **Bag of words / n-gram:** word counts / a sequence of n consecutive words.
- **Multinomial Naive Bayes:** a classifier that combines per-word probabilities, assuming words are independent.
- **Log ratio (Naive Bayes):** how much more likely a word is in one class than another.
- **TF-IDF:** term frequency weighted by inverse document frequency.
- **Cosine similarity / dot product / `linear_kernel`:** angle-based similarity / its unnormalized form / the dot product for whole matrices.
- **Content-based recommender:** recommends items similar in content to ones a user liked.
- **User profile:** the average vector of items a user liked.

**Next:** Part 4 starts with Course 16 — Introduction to Deep Learning with PyTorch.
