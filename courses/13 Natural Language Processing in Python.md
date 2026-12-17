# Course 13 — Natural Language Processing (NLP) in Python

*Part 3: Natural language processing · My version of DataCamp's "Natural Language Processing (NLP) in Python"*

| | |
|---|---|
| Time | 8–10 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Courses 1 and 10 (Chapter 4: text features). Python Toolbox-level skills: functions, list comprehensions |
| You'll use | spaCy, NLTK, scikit-learn, Hugging Face `transformers`, pandas, matplotlib |
| You'll finish with | A support-ticket router comparing a classic model with transformer models, in its own Git repo |

---

## How to use this course

Same structure as before. This course covers the whole arc of modern NLP in four steps: **cleaning text**, **turning it into numbers** (counts, tf-idf, word vectors), then using **pretrained transformer models** from Hugging Face for classification, and finally for **token-level tasks and text generation**.

### Setup

```bash
pip install spacy nltk scikit-learn pandas matplotlib
python -m spacy download en_core_web_sm      # small English model (~12 MB)
python -m spacy download en_core_web_md      # medium model with word vectors (~40 MB)
pip install "transformers>=4.40,<5" torch     # for Chapters 3–4
```

- Chapters 1–2 run fully offline once the spaCy models are installed.
- Chapters 3–4 download pretrained models from the Hugging Face Hub the first time each is used — from about 250 MB to 1.6 GB each (`facebook/bart-large-mnli`, the summarizer and the Qwen chat model are the big ones), roughly 7 GB of disk for all of them. They run on a normal laptop CPU; the first call is slow while the model loads.
- The `transformers` version is pinned below 5 because version 5 reorganized several of the task "pipelines" used here. If you use version 5, check the library's migration notes for the pipeline names.
- The original DataCamp course uses NLTK for tokenizing and stop words. This version uses spaCy for those (one library, no extra data downloads) and NLTK only for stemming, which needs no downloads.

### The data

A set of 30 short product reviews (headphones, a blender and a laptop), written for this course and defined in code at the start of Chapters 1 and 2. The course project uses real support tickets.

### Learning goals

By the end of this course you can:

- Describe the NLP workflow and clean text: **tokenize**, remove **stop words** and punctuation, **lower-case**, **stem** and **lemmatize**.
- Turn text into features with **bag of words** and **tf-idf**, and explain **word embeddings**.
- Use Hugging Face **pipelines** for sentiment, **zero-shot** classification, **natural language inference** and sentence-pair tasks.
- Use pipelines for **named entity recognition**, **part-of-speech tagging**, **question answering**, **summarization**, **translation** and **text generation**.
- Choose between a classic model and a transformer for a real task.

---

# Chapter 1 — Text Processing Fundamentals

### 1.1 What NLP is

**Natural language processing** is getting computers to work with human language: classifying it (spam, sentiment, topic), extracting from it (names, dates, amounts), searching it, translating it, summarizing it and generating it.

A typical workflow:

1. **Collect** text.
2. **Preprocess**: split into units, normalize, remove noise.
3. **Represent** as numbers: counts, tf-idf, or embeddings.
4. **Model**: a classic classifier, or a pretrained transformer.
5. **Evaluate and use.**

Chapters 1–2 cover steps 2–3; Chapters 3–4 show how pretrained transformers do much of steps 2–4 for you.

```python
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spacy

reviews = pd.DataFrame({
    "product": ["headphones"] * 10 + ["blender"] * 10 + ["laptop"] * 10,
    "text": [
        "The noise cancelling is amazing. I wore them on a 10-hour flight and loved every minute.",
        "Battery died after three months. Customer support never answered my emails.",
        "Great sound, comfortable fit, and the case is really sturdy.",
        "The left ear cup started crackling after a week. Very disappointed.",
        "Bass is punchy and clear. Best headphones I've owned!",
        "They're too tight and gave me a headache after an hour.",
        "Pairing with my phone was instant and the range is excellent.",
        "Cheap plastic. The headband snapped when I took them out of the box.",
        "Comfortable for long sessions and the microphone sounds clear on calls.",
        "Sound is muddy and the app keeps crashing. Returning them.",
        "Makes perfect smoothies in seconds and it's easy to clean.",
        "The motor burned out after two weeks. Smelled awful.",
        "Crushes ice like nothing. Worth every penny.",
        "Leaks from the bottom every single time I use it.",
        "Quiet for a blender and the jar feels solid.",
        "The lid doesn't seal and soup went everywhere. Avoid!",
        "Love the presets. Morning smoothies have never been easier.",
        "Way too loud and it struggles with frozen fruit.",
        "Compact, powerful and looks great on the counter.",
        "Blade got dull fast and now it just spins the fruit around.",
        "Fast, light and the battery easily lasts a full workday.",
        "The screen flickers constantly and support blamed my Wi-Fi.",
        "Keyboard feels great and the trackpad is very responsive.",
        "It overheats when I run anything heavier than a browser.",
        "Boots in seconds and handles my coding projects easily.",
        "Hinge cracked within a month. Terrible build quality.",
        "Gorgeous display and the speakers are surprisingly good.",
        "Fans are loud all the time, even when it's idle.",
        "Perfect for travel: thin, light and the charger is tiny.",
        "Two keys stopped working and the repair took six weeks.",
    ],
    "sentiment": [1, 0] * 15,
})
print(reviews.head())
```

`[1, 0] * 15` repeats the pattern positive, negative fifteen times: the reviews alternate.

### 1.2 Tokenization

**Tokenization** splits text into units called **tokens** — usually words and punctuation, sometimes sentences or sub-word pieces.

A naive split on spaces leaves punctuation stuck to words:

```python
text = reviews.loc[0, "text"]
print(text.split())
```

"amazing." and "minute." keep their full stops. A proper tokenizer handles punctuation, contractions ("I've" → "I", "'ve") and numbers with hyphens. Load spaCy's small English model and process the text:

```python
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)

print([token.text for token in doc])
print([sent.text for sent in doc.sents])
```

`nlp(text)` runs a whole pipeline and returns a `Doc`: a sequence of `Token` objects with many attributes, plus sentences in `doc.sents`. Course 14 explores spaCy in depth.

### 1.3 Stop words and punctuation

**Stop words** are very common words ("the", "and", "is") that carry little meaning on their own. Removing them shrinks vocabularies and makes counts more informative for tasks like topic classification.

```python
tokens = [t for t in doc if not t.is_stop and not t.is_punct and not t.is_space]
print([t.text for t in tokens])
print("spaCy knows", len(nlp.Defaults.stop_words), "English stop words")
```

**Be careful:** stop-word lists include words like "not", "never" and "no", which flip the meaning in sentiment tasks. "Customer support never answered" loses its key word:

```python
doc2 = nlp(reviews.loc[1, "text"])
print([t.text for t in doc2 if not t.is_stop and not t.is_punct])
print("Is 'never' a stop word?", nlp.vocab["never"].is_stop)
```

Decide per task: for topic classification, remove stop words; for sentiment, keep negations (or skip stop-word removal entirely).

### 1.4 Lower-casing

Lower-casing makes "Great", "great" and "GREAT" the same word, which shrinks the vocabulary:

```python
print([t.lower_ for t in doc if t.is_alpha])
```

`t.lower_` is the lower-cased text (spaCy attributes ending in `_` are strings), and `t.is_alpha` keeps only alphabetic tokens. Lower-casing loses some information — "Apple" (company) vs. "apple" (fruit), or SHOUTING as emotion — so it's another per-task decision.

### 1.5 Stemming and lemmatization

Both reduce words to a base form, so "crashing", "crashed" and "crashes" count as one word.

- **Stemming** chops off endings with rules. It's fast but crude, and results often aren't real words.
- **Lemmatization** uses vocabulary and grammar to find the dictionary form (the **lemma**). It's slower but gives real words, and handles irregular forms ("was" → "be", "better" → "good").

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
sample = nlp("The batteries were dying and the fans kept running louder than they had promised.")
for t in sample:
    if t.is_alpha:
        print(f"{t.text:>10}  stem: {stemmer.stem(t.text.lower()):>9}  lemma: {t.lemma_}")
```

`PorterStemmer` comes from NLTK and needs no extra downloads. Notice stems like "batteri" and "promis" — not words — while the lemmas are "battery", "be", "die", "promise".

Lemmatization is usually the better default today; stemming is useful when speed matters on huge volumes.

### 1.6 A preprocessing function

Wrap the steps in one reusable function, with options for the per-task choices:

```python
def preprocess(text, remove_stop=True, keep_negations=True, lemmatize=True):
    negations = {"no", "not", "never", "nothing", "nobody", "none", "nor", "n't"}
    out = []
    for t in nlp(text):
        if t.is_punct or t.is_space or t.like_num:
            continue
        word = t.lemma_.lower() if lemmatize else t.lower_
        if remove_stop and t.is_stop and not (keep_negations and t.lower_ in negations):
            continue
        out.append(word)
    return " ".join(out)

reviews["clean"] = reviews["text"].apply(preprocess)
print(reviews[["text", "clean"]].head(4).to_string())
```

`t.like_num` catches numbers written as digits or words ("10", "three").

For many texts, `nlp.pipe(texts)` processes them in batches and is much faster than calling `nlp` on each separately — Exercise 1.3 measures this.

### Chapter 1 exercises

**Exercise 1.1 — Tokenizer comparison.** For the sentence `"I've used it 3x/day since Jan-2024; it's still A+!"`, compare: `str.split()`, a regex `re.findall(r"\w+", s)`, and spaCy. Which handles the contraction, the "3x/day", the date and the "A+" most sensibly?

**Exercise 1.2 — Vocabulary size.** Compute the number of distinct tokens across all 30 reviews for four settings: raw lower-cased words; without stop words; lemmatized; lemmatized without stop words. Present the results in a small table.

```python
def vocab(texts, **kwargs):
    words = set()
    for t in texts:
        words.update(preprocess(t, **kwargs).split())
    return len(words)

# TODO: call vocab with each combination of remove_stop and lemmatize
```

**Exercise 1.3 — Speed with `nlp.pipe`.** Repeat the 30 reviews 100 times (3,000 texts). Time (a) `[nlp(t) for t in texts]` and (b) `list(nlp.pipe(texts, batch_size=256))`. Then also try `nlp.pipe` with `disable=["parser", "ner"]`. How much faster is each?

### Chapter 1 quiz

1. List the five steps of the NLP workflow.
2. Why is `str.split()` a poor tokenizer?
3. When should you not remove stop words?
4. What's the difference between a stem and a lemma? Give an example.
5. Why can lower-casing lose information?

### Chapter 1 solutions

**Exercise 1.1**

```python
s = "I've used it 3x/day since Jan-2024; it's still A+!"
print("split:", s.split())
print("regex:", re.findall(r"\w+", s))
print("spaCy:", [t.text for t in nlp(s)])
```

*Why:* `split()` keeps punctuation attached ("A+!", "Jan-2024;"). The `\w+` regex splits everything apart and loses the "+" and the apostrophes ("I", "ve"). spaCy splits "I've" into "I" and "'ve" (both meaningful), separates the final punctuation, and keeps most of the odd tokens intact. No tokenizer is perfect on messy text; check a sample of your own data.

**Exercise 1.2**

```python
def vocab(texts, **kwargs):
    words = set()
    for t in texts:
        words.update(preprocess(t, **kwargs).split())
    return len(words)

rows = []
for stop in [False, True]:
    for lem in [False, True]:
        rows.append({"remove_stop": stop, "lemmatize": lem,
                     "vocabulary": vocab(reviews["text"], remove_stop=stop, lemmatize=lem)})
print(pd.DataFrame(rows))
```

*Why:* removing stop words and lemmatizing both shrink the vocabulary; together they cut it noticeably. Smaller vocabularies mean fewer, denser features — useful with little data, as here. On big datasets the trade-off shifts toward keeping more detail.

**Exercise 1.3**

```python
import time
texts = reviews["text"].tolist() * 100

t0 = time.perf_counter(); _ = [nlp(t) for t in texts]; one = time.perf_counter() - t0
t0 = time.perf_counter(); _ = list(nlp.pipe(texts, batch_size=256)); piped = time.perf_counter() - t0
t0 = time.perf_counter(); _ = list(nlp.pipe(texts, batch_size=256, disable=["parser", "ner"])); lean = time.perf_counter() - t0
print(f"one by one {one:.1f}s | nlp.pipe {piped:.1f}s | pipe without parser/ner {lean:.1f}s")
```

*Why:* `nlp.pipe` batches the work, and disabling pipeline parts you don't need (the dependency parser and entity recognizer) saves much more. If you only need tokens and lemmas, there's no reason to run the full pipeline. Note: disabling the parser also turns off `doc.sents`, which relies on it.

**Quiz answers**

1. Collect, preprocess, represent as numbers, model, evaluate and use.
2. It leaves punctuation attached to words and doesn't handle contractions.
3. When small words carry meaning for the task — especially negations in sentiment analysis.
4. A stem is a rule-based chopped form that may not be a word ("batteri"); a lemma is the dictionary form ("battery"; "was" → "be").
5. Case can distinguish meanings (Apple vs. apple) or carry emotion (SHOUTING).

---

# Chapter 2 — Feature Extraction from Text

### 2.1 Bag of words

Models need numbers. **Bag of words (BoW)** represents each document by how often each vocabulary word appears, ignoring order — like emptying the words into a bag and counting them.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

nlp = spacy.load("en_core_web_sm")
texts = [
    "The noise cancelling is amazing. I wore them on a 10-hour flight and loved every minute.",
    "Battery died after three months. Customer support never answered my emails.",
    "Great sound, comfortable fit, and the case is really sturdy.",
    "The left ear cup started crackling after a week. Very disappointed.",
    "Bass is punchy and clear. Best headphones I've owned!",
    "They're too tight and gave me a headache after an hour.",
    "Pairing with my phone was instant and the range is excellent.",
    "Cheap plastic. The headband snapped when I took them out of the box.",
    "Comfortable for long sessions and the microphone sounds clear on calls.",
    "Sound is muddy and the app keeps crashing. Returning them.",
    "Makes perfect smoothies in seconds and it's easy to clean.",
    "The motor burned out after two weeks. Smelled awful.",
    "Crushes ice like nothing. Worth every penny.",
    "Leaks from the bottom every single time I use it.",
    "Quiet for a blender and the jar feels solid.",
    "The lid doesn't seal and soup went everywhere. Avoid!",
    "Love the presets. Morning smoothies have never been easier.",
    "Way too loud and it struggles with frozen fruit.",
    "Compact, powerful and looks great on the counter.",
    "Blade got dull fast and now it just spins the fruit around.",
    "Fast, light and the battery easily lasts a full workday.",
    "The screen flickers constantly and support blamed my Wi-Fi.",
    "Keyboard feels great and the trackpad is very responsive.",
    "It overheats when I run anything heavier than a browser.",
    "Boots in seconds and handles my coding projects easily.",
    "Hinge cracked within a month. Terrible build quality.",
    "Gorgeous display and the speakers are surprisingly good.",
    "Fans are loud all the time, even when it's idle.",
    "Perfect for travel: thin, light and the charger is tiny.",
    "Two keys stopped working and the repair took six weeks.",
]
product = np.array(["headphones"] * 10 + ["blender"] * 10 + ["laptop"] * 10)
sentiment = np.array([1, 0] * 15)

def lemmas(text):
    return " ".join(t.lemma_.lower() for t in nlp(text)
                    if t.is_alpha and not (t.is_stop and t.lower_ not in {"not", "never", "no"}))

clean = [lemmas(t) for t in texts]

bow = CountVectorizer()
X_bow = bow.fit_transform(clean)
print(X_bow.shape)
print(pd.DataFrame(X_bow[:3].toarray(), columns=bow.get_feature_names_out()).loc[:, lambda d: d.sum() > 0])
```

The matrix has one row per review and one column per vocabulary word — mostly zeros, which is why scikit-learn stores it as a sparse matrix.

### 2.2 Word frequency plots

What are the most common words, overall and by group?

```python
counts = pd.Series(np.asarray(X_bow.sum(axis=0)).ravel(), index=bow.get_feature_names_out())
counts.sort_values(ascending=False).head(15).plot(kind="bar", figsize=(9, 3.5))
plt.title("Most frequent lemmas"); plt.show()

by_product = pd.DataFrame(X_bow.toarray(), columns=bow.get_feature_names_out()).groupby(product).sum()
for p in by_product.index:
    print(p, by_product.loc[p].sort_values(ascending=False).head(6).index.tolist())
```

`X_bow.sum(axis=0)` adds up each column (word) across documents. Each product's top words already reveal what it is.

### 2.3 TF-IDF vs. bag of words

Raw counts favor words that are common **everywhere**. **TF-IDF** weights words that are frequent in a document **and** rare across documents (Course 10):

```python
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(clean)
idf = pd.Series(tfidf.idf_, index=tfidf.get_feature_names_out()).sort_values()
print("Lowest idf (most common):", idf.head(5).round(2).to_dict())
print("Highest idf (rarest):", idf.tail(5).round(2).to_dict())

doc = 1
weights = pd.Series(X_tfidf[doc].toarray().ravel(), index=tfidf.get_feature_names_out())
print(texts[doc])
print(weights[weights > 0].sort_values(ascending=False).round(3))
```

Compare BoW and TF-IDF on a small classifier (predicting the product):

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for name, vec in [("BoW", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
    acc = cross_val_score(make_pipeline(vec, LogisticRegression(C=10, max_iter=1000)), clean, product, cv=skf).mean()
    print(f"{name}: product accuracy {acc:.2f}")
```

BoW scores no better than guessing (one in three) and TF-IDF only a little above it. With only 30 short reviews — about 8 training examples per product in each fold, sharing few words — there's simply too little data, so don't read anything into the gap. The point here is the workflow; the course project uses thousands of examples. On real datasets, TF-IDF usually helps when common words would otherwise dominate.

### 2.4 The limits of counting

Counting can't see that "great" and "excellent" mean nearly the same thing: they're simply different columns. Two reviews with no words in common have zero similarity, even if they say the same thing.

```python
from sklearn.metrics.pairwise import cosine_similarity

a = lemmas("The battery lasts all day")
b = lemmas("Charge holds for hours")
v = TfidfVectorizer().fit([a, b])
print("TF-IDF similarity:", cosine_similarity(v.transform([a]), v.transform([b]))[0, 0])
```

Zero — no shared words. **Embeddings** fix this.

### 2.5 Word embeddings

A **word embedding** represents each word as a dense vector of a few hundred numbers, learned from huge amounts of text so that words used in similar contexts get similar vectors. Classic methods are **Word2Vec** and **GloVe**; transformers (Chapter 3) produce context-dependent versions.

spaCy's medium model includes 300-dimensional vectors:

```python
nlp_md = spacy.load("en_core_web_md")

for w1, w2 in [("great", "excellent"), ("great", "terrible"), ("battery", "charge"), ("battery", "smoothie")]:
    print(f"{w1:>8} / {w2:<9} similarity {nlp_md(w1).similarity(nlp_md(w2)):.2f}")

print("Vector length:", nlp_md("battery").vector.shape)
```

`similarity` is the cosine similarity of the two vectors. Two things to notice:

- "great"/"excellent" and "battery"/"charge" come out at exactly 1.00. That's a quirk of the **medium** model: to stay small, it stores only 20,000 distinct vectors and maps each of its 500,000+ words to the nearest one — so close words often *share* a vector. The large model, `en_core_web_lg` (about 600 MB), keeps a separate vector for every word and gives more nuanced scores.
- "great" and "terrible" score 0.38 — far from zero. Both are strong adjectives used in the same kinds of sentences. Embeddings capture **how words are used**, which overlaps with meaning but isn't the same thing.

A **document vector** can be made by averaging its word vectors. spaCy does this for `Doc` objects:

```python
d1, d2 = nlp_md("The battery lasts all day"), nlp_md("Charge holds for hours")
print("Embedding similarity:", round(d1.similarity(d2), 2))
```

Now the two sentences come out clearly similar despite sharing no words.

### 2.6 Visualizing embeddings

Project word vectors to 2D with PCA (Course 2) to see the structure:

```python
from sklearn.decomposition import PCA

words = ["battery", "charge", "charger", "screen", "display", "keyboard",
         "smoothie", "fruit", "ice", "blender", "sound", "bass", "music",
         "great", "excellent", "awful", "terrible"]
vecs = np.array([nlp_md(w).vector for w in words])
pts = PCA(n_components=2).fit_transform(vecs)

plt.figure(figsize=(7, 5))
plt.scatter(pts[:, 0], pts[:, 1])
for (x, y), w in zip(pts, words):
    plt.annotate(w, (x, y), fontsize=9)
plt.title("Word vectors projected to 2D")
plt.show()
```

Words cluster by theme: electronics, kitchen, audio, and opinion words.

### 2.7 Embeddings as features

```python
X_emb = np.array([nlp_md(t).vector for t in texts])
for name, X_feat in [("TF-IDF", TfidfVectorizer().fit_transform(clean)), ("embeddings", X_emb)]:
    acc = cross_val_score(LogisticRegression(C=10, max_iter=2000), X_feat, sentiment, cv=skf).mean()
    print(f"{name:>10}: sentiment accuracy {acc:.2f}")
```

Here TF-IDF actually wins (about 0.83 vs. 0.73), because sentiment in these reviews hinges on a few telling words ("loved", "awful", "disappointed") that averaging dilutes. Averaged static embeddings bring in knowledge learned from billions of words, which helps most when your vocabulary is varied and your data tiny — but averaging loses word order, negation ("not good" ≈ "good") and emphasis. Contextual models — next chapter — fix that.

### Chapter 2 exercises

**Exercise 2.1 — Distinctive words by sentiment.** Using the BoW matrix, find the five words most over-represented in negative reviews compared with positive ones (difference in average count). Then do the same with TF-IDF weights. Do the lists differ?

**Exercise 2.2 — Most similar reviews.** Using spaCy document vectors, find for each review its most similar *other* review. Print three pairs. Then do the same with TF-IDF cosine similarity. Which method finds pairs that a person would call similar?

```python
from sklearn.metrics.pairwise import cosine_similarity

emb_sim = cosine_similarity(X_emb)
np.fill_diagonal(emb_sim, -1)            # ignore each review's similarity to itself
# TODO: for reviews 0, 11 and 22, print the review and its most similar other review
# TODO: repeat with TF-IDF vectors
```

**Exercise 2.3 — Analogies.** Word vectors support arithmetic: vector("king") − vector("man") + vector("woman") lands near "queen". Use `en_core_web_lg` for this exercise if you can (`python -m spacy download en_core_web_lg`); with the medium model's shared vectors, analogies mostly fail. Write `analogy(a, b, c)` that computes `vec(b) - vec(a) + vec(c)` and returns the most similar word from spaCy's vectors (use `nlp_md.vocab.vectors.most_similar`). Try ("man", "king", "woman") and ("france", "paris", "japan").

> Hint: `keys, _, scores = nlp_md.vocab.vectors.most_similar(target.reshape(1, -1), n=10)` returns vocabulary keys; turn a key into text with `nlp_md.vocab.strings[key]`. Skip results that are one of the input words.

### Chapter 2 quiz

1. What information does bag of words throw away?
2. Why does TF-IDF give low weight to words that appear in every document?
3. Why do two sentences with no shared words get zero TF-IDF similarity?
4. What does it mean that word embeddings capture "how words are used"?
5. What's lost when you average word vectors into a document vector?

### Chapter 2 solutions

**Exercise 2.1**

```python
words_bow = pd.DataFrame(X_bow.toarray(), columns=bow.get_feature_names_out())
diff = words_bow[sentiment == 0].mean() - words_bow[sentiment == 1].mean()
print("BoW negative words:", diff.nlargest(5).index.tolist())

tf_df = pd.DataFrame(TfidfVectorizer().fit_transform(clean).toarray(),
                     columns=TfidfVectorizer().fit(clean).get_feature_names_out())
diff_tf = tf_df[sentiment == 0].mean() - tf_df[sentiment == 1].mean()
print("TF-IDF negative words:", diff_tf.nlargest(5).index.tolist())
```

*Why:* both lists start with "week" and include "loud"; BoW also has "month" and "support". "fruit" shows up too — not a complaint word, but in 30 reviews it happens to sit mostly in negative blender reviews: with tiny data, "distinctive" words can be coincidences. TF-IDF reorders the list toward words that are distinctive rather than merely common. Notice time words like "week" and "month": in reviews, mentioning how long something lasted is usually a complaint.

**Exercise 2.2**

```python
from sklearn.metrics.pairwise import cosine_similarity

emb_sim = cosine_similarity(X_emb)
np.fill_diagonal(emb_sim, -1)
tf_sim = cosine_similarity(TfidfVectorizer().fit_transform(clean))
np.fill_diagonal(tf_sim, -1)

for i in [0, 11, 22]:
    print(f"\n{texts[i]}")
    print("  embeddings →", texts[emb_sim[i].argmax()])
    print("  TF-IDF     →", texts[tf_sim[i].argmax()])
```

*Why:* TF-IDF matches reviews that share a specific word, which can be a coincidence. Embeddings match overall theme and tone, so their matches often feel more natural — but they can also pair reviews that are similar in style while opposite in sentiment. This is the core idea behind semantic search (Capstone 2), where modern sentence-embedding models do much better than averaged word vectors.

**Exercise 2.3**

```python
def analogy(a, b, c, n=10):
    target = nlp_md.vocab[b].vector - nlp_md.vocab[a].vector + nlp_md.vocab[c].vector
    keys, _, scores = nlp_md.vocab.vectors.most_similar(target.reshape(1, -1), n=n)
    for key in keys[0]:
        word = nlp_md.vocab.strings[key]
        if word.lower() not in {a, b, c}:
            return word
    return None

print("man : king :: woman :", analogy("man", "king", "woman"))
print("france : paris :: japan :", analogy("france", "paris", "japan"))
```

*Why:* with the large model, the vector difference "king − man" captures something like "royalty", and adding it to "woman" lands near "queen". With the medium model you'll get odd answers (in testing, "hairdresser" and "Hub"): its 20,000 shared vectors are too coarse for this kind of arithmetic — a good illustration of why vector quality matters. Even with good vectors, analogies are a fun demonstration more than a reliable tool, but they show that directions in embedding space carry meaning.

**Quiz answers**

1. Word order and grammar (and context).
2. A word in every document can't distinguish documents; idf shrinks toward its minimum for such words.
3. TF-IDF vectors only overlap on shared words; no shared words means a dot product of zero.
4. Words appearing in similar contexts get similar vectors, so similarity reflects usage — related to meaning, but opposites used the same way (great/terrible) can also look similar.
5. Word order and negation, and the distinction between important and unimportant words.

---

# Chapter 3 — Text Classification with Hugging Face

### 3.1 Transformers and the Hugging Face Hub

**Transformers** are neural networks that read a whole text at once and build a **contextual** representation of every token: "bank" gets a different vector in "river bank" and "bank loan". Models like BERT and its successors are **pretrained** on huge amounts of text, then **fine-tuned** for specific tasks.

The **Hugging Face Hub** hosts hundreds of thousands of these models. The `transformers` library's **pipelines** wrap a model plus its tokenizer and post-processing into one function call.

```python
from transformers import pipeline

sentiment = pipeline("sentiment-analysis",
                     model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(sentiment("The noise cancelling is amazing."))
```

- `"sentiment-analysis"` is the task; `model=` picks a specific model from the Hub. Always name the model explicitly — the default can change between library versions.
- The result is a list of dictionaries with a `label` and a `score` (the model's confidence).
- The first run downloads the model (about 270 MB here) and caches it in `~/.cache/huggingface`.

### 3.2 Batches and evaluation

Pass a list to process many texts at once:

```python
reviews = [
    "Great sound, comfortable fit, and the case is really sturdy.",
    "Battery died after three months. Customer support never answered my emails.",
    "Quiet for a blender and the jar feels solid.",
    "It overheats when I run anything heavier than a browser.",
    "Not bad at all, honestly better than I expected.",
    "I wanted to love it, but it just isn't good.",
]
truth = [1, 0, 1, 0, 1, 0]
results = sentiment(reviews, batch_size=8)
preds = [1 if r["label"] == "POSITIVE" else 0 for r in results]
for text, r in zip(reviews, results):
    print(f"{r['label']:>8} {r['score']:.3f}  {text}")
print("Accuracy:", sum(p == t for p, t in zip(preds, truth)) / len(truth))
```

The last two reviews test negation and mixed sentiment — where averaged word vectors struggled. Contextual models handle "not bad" and "wanted to love it, but…" far better, because they read words in context.

### 3.3 Comparing models

Different models make different trade-offs between size, speed and accuracy:

```python
import time

candidates = {
    "DistilBERT SST-2": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "RoBERTa (Twitter)": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}
for name, model_id in candidates.items():
    clf = pipeline("sentiment-analysis", model=model_id)
    t0 = time.perf_counter()
    out = clf(reviews)
    print(f"{name}: {[r['label'] for r in out]}  ({time.perf_counter() - t0:.2f}s)")
```

The second model has three labels (`negative`, `neutral`, `positive`) — so read each model's **model card** on the Hub before relying on it: what it was trained on, what labels it outputs, and known limits. A model trained on tweets may behave differently on product reviews or legal text.

### 3.4 Zero-shot classification

What if you have no labeled data for your categories? **Zero-shot classification** uses a model trained on **natural language inference** (NLI, next section) to score how well a text fits any labels you give it — no training needed:

```python
zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

ticket = "My laptop screen keeps flickering and the support team blamed my Wi-Fi."
labels = ["hardware problem", "billing", "shipping delay", "software bug", "customer service complaint"]
result = zero_shot(ticket, candidate_labels=labels)
for label, score in zip(result["labels"], result["scores"]):
    print(f"{score:.3f}  {label}")
```

By default the scores sum to 1 (one label wins). For texts that can belong to several categories, pass `multi_label=True`: each label is then scored independently.

Zero-shot is excellent for prototyping a classifier in minutes and for bootstrapping labels. With a few hundred labeled examples, a fine-tuned or classic model usually wins — the course project tests exactly that.

### 3.5 Natural language inference

**NLI** asks: given a **premise**, is a **hypothesis** *entailed* (follows), *contradicted*, or *neutral*? It's how zero-shot works internally: "This text is about billing" is treated as a hypothesis.

```python
nli = pipeline("text-classification", model="facebook/bart-large-mnli")
premise = "The blender's motor burned out after two weeks."
for hypothesis in ["The product broke.", "The customer is happy with the blender.", "The blender was bought online."]:
    out = nli({"text": premise, "text_pair": hypothesis})
    print(f"{out['label']:>14} {out['score']:.2f}  {hypothesis}")
```

Pass a pair as a dictionary with `text` and `text_pair`. NLI is useful for checking whether a summary is supported by its source, or whether an answer follows from a document.

**Question NLI (QNLI)** is a variant: does this sentence contain the answer to that question?

```python
qnli = pipeline("text-classification", model="cross-encoder/qnli-electra-base")
question = "How long did the battery last?"
for sentence in ["The battery died after three months.", "The case is really sturdy."]:
    print(round(qnli({"text": question, "text_pair": sentence})["score"], 3), sentence)
```

This model returns a single score: higher means the sentence more likely answers the question — a building block for search and question answering.

### 3.6 More sentence-pair and single-sentence tasks

**Duplicate detection** (are two questions asking the same thing?) — useful for merging support tickets or FAQ entries:

```python
paraphrase = pipeline("text-classification", model="textattack/bert-base-uncased-QQP")
pairs = [("How do I reset my password?", "I forgot my password, how can I change it?"),
         ("How do I reset my password?", "How do I cancel my subscription?")]
for a, b in pairs:
    print(paraphrase({"text": a, "text_pair": b}), "|", a, "/", b)
```

This model's labels are `LABEL_1` (duplicate) and `LABEL_0` (not duplicate) — another reason to read model cards.

**Grammatical acceptability** (is this sentence well-formed English?), trained on the CoLA dataset — useful for flagging garbled machine output or low-quality text:

```python
acceptability = pipeline("text-classification", model="textattack/distilbert-base-uncased-CoLA")
for s in ["The blender works perfectly.", "Blender the perfectly works the."]:
    print(acceptability(s), s)
```

### Chapter 3 exercises

**Exercise 3.1 — Where sentiment models fail.** Write ten tricky reviews: sarcasm ("Oh great, it broke on day one"), mixed opinions, negation, comparisons ("better than my old one, which was awful"), and domain words ("the bass is sick"). Run both models from 3.3 and record their mistakes. Which kinds of text fool them?

**Exercise 3.2 — Zero-shot ticket router.** Write 12 short support tickets across 4 categories (3 each) with your own true labels. Run zero-shot classification with your category names as labels and measure accuracy. Then rephrase the labels (e.g. "billing" → "a question about a charge or invoice") and rerun. How much does label wording matter?

**Exercise 3.3 — Find duplicate tickets.** Using the QQP model, score every pair among your 12 tickets and list the pairs it calls duplicates with a score above 0.8. Are they real duplicates?

> Hint: `itertools.combinations(range(12), 2)` gives every pair once.

### Chapter 3 quiz

1. What does "contextual" mean for transformer representations?
2. Why should you always pass `model=` to a pipeline?
3. How does zero-shot classification work without training data?
4. What's the difference between `multi_label=False` and `True` in zero-shot classification?
5. What are the three NLI labels?

### Chapter 3 solutions

**Exercise 3.1** — example approach:

```python
tricky = [
    "Oh great, it broke on day one.",
    "Better than my old one, which was awful.",
    "The bass is sick!",
    "Not the worst blender I've owned.",
    "I expected more for the price, but it does the job.",
    "Five stars for the packaging, zero for the product.",
    "Couldn't be happier with it.",
    "It's fine, I guess.",
    "Love the design, hate the battery life.",
    "Never had a single problem with it.",
]
for model_id in candidates.values():
    clf = pipeline("sentiment-analysis", model=model_id)
    print(model_id)
    for t, r in zip(tricky, clf(tricky)):
        print(f"   {r['label']:>8} {r['score']:.2f}  {t}")
```

*Why:* sarcasm ("Oh great…") and mixed reviews are the classic failures; the two-label model is forced to pick a side for "It's fine, I guess." Negations like "Never had a single problem" are usually handled well. The lesson: test models on **your** kind of text before trusting them, and consider a neutral class.

**Exercise 3.2** — example approach:

```python
tickets = [
    ("I was charged twice this month", "billing"), ("Can I get a copy of my invoice?", "billing"),
    ("Why did my price go up?", "billing"),
    ("My order hasn't arrived after two weeks", "shipping"), ("The tracking number doesn't work", "shipping"),
    ("Package was delivered to the wrong address", "shipping"),
    ("The app crashes when I open settings", "technical"), ("I can't log in on my phone", "technical"),
    ("The screen stays black after the update", "technical"),
    ("I want to close my account", "account"), ("How do I change my email address?", "account"),
    ("Please delete my personal data", "account"),
]
texts_t, truth_t = zip(*tickets)
for label_set in [["billing", "shipping", "technical", "account"],
                  ["a question about a charge or invoice", "a delivery or shipping problem",
                   "a technical problem with the app or device", "a change to the customer's account"]]:
    preds = [zero_shot(t, candidate_labels=label_set)["labels"][0] for t in texts_t]
    mapping = dict(zip(label_set, ["billing", "shipping", "technical", "account"]))
    acc = sum(mapping[p] == t for p, t in zip(preds, truth_t)) / len(truth_t)
    print(f"Accuracy {acc:.2f} with labels {label_set}")
```

*Why:* descriptive labels often help, because the model compares the ticket with a full hypothesis sentence ("This example is {label}."). Label wording is a cheap thing to tune — try several and measure on labeled examples.

**Exercise 3.3**

```python
import itertools
for i, j in itertools.combinations(range(len(texts_t)), 2):
    out = paraphrase({"text": texts_t[i], "text_pair": texts_t[j]})
    if out["label"] == "LABEL_1" and out["score"] > 0.8:
        print(f"{out['score']:.2f}  {texts_t[i]}  |  {texts_t[j]}")
```

*Why:* the model may flag pairs that are on the same topic but not true duplicates ("I was charged twice" vs. "Why did my price go up?"). Duplicate detection needs a threshold chosen on labeled examples, like any classifier.

**Quiz answers**

1. Each token's representation depends on the words around it, so the same word gets different representations in different sentences.
2. Defaults can change between library versions, silently changing results; naming the model makes the code reproducible.
3. It turns each label into a hypothesis ("This text is about billing") and uses an NLI model to score how strongly the text entails it.
4. `False`: scores compete and sum to 1 (one best label). `True`: each label is scored independently, so several can be high.
5. Entailment, contradiction, neutral.

---

# Chapter 4 — Token Classification and Text Generation

### 4.1 Token classification: named entity recognition

Some tasks label **each token** rather than the whole text. **Named entity recognition (NER)** finds names of people, organizations, places and more:

```python
from transformers import pipeline

ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
headline = "Apple hired former Google engineer Maria Lopez to lead its new Austin office."
for ent in ner(headline):
    print(f"{ent['entity_group']:>4}  {ent['score']:.2f}  {ent['word']}")
```

Transformers split rare words into sub-word pieces ("Lopez" might become "Lo", "##pez"). `aggregation_strategy="simple"` glues the pieces back into whole entities. This model's labels are `PER` (person), `ORG`, `LOC` and `MISC`. spaCy also does NER (Course 14), with more entity types (money, dates…) and much faster on a CPU.

### 4.2 Part-of-speech tagging

**Part-of-speech (POS) tagging** labels each word's grammatical role: noun, verb, adjective…

```python
pos = pipeline("token-classification", model="vblagoje/bert-english-uncased-finetuned-pos",
               aggregation_strategy="simple")
for tok in pos("The new blender crushes ice quickly."):
    print(f"{tok['entity_group']:>5}  {tok['word']}")
```

POS tags help with tasks like extracting product features ("adjective + noun" pairs such as "loud fans") or filtering keywords. spaCy provides POS tags as part of its standard pipeline too.

### 4.3 Question answering

**Extractive question answering** finds the answer **span** inside a given text:

```python
qa = pipeline("question-answering", model="distilbert/distilbert-base-cased-distilled-squad")
context = ("The X200 laptop weighs 1.1 kg and its battery lasts up to 14 hours. "
           "It ships with a 65 W USB-C charger. The warranty covers two years of repairs.")
for q in ["How long does the battery last?", "How heavy is the laptop?", "What does the warranty cover?"]:
    out = qa(question=q, context=context)
    print(f"{out['score']:.2f}  {q} → {out['answer']}")
```

The model returns the exact characters from the context (plus `start` and `end` positions), so answers are always grounded in the source — but it can't answer anything the text doesn't contain, and it can't combine facts.

**Abstractive** (generative) question answering writes an answer in its own words — Section 4.6 shows a small generative model, and Capstone 2 builds the full version (retrieval plus generation).

### 4.4 Summarization

```python
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
article = (
    "Customers have reported problems with the latest firmware update for the Pulse headphones. "
    "Since the update was released on Monday, many users say the left ear cup disconnects every few "
    "minutes and the noise cancelling switches off on its own. The company said on Wednesday that it "
    "had identified a bug in the Bluetooth power-saving feature and would release a fix within a week. "
    "Until then, it recommends turning off power saving in the companion app. Customers who are unable "
    "to use the headphones can request a free replacement through the support site."
)
print(summarizer(article, max_length=60, min_length=20, do_sample=False)[0]["summary_text"])
```

- `max_length` and `min_length` are measured in **tokens**, not words.
- `do_sample=False` picks the most likely words each time, giving repeatable output.

This model (trained on news articles) writes **abstractive** summaries: new sentences, not just copied ones. Always check summaries against the source — models can state things that aren't there.

### 4.5 Translation

```python
translator = pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")
print(translator("The battery lasts all day and the screen is gorgeous.")[0]["translation_text"])
```

The Helsinki-NLP "opus-mt" family has small, fast models for hundreds of language pairs; each model handles one direction.

### 4.6 Language modeling and text generation

A **language model** predicts the next token given the previous ones. Repeating that prediction generates text. Two kinds of model:

- **Masked** language models (like BERT) fill in a blank — useful for understanding tasks:

```python
fill = pipeline("fill-mask", model="distilbert/distilroberta-base")
for out in fill("The battery life on this laptop is <mask>.", top_k=5):
    print(f"{out['score']:.3f}  {out['token_str']}")
```

- **Causal** language models (like GPT) continue text left to right — the basis of chatbots:

```python
generator = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")
messages = [{"role": "user", "content": "Write a one-sentence reply to a customer whose blender leaked. Be apologetic."}]
out = generator(messages, max_new_tokens=60, do_sample=False)
print(out[0]["generated_text"][-1]["content"])
```

- Instruction-tuned models accept a list of chat **messages**; the output includes the conversation with the model's reply last.
- `max_new_tokens` limits the reply length. With `do_sample=True` plus `temperature`, output becomes varied and more creative.
- This 0.5-billion-parameter model is tiny by modern standards — fine for experiments on a laptop, but expect mistakes. Production systems use much larger models through an API (Capstone 2).

### 4.7 A search-completion system

Combine a masked language model with your own vocabulary to suggest completions for a search box:

```python
catalog_words = ["battery", "charger", "screen", "keyboard", "headphones", "blender", "warranty", "case"]

def suggest(prefix, k=3):
    scores = fill(f"{prefix} <mask>.", targets=[" " + w for w in catalog_words])
    return [(s["token_str"].strip(), round(s["score"], 4)) for s in scores[:k]]

print(suggest("replacement laptop"))
print(suggest("noise cancelling"))
```

`targets=` restricts the model to scoring only your catalog words (each with a leading space, because this model's tokens include the space before a word). A word that the tokenizer splits into several pieces is scored by its first piece only — the pipeline warns when that happens — so this trick works best with common single-token words. The model ranks which product word fits best after the user's words — a small taste of how language models power search features.

### Chapter 4 exercises

**Exercise 4.1 — NER on headlines.** Run the NER pipeline on five headlines of your choice. Then run spaCy's `en_core_web_sm` on the same headlines (`[(e.text, e.label_) for e in nlp(h).ents]`). Compare: which entities does each find, and which entity types does only spaCy offer?

**Exercise 4.2 — Extractive vs. generative answers.** Ask both the extractive QA model and the small generative model three questions about the laptop context in 4.3 — one answerable, one requiring combining two facts ("How many hours of battery per kilogram?"), and one not in the text ("What color is it?"). For the generative model, put the context in the message. Compare the answers. Which one admits it doesn't know?

**Exercise 4.3 — Summaries you can trust?** Summarize the headphone article with `max_length` of 30, 60 and 100. For each summary, check every claim against the article and mark anything unsupported. Then use the NLI pipeline from Chapter 3 to test each summary sentence as a hypothesis against the article as a premise.

### Chapter 4 quiz

1. What's the difference between sequence classification and token classification?
2. What does `aggregation_strategy="simple"` do in an NER pipeline?
3. What's the difference between extractive and abstractive question answering?
4. Masked vs. causal language models: what does each predict?
5. Why check generated summaries against the source?

### Chapter 4 solutions

**Exercise 4.1** — example approach:

```python
import spacy
nlp = spacy.load("en_core_web_sm")
headlines = [
    "Microsoft opens a new data center in Dallas, Texas.",
    "Serena Williams invests $3 million in a London start-up.",
    "The European Union fines Meta over data transfers to the United States.",
    "Toyota recalls 50,000 cars in Japan on Monday.",
    "NASA and SpaceX delay the launch from Florida until June.",
]
for h in headlines:
    print(h)
    print("   HF:   ", [(e["word"], e["entity_group"]) for e in ner(h)])
    print("   spaCy:", [(e.text, e.label_) for e in nlp(h).ents])
```

*Why:* both find people, organizations and places. Only spaCy (trained on a richer label set) labels money, dates, quantities and nationalities. The BERT model is often more accurate on the types it knows; spaCy is far faster and offers more types. Pick based on which entities you need.

**Exercise 4.2** — example approach:

```python
questions = ["How long does the battery last?",
             "How many hours of battery per kilogram?",
             "What color is it?"]
for q in questions:
    ext = qa(question=q, context=context)
    msg = [{"role": "user", "content": f"Answer using only this text. If the answer isn't there, say so.\n\nText: {context}\n\nQuestion: {q}"}]
    gen = generator(msg, max_new_tokens=50, do_sample=False)[0]["generated_text"][-1]["content"]
    print(f"{q}\n   extractive ({ext['score']:.2f}): {ext['answer']}\n   generative: {gen}\n")
```

*Why:* the extractive model always returns *some* span, even for "What color is it?" — check its low score to spot that. The generative model can do arithmetic-like combining (sometimes wrongly) and, when told to, can say the answer isn't there. Both need guardrails: score thresholds for extractive models, grounding checks for generative ones.

**Exercise 4.3** — example approach:

```python
nli = pipeline("text-classification", model="facebook/bart-large-mnli")
for max_len in [30, 60, 100]:
    summary = summarizer(article, max_length=max_len, min_length=10, do_sample=False)[0]["summary_text"]
    print(f"\nmax_length={max_len}: {summary}")
    for sentence in summary.split(". "):
        if sentence.strip():
            out = nli({"text": article, "text_pair": sentence})
            print(f"   {out['label']:>13} {out['score']:.2f}  {sentence}")
```

*Why:* sentences labeled **entailment** are supported by the article; **neutral** or **contradiction** sentences need checking by hand. Automated checks like this catch many invented details, though not all — keep a human check for anything important.

**Quiz answers**

1. Sequence classification gives one label per text; token classification gives one label per token.
2. Merges sub-word pieces and consecutive tokens of the same entity into whole entities.
3. Extractive returns a span copied from the text; abstractive writes an answer in its own words.
4. Masked models predict a hidden token using context on both sides; causal models predict the next token from the tokens before it.
5. Abstractive models can include claims that aren't in the source.

---

# Course project — Support Ticket Router

### The brief

A help desk wants incoming tickets **routed to the right team automatically**. They have historical tickets with team labels. Build three approaches — a classic model, zero-shot, and a fine-tuned or embedding-based model — and recommend one based on accuracy, cost and speed.

### Data

Use a public customer-support dataset with ticket text and categories, for example on the Hugging Face Hub (search "customer support tickets") or Kaggle ("Customer Support Ticket Dataset"). Aim for at least 2,000 tickets and 4–10 categories. Note the dataset's source and license in your README.

### Steps

1. **Repo and README** (`ticket-router`), problem statement first.
2. **Explore.** Category balance, ticket length, a few examples per category. Any duplicates?
3. **Split** stratified: train / validation / test.
4. **Preprocess.** A spaCy-based cleaning function (Chapter 1), keeping negations. Measure how much it helps the classic model.
5. **Classic baseline.** TF-IDF (try bigrams) + logistic regression or `LinearSVC` (Course 3). Report accuracy and **macro F1** (every category counts equally).
6. **Zero-shot.** Use your category names (and improved descriptions) as labels. Report the same metrics, and time per ticket.
7. **Embeddings.** spaCy document vectors (or, as a stretch, a sentence-embedding model from the Hub) + logistic regression.
8. **Error analysis.** Confusion matrix for the best model; read 20 mistakes and group them.
9. **Cost comparison.** For each approach: training time, prediction time per 1,000 tickets, model size on disk, and whether it needs a GPU or internet access.
10. **Recommendation** for the help-desk manager: which approach, its expected accuracy, which categories it confuses, and when to send a ticket to a human (a confidence threshold).

### What "done" looks like

| Area | Done when… |
|---|---|
| Metrics | Macro F1 and per-category results for every approach |
| Comparison | Classic, zero-shot and embedding approaches in one table |
| Errors | Mistakes read and grouped, with a suggested fix per group |
| Cost | Training time, prediction speed and model size compared |
| Recommendation | Includes a "send to a human" threshold |
| Repo | README written for a help-desk manager |

### Stretch goals

- Fine-tune a small transformer (DistilBERT) on your labeled tickets with the Hugging Face `Trainer`, and compare with the others.
- Use the zero-shot model to **pre-label** unlabeled tickets, then train the classic model on those labels — how close does it get?
- Wrap the best model in a small FastAPI endpoint: send a ticket, get back a team and a confidence.

---

# Cheat sheet

```python
# spaCy preprocessing
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
[t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop]
list(nlp.pipe(texts, batch_size=256, disable=["parser", "ner"]))
from nltk.stem import PorterStemmer; PorterStemmer().stem("running")

# Vectors
CountVectorizer(); TfidfVectorizer(ngram_range=(1, 2), min_df=2)
nlp_md = spacy.load("en_core_web_md"); nlp_md(text).vector; doc1.similarity(doc2)

# Hugging Face pipelines (always name the model)
from transformers import pipeline
pipeline("sentiment-analysis", model=...)
pipeline("zero-shot-classification", model="facebook/bart-large-mnli")(text, candidate_labels=[...])
pipeline("text-classification", model=...)({"text": a, "text_pair": b})
pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
pipeline("question-answering", model=...)(question=q, context=c)
pipeline("summarization", model=...); pipeline("translation_en_to_fr", model=...)
pipeline("fill-mask", model=...); pipeline("text-generation", model=...)
```

| Situation | Reach for |
|---|---|
| Topic classification, lots of labeled data | TF-IDF + linear model (fast, strong baseline) |
| Sentiment with negation and nuance | A pretrained transformer |
| No labeled data yet | Zero-shot classification |
| Small labeled data | Embeddings + simple classifier, or zero-shot |
| Extract names, places, amounts | NER (spaCy for speed and types; transformers for accuracy) |
| Answers grounded in a document | Extractive QA (or retrieval + generation) |

# Glossary

- **NLP:** getting computers to work with human language.
- **Token / tokenization:** a unit of text / splitting text into units.
- **Stop words:** very common words with little meaning on their own.
- **Stemming / lemmatization:** chopping words to a rough root / finding the dictionary form.
- **Bag of words / TF-IDF:** word counts / counts weighted by rarity across documents.
- **Word embedding:** a dense vector representing a word, learned from context.
- **Transformer:** a neural network that builds contextual representations of all tokens at once.
- **Pretraining / fine-tuning:** learning general language from huge text / adapting to a specific task.
- **Pipeline (Hugging Face):** a model, tokenizer and post-processing in one call.
- **Model card:** documentation of a model's training data, labels and limits.
- **Zero-shot classification:** classifying into labels the model was never trained on.
- **NLI:** deciding whether a hypothesis is entailed by, contradicts, or is neutral to a premise.
- **NER / POS tagging:** labeling named entities / grammatical roles of tokens.
- **Extractive / abstractive:** copying spans from the source / writing new text.
- **Masked / causal language model:** fills in blanks / predicts the next token.

**Next:** Course 14 — Natural Language Processing with spaCy.
