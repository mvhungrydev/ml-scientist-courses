# Course 14 — Natural Language Processing with spaCy

*Part 3: Natural language processing · My version of DataCamp's "Natural Language Processing with spaCy"*

| | |
|---|---|
| Time | 7–9 hours of lessons and exercises, plus 3–4 hours for the course project |
| You need | Course 13, Chapters 1–2. Comfortable with Python classes and list comprehensions |
| You'll use | spaCy 3, pandas, scikit-learn, matplotlib |
| You'll finish with | A news entity extractor with a custom-trained entity type, in its own Git repo |

---

## How to use this course

Same structure as before. Course 13 used spaCy for quick preprocessing. Here you learn it properly: what each part of its pipeline does, how to use its linguistic annotations, how to build **rule-based** extractors that need no training data, and how to **train** its statistical models on your own labels. spaCy is built for production: it's fast, runs well on a CPU, and its pipelines can be saved, versioned and deployed.

### Setup

```bash
pip install spacy pandas scikit-learn matplotlib
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md
```

### Learning goals

By the end of this course you can:

- Work with spaCy's core objects: **`Doc`**, **`Token`**, **`Span`**, **`Vocab`**, and the **pipeline**.
- Use **POS tags**, **lemmas**, **sentences**, **dependency parses** and **named entities**.
- Use **word vectors** for similarity and simple text categorization.
- Inspect and modify pipelines, and build rule-based extractors with the **EntityRuler**, **Matcher**, **PhraseMatcher** and regular expressions.
- Prepare training data, **update** an existing NER model with a new label, **train** a model from scratch, evaluate it, and save it.

---

# Chapter 1 — Introduction to NLP and spaCy

### 1.1 The `nlp` object and the `Doc`

```python
import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm")
text = ("Acme Robotics announced on Tuesday that it will open a factory in Austin, Texas. "
        "The $250 million plant will employ 1,200 people by 2027, CEO Dana Whitfield said.")
doc = nlp(text)

print(type(doc), len(doc), "tokens")
print([token.text for token in doc][:12])
```

`spacy.load` returns a **language object** (by convention called `nlp`) holding a tokenizer and a pipeline of trained components. Calling `nlp(text)` returns a **`Doc`** — the processed text. A `Doc` behaves like a list of **`Token`** objects; slicing it gives a **`Span`**:

```python
span = doc[0:2]
print(span.text, type(span).__name__)
print(doc[3], doc[3].i, doc[3].idx)        # token text, position in doc, character offset
```

The `Doc` never changes the original text: `doc.text` gives it back exactly, and every token knows its character offset (`idx`) and whether it's followed by a space (`whitespace_`).

### 1.2 The processing pipeline

```python
print(nlp.pipe_names)
```

| Component | Adds |
|---|---|
| `tok2vec` | internal token vectors shared by later components |
| `tagger` | fine-grained tags (NN, VBD…) |
| `parser` | dependency parse and sentence boundaries |
| `attribute_ruler` | rule-based mapping from fine tags to coarse POS (NOUN, VERB…), plus fixes |
| `lemmatizer` | lemmas |
| `ner` | named entities |

The tokenizer always runs first. Each component reads the `Doc` and adds annotations.

### 1.3 Token attributes

```python
rows = [{"text": t.text, "lemma": t.lemma_, "pos": t.pos_, "tag": t.tag_, "is_stop": t.is_stop,
         "is_alpha": t.is_alpha, "like_num": t.like_num, "shape": t.shape_}
        for t in doc[:14]]
print(pd.DataFrame(rows))
```

- Attributes ending in `_` return strings (`pos_` = "NOUN"); without the underscore they return internal integer IDs.
- `pos_` is the coarse **universal part of speech** (NOUN, VERB, PROPN…); `tag_` is a finer English-specific tag (NNS, VBD…).
- `shape_` describes a word's form ("Xxxxx" for a capitalized word, "dddd" for a four-digit number) — handy in rules.

Don't remember a label? `spacy.explain` tells you:

```python
print(spacy.explain("PROPN"), "|", spacy.explain("VBD"), "|", spacy.explain("GPE"))
```

### 1.4 Sentences

```python
for sent in doc.sents:
    print("•", sent.text)
```

Sentence boundaries come from the dependency parser, so they handle abbreviations and numbers ("$250 million.") better than splitting on full stops.

### 1.5 Named entities

```python
for ent in doc.ents:
    print(f"{ent.text:<20} {ent.label_:<8} {spacy.explain(ent.label_)}")
```

Each entity is a `Span` with a label: organizations (ORG), places (GPE — geopolitical entities), money, dates, cardinal numbers, people and more. Entities also mark their tokens:

```python
print([(t.text, t.ent_iob_, t.ent_type_) for t in doc[:6]])
```

`ent_iob_` is `B` at the beginning of an entity, `I` inside one, and `O` outside — the **IOB** scheme used to train NER models.

### 1.6 Visualizing with displaCy

```python
from spacy import displacy

html = displacy.render(doc, style="ent", jupyter=False)
with open("entities.html", "w") as f:
    f.write(html)
```

In a Jupyter notebook, `displacy.render(doc, style="ent")` draws the highlighted entities inline; `style="dep"` draws the dependency tree. Outside a notebook, write the HTML to a file and open it in a browser.

### Chapter 1 exercises

**Exercise 1.1 — Token table.** Process "The 3 new Model-X units shipped from Berlin on 4 March cost €1,999 each." and print a table of text, lemma, POS, shape and `like_num` for every token. Which tokens are numbers? How did the tokenizer split "Model-X" and "€1,999"?

**Exercise 1.2 — Entities in many texts.** For the five texts below, use `nlp.pipe` to extract every entity and build a DataFrame with columns `doc_id`, `text`, `label`. Then count entities by label.

```python
texts = [
    "Microsoft will invest $10 billion in OpenAI over five years.",
    "The European Central Bank raised rates by 0.25% on Thursday.",
    "Elon Musk said Tesla's Berlin factory would double output in 2025.",
    "Heavy rain flooded parts of Mumbai, India, on Monday morning.",
    "Netflix shares fell 8% after the company lost 200,000 subscribers.",
]
rows = []
for i, d in enumerate(nlp.pipe(texts)):
    # TODO: append one row per entity
    pass
```

**Exercise 1.3 — Sentence statistics.** For a paragraph of your choice (or the Acme text repeated with variations), compute the number of sentences, the average sentence length in tokens, and the share of tokens that are stop words, punctuation and proper nouns.

### Chapter 1 quiz

1. What does `nlp(text)` return?
2. What's the difference between `pos_` and `tag_`?
3. Where do spaCy's sentence boundaries come from?
4. What does the IOB scheme mean?
5. How do you see what a label like "NORP" means?

### Chapter 1 solutions

**Exercise 1.1**

```python
d = nlp("The 3 new Model-X units shipped from Berlin on 4 March cost €1,999 each.")
print(pd.DataFrame([{"text": t.text, "lemma": t.lemma_, "pos": t.pos_, "shape": t.shape_, "like_num": t.like_num}
                    for t in d]))
```

*Why:* "3", "4" and "1,999" are numbers (`like_num` is True). The tokenizer splits "Model-X" at the hyphen into three tokens and separates the euro sign from "1,999". Knowing how the tokenizer splits things matters when you write rules (Chapter 3).

**Exercise 1.2**

```python
texts = [
    "Microsoft will invest $10 billion in OpenAI over five years.",
    "The European Central Bank raised rates by 0.25% on Thursday.",
    "Elon Musk said Tesla's Berlin factory would double output in 2025.",
    "Heavy rain flooded parts of Mumbai, India, on Monday morning.",
    "Netflix shares fell 8% after the company lost 200,000 subscribers.",
]
rows = []
for i, d in enumerate(nlp.pipe(texts)):
    for ent in d.ents:
        rows.append({"doc_id": i, "text": ent.text, "label": ent.label_})
ents = pd.DataFrame(rows)
print(ents)
print(ents["label"].value_counts())
```

*Why:* `nlp.pipe` processes the texts as a stream, which is faster than calling `nlp` on each. Organizations, places, money, percentages and dates appear across the five texts. Check the labels, though: the small model calls OpenAI a place (GPE) and Tesla a person — exactly the kind of error Chapters 3 and 4 fix with rules and training. A table like this is the starting point for analysis: which companies are mentioned most, how often money appears, and so on.

**Exercise 1.3**

```python
para = nlp(" ".join([text, "Local officials welcomed the news. Construction starts next spring.",
                     "Critics, however, questioned the tax breaks offered to the company."]))
sents = list(para.sents)
n = len(para)
print("Sentences:", len(sents), " avg tokens:", round(n / len(sents), 1))
print("Stop words:", round(sum(t.is_stop for t in para) / n, 2),
      " punctuation:", round(sum(t.is_punct for t in para) / n, 2),
      " proper nouns:", round(sum(t.pos_ == "PROPN" for t in para) / n, 2))
```

*Why:* summing booleans counts how many are True. Statistics like these become features for readability and style (Course 15).

**Quiz answers**

1. A `Doc`: the processed text, made of `Token`s with annotations.
2. `pos_` is the coarse universal part of speech; `tag_` is a finer, language-specific tag.
3. From the dependency parser.
4. B = beginning of an entity, I = inside an entity, O = outside any entity.
5. `spacy.explain("NORP")` (nationalities or religious or political groups).

---

# Chapter 2 — Linguistic Annotations and Word Vectors

### 2.1 Word-sense disambiguation with POS

The same word can have different meanings — and part-of-speech tags often tell them apart:

```python
import spacy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

nlp = spacy.load("en_core_web_sm")
for text in ["I will book a table for two.", "She read a book about sharks.",
             "They fish every weekend.", "The fish was delicious."]:
    d = nlp(text)
    word = [t for t in d if t.lemma_ in {"book", "fish"}][0]
    print(f"{word.text:>5} → {word.pos_:<5}  ({text})")
```

Filtering by POS lets you count "book" the verb (reservations) separately from "book" the noun (reading material). This is a simple form of **word-sense disambiguation**.

### 2.2 Dependency parsing

A **dependency parse** links each word to its **head** — the word it modifies or depends on — with a label for the relationship:

```python
doc = nlp("The new factory in Austin will employ 1,200 workers.")
for t in doc:
    print(f"{t.text:<8} {t.dep_:<7} head: {t.head.text:<8} {spacy.explain(t.dep_)}")
```

Key labels: `nsubj` (subject), `dobj` (direct object), `amod` (adjective modifier), `prep`/`pobj` (preposition and its object), `ROOT` (the main verb). Tokens also expose `children`, `lefts`, `rights` and `subtree`, so you can walk the tree.

Dependencies let you extract **relationships**, not just words — for example, who did what to whom:

```python
def subject_verb_object(doc):
    triples = []
    for t in doc:
        if t.dep_ == "ROOT" and t.pos_ in {"VERB", "AUX"}:
            subj = [c for c in t.children if c.dep_ in {"nsubj", "nsubjpass"}]
            obj = [c for c in t.children if c.dep_ in {"dobj", "attr"}]
            if subj and obj:
                triples.append((" ".join(w.text for w in subj[0].subtree), t.lemma_,
                                " ".join(w.text for w in obj[0].subtree)))
    return triples

print(subject_verb_object(nlp("Acme Robotics acquired a small drone startup.")))
print(subject_verb_object(nlp("The board approved the new budget on Friday.")))
```

`subtree` returns a word plus everything that depends on it, so "a small drone startup" comes out whole rather than just "startup".

### 2.3 Vocabulary, lexemes and the StringStore

spaCy stores every string once, in a **StringStore**, and refers to it by a **hash** (a number):

```python
h = nlp.vocab.strings["factory"]
print(h, "→", nlp.vocab.strings[h])
lexeme = nlp.vocab["factory"]
print(lexeme.text, lexeme.is_alpha, lexeme.is_stop)
```

A **lexeme** is a word type with no context (no POS or dependency — those depend on the sentence). Storing strings once keeps memory low when processing millions of documents.

### 2.4 Word vectors and similarity

The small model has no real word vectors; use the **medium** model:

```python
nlp_md = spacy.load("en_core_web_md")
print("Vectors:", nlp_md.vocab.vectors.shape)

doc = nlp_md("The startup raised funding from investors")
for t in doc:
    print(f"{t.text:<10} has vector: {t.has_vector}  norm {t.vector_norm:.1f}")
```

Similarity works on tokens, spans and docs:

```python
d1 = nlp_md("The company reported record profits this quarter.")
d2 = nlp_md("Earnings hit an all-time high for the firm.")
d3 = nlp_md("Heavy rain flooded the city streets.")
print("d1–d2:", round(d1.similarity(d2), 2), "  d1–d3:", round(d1.similarity(d3), 2))
print("Span vs. span:", round(d1[1:2].similarity(d2[5:6]), 2), "| company vs. firm")
```

`Doc` and `Span` vectors are averages of their token vectors. Remember from Course 13 that the medium model shares vectors among similar words, so some word pairs come out at exactly 1.0.

### 2.5 Categorizing text by similarity

A quick classifier needs no training at all: describe each category in a few words and assign each text to the most similar description.

```python
categories = {
    "business": nlp_md("company profits investors market shares revenue"),
    "weather": nlp_md("rain storm flood temperature snow wind"),
    "sports": nlp_md("team match goal season coach championship"),
}
headlines = ["Shares jumped after the bank beat revenue forecasts",
             "Snowstorm closes highways across the region",
             "Coach sacked after a fifth straight defeat",
             "Investors cheer as the tech giant posts record sales"]
for h in headlines:
    d = nlp_md(h)
    scores = {c: round(d.similarity(v), 3) for c, v in categories.items()}
    print(max(scores, key=scores.get), scores, "|", h)
```

It's crude — no context, no negation — but useful for quick triage or to bootstrap labels.

### 2.6 Projecting vectors

```python
from sklearn.decomposition import PCA

words = ["profit", "revenue", "investor", "shares", "rain", "storm", "snow", "flood",
         "goal", "coach", "team", "season"]
vecs = np.array([nlp_md.vocab[w].vector for w in words])
pts = PCA(n_components=2).fit_transform(vecs)
plt.scatter(pts[:, 0], pts[:, 1])
for (x, y), w in zip(pts, words):
    plt.annotate(w, (x, y))
plt.title("Business, weather and sports words in 2D")
plt.show()
```

### Chapter 2 exercises

**Exercise 2.1 — Verb or noun?** For the sentences below, count how often "run" is a verb and how often a noun, and print each with its tag. Then find the object of each verb use with the dependency parse.

```python
sentences = ["I run every morning.", "The test run failed.", "They run a small bakery.",
             "She scored a home run.", "We need to run the report again."]
```

**Exercise 2.2 — Extract adjective–noun pairs.** From the reviews below, extract every adjective that modifies a noun (`amod` dependency) as "adjective noun" pairs, using lemmas. Which product features are praised or criticized?

```python
reviews = ["The battery life is short but the bright screen is lovely.",
           "Loud fans and a flimsy hinge ruined an otherwise solid laptop.",
           "Great keyboard, responsive trackpad, terrible speakers."]
pairs = []
for d in nlp.pipe(reviews):
    for t in d:
        # TODO: if t.dep_ == "amod", append f"{t.lemma_} {t.head.lemma_}"
        pass
```

**Exercise 2.3 — Better categories.** Improve the similarity classifier in 2.5 by describing each category with **several example headlines** (average their vectors), rather than a word list. Test on eight new headlines of your own. Does accuracy improve?

> Hint: average with `np.mean([nlp_md(h).vector for h in examples], axis=0)` and compare with cosine similarity: `v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))`.

### Chapter 2 quiz

1. How can POS tags help with word-sense disambiguation?
2. What's a token's "head" in a dependency parse?
3. What's the difference between a lexeme and a token?
4. Why doesn't the small model give meaningful word similarities?
5. What are two weaknesses of categorizing text by vector similarity?

### Chapter 2 solutions

**Exercise 2.1**

```python
sentences = ["I run every morning.", "The test run failed.", "They run a small bakery.",
             "She scored a home run.", "We need to run the report again."]
for d in nlp.pipe(sentences):
    run = [t for t in d if t.lemma_ == "run"][0]
    objects = [c.text for c in run.children if c.dep_ == "dobj"]
    print(f"{run.pos_:<5} {run.tag_:<4} object={objects}  | {d.text}")
```

*Why:* "run" as a verb (`VERB`) and as a noun (`NOUN`) are told apart by context. Only verb uses can have a direct object ("bakery", "report"). The small model occasionally mislabels unusual sentences — check a sample before relying on tags.

**Exercise 2.2**

```python
reviews = ["The battery life is short but the bright screen is lovely.",
           "Loud fans and a flimsy hinge ruined an otherwise solid laptop.",
           "Great keyboard, responsive trackpad, terrible speakers."]
pairs = []
for d in nlp.pipe(reviews):
    for t in d:
        if t.dep_ == "amod":
            pairs.append(f"{t.lemma_} {t.head.lemma_}")
print(pairs)
```

*Why:* `amod` links an adjective to the noun it describes, which turns reviews into feature–opinion pairs ("bright screen", "loud fan", "flimsy hinge", "terrible speaker"). Note "battery life is short" isn't caught: there the adjective is linked through the verb "is" (an `acomp` relation), so a fuller extractor would also follow `nsubj` + `acomp` patterns.

**Exercise 2.3**

```python
def avg_vector(texts):
    return np.mean([nlp_md(t).vector for t in texts], axis=0)

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

examples = {
    "business": ["Retailer's profits beat forecasts", "Bank shares slide on rate fears", "Startup raises $50 million"],
    "weather": ["Heatwave breaks temperature records", "Storm brings flooding to the coast", "Snow expected overnight"],
    "sports": ["Striker scores twice in cup final", "Coach signs new three-year deal", "Team clinches the league title"],
}
centroids = {c: avg_vector(ex) for c, ex in examples.items()}
tests = [("Oil prices climb as supply tightens", "business"), ("Hurricane makes landfall in Florida", "weather"),
         ("Goalkeeper injured in training", "sports"), ("Tech firm cuts 5% of jobs", "business"),
         ("Fog delays flights at the airport", "weather"), ("Champions knocked out in the semifinal", "sports"),
         ("Investors flee risky bonds", "business"), ("Frost warning issued for the weekend", "weather")]
correct = 0
for h, truth in tests:
    v = nlp_md(h).vector
    pred = max(centroids, key=lambda c: cos(v, centroids[c]))
    correct += pred == truth
    print(f"{pred:<9} (true {truth:<9}) {h}")
print("Accuracy:", correct / len(tests))
```

*Why:* example headlines describe the *style* of each category, not just its keywords, so the averaged vectors (category centroids) usually classify more reliably. This "nearest centroid" approach is a tiny version of how embedding-based classifiers and semantic search work.

**Quiz answers**

1. Different senses often have different parts of speech ("book" the verb vs. the noun), so filtering by POS separates them.
2. The word it depends on or modifies.
3. A lexeme is a word type without context; a token is a specific occurrence in a document, with context-dependent annotations.
4. It doesn't include static word vectors; its "vectors" come from context-sensitive internal features not designed for similarity.
5. Any two of: ignores word order and negation, averages away important words, depends on category descriptions, shared/coarse vectors in smaller models.

---

# Chapter 3 — Data Analysis with spaCy

### 3.1 Inspecting and changing pipelines

```python
import re
import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm")
print(nlp.pipe_names)
print(nlp.analyze_pipes(pretty=False)["summary"]["ner"])
```

`analyze_pipes` reports what each component needs and what it sets. You can switch components off for speed, or build a pipeline from scratch:

```python
with nlp.select_pipes(disable=["parser", "ner"]):
    print([t.lemma_ for t in nlp("Running faster than expected")])

blank = spacy.blank("en")                      # tokenizer only, no trained components
blank.add_pipe("sentencizer")                  # rule-based sentence splitting
print(blank.pipe_names, [s.text for s in blank("One sentence. Another one!").sents])
```

`select_pipes` disables components only inside the `with` block. A blank pipeline plus a rule-based `sentencizer` is much faster than the parser when all you need is sentences.

### 3.2 The EntityRuler: entities from rules

Trained NER models don't know your company's product names, internal codes or industry terms. The **EntityRuler** adds entities from patterns:

```python
ruler = nlp.add_pipe("entity_ruler", before="ner")
ruler.add_patterns([
    {"label": "PRODUCT", "pattern": "Pulse Pro"},
    {"label": "PRODUCT", "pattern": [{"LOWER": "pulse"}, {"LOWER": "mini"}]},
    {"label": "ORG", "pattern": "Acme Robotics"},
])

doc = nlp("Acme Robotics will ship the Pulse Pro in May; the pulse mini follows in June.")
print([(e.text, e.label_) for e in doc.ents])
```

- A pattern can be an exact **string** (case-sensitive) or a list of **token dictionaries** (here matching any capitalization).
- `before="ner"` runs the ruler first, so its entities take priority and the statistical model fills in the rest (here, the dates).

### 3.3 Regular expressions with spaCy

Some things are easiest to find with a regex — order numbers, phone numbers, version strings. Run the regex on `doc.text`, then turn each match into a `Span` with `char_span`:

```python
from spacy.tokens import Span

text = "Order AB-12345 was delayed; order CD-99812 shipped. Call 214-555-0187 for help."
doc = nlp(text)
spans = []
for m in re.finditer(r"\b[A-Z]{2}-\d{5}\b", doc.text):
    span = doc.char_span(m.start(), m.end(), label="ORDER_ID")
    if span is not None:                     # None if the match doesn't line up with token boundaries
        spans.append(span)
print([(s.text, s.label_) for s in spans])
```

`char_span` returns `None` when the characters cut through the middle of a token — always check. Use `alignment_mode="expand"` to snap to the surrounding tokens instead.

To add regex matches as entities without clashing with existing ones, use `spacy.util.filter_spans`, which keeps the longest non-overlapping spans:

```python
from spacy.util import filter_spans
doc.ents = filter_spans(list(doc.ents) + spans)
print([(e.text, e.label_) for e in doc.ents])
```

### 3.4 The Matcher: token-based patterns

The **Matcher** finds sequences of tokens by their **attributes** — far more flexible than strings:

```python
from spacy.matcher import Matcher

matcher = Matcher(nlp.vocab)
pattern = [{"LEMMA": {"IN": ["raise", "cut", "lower", "increase"]}},
           {"LOWER": {"IN": ["prices", "rates", "fees"]}},
           {"LOWER": "by", "OP": "?"},
           {"LIKE_NUM": True, "OP": "?"},
           {"TEXT": "%", "OP": "?"}]
matcher.add("PRICE_CHANGE", [pattern])

doc = nlp("The bank raised rates by 0.5 % while rivals cut fees and the shop increases prices.")
for match_id, start, end in matcher(doc):
    print(nlp.vocab.strings[match_id], "→", doc[start:end].text)
```

- Each dictionary describes one token: `LEMMA`, `LOWER`, `POS`, `LIKE_NUM`, `IS_DIGIT`, `SHAPE`, `ENT_TYPE` and more.
- `{"IN": [...]}` allows any value in a list; `"OP"` controls repetition: `"?"` (optional), `"+"` (one or more), `"*"` (zero or more), `"!"` (not).
- Matches can overlap: optional tokens produce several matches of different lengths. `filter_spans` keeps the longest.

```python
spans = [doc[s:e] for _, s, e in matcher(doc)]
print([s.text for s in filter_spans(spans)])
```

### 3.5 The PhraseMatcher: long lists of terms

For hundreds or thousands of exact terms (product catalogs, drug names, place lists), the **PhraseMatcher** is much faster than writing token patterns:

```python
from spacy.matcher import PhraseMatcher

terms = ["noise cancelling", "battery life", "usb-c", "bluetooth", "touch controls"]
pm = PhraseMatcher(nlp.vocab, attr="LOWER")
pm.add("FEATURE", list(nlp.pipe(terms)))

doc = nlp("Battery life is great, Bluetooth pairing is quick, but the Touch Controls are fiddly.")
print([doc[s:e].text for _, s, e in pm(doc)])
```

`attr="LOWER"` matches regardless of case. Patterns are `Doc` objects (made with `nlp.pipe` here), so they're tokenized exactly like the text.

### 3.6 Rules vs. models

| Rules (ruler, matchers, regex) | Statistical models (NER) |
|---|---|
| No training data needed | Needs labeled examples |
| Exact, predictable, easy to explain | Generalizes to names it hasn't seen |
| Breaks on new wording or spellings | Makes occasional unexplainable mistakes |
| Ideal for codes, catalogs, fixed formats | Ideal for open-ended names (people, companies) |

The best systems usually **combine** them: rules for what you can list, models for the rest — and rules to generate training data for models (Chapter 4).

### Chapter 3 exercises

**Exercise 3.1 — Money mentions.** Write a Matcher pattern that finds amounts like "$250 million", "€3.5 billion" and "£40m": a currency symbol, a number, and an optional "million", "billion", "m" or "bn". Test it on five sentences.

```python
matcher = Matcher(nlp.vocab)
money = [{"TEXT": {"IN": ["$", "€", "£"]}},
         # TODO: a number token
         # TODO: an optional scale word
        ]
```

**Exercise 3.2 — Rules plus model.** Add an EntityRuler with patterns for three made-up product names and an `ORDER_ID` token pattern using `SHAPE` — check first how your IDs are tokenized and what shape they get. Process five support messages and show all entities. Which came from rules and which from the model?

> Hint: `[(t.text, t.shape_) for t in nlp("AB-12345")]` shows how an ID is tokenized and what shapes the pieces have.

**Exercise 3.3 — Speed comparison.** Build a list of 2,000 product terms (generate them, e.g. `f"model {i}"`) and add them to (a) a PhraseMatcher and (b) a Matcher (one pattern per term). Time matching on 1,000 short documents. How much faster is the PhraseMatcher?

### Chapter 3 quiz

1. What does `before="ner"` do when adding an EntityRuler?
2. Why can `doc.char_span` return `None`?
3. In a Matcher pattern, what do `"OP": "?"` and `"OP": "+"` mean?
4. When would you use a PhraseMatcher rather than a Matcher?
5. Give one strength of rules and one of statistical models.

### Chapter 3 solutions

**Exercise 3.1**

```python
matcher = Matcher(nlp.vocab)
money = [{"TEXT": {"IN": ["$", "€", "£"]}},
         {"LIKE_NUM": True},
         {"LOWER": {"IN": ["million", "billion", "m", "bn"]}, "OP": "?"}]
matcher.add("MONEY_AMOUNT", [money])

tests = ["The plant cost $250 million.", "Profits hit €3.5 billion last year.",
         "A £40m deal was signed.", "Fees rose to $12.", "They paid €7 bn for it."]
for d in nlp.pipe(tests):
    found = filter_spans([d[s:e] for _, s, e in matcher(d)])
    print([s.text for s in found], "|", d.text)
```

*Why:* check how the tokenizer splits "£40m" — if "40m" is one token, `LIKE_NUM` won't match it, and you'd need an extra pattern using `SHAPE` ("ddx"). Writing rules means checking tokenization on real examples every time.

**Exercise 3.2** — example approach:

```python
nlp2 = spacy.load("en_core_web_sm")
print([(t.text, t.shape_) for t in nlp2("AB-12345")])
ruler2 = nlp2.add_pipe("entity_ruler", before="ner")
ruler2.add_patterns([
    {"label": "PRODUCT", "pattern": [{"LOWER": "zenbook"}, {"LOWER": "air"}]},
    {"label": "PRODUCT", "pattern": [{"LOWER": "pulse"}, {"LOWER": "pro"}]},
    {"label": "PRODUCT", "pattern": [{"LOWER": "aquablend"}]},
    {"label": "ORDER_ID", "pattern": [{"SHAPE": "XX-dddd"}]},
])
messages = ["My Zenbook Air from order AB-12345 arrived in Dallas with a cracked screen.",
            "Can Sarah in billing refund order CD-99812 for the AquaBlend?",
            "The Pulse Pro stopped charging on Monday.",
            "Order EF-55501 was shipped to Toronto last week.",
            "Google Maps sent the courier to the wrong address in Chicago."]
for d in nlp2.pipe(messages):
    print([(e.text, e.label_) for e in d.ents])
```

*Why:* the first print shows that "AB-12345" stays **one** token, with shape "XX-dddd" (shapes cap runs of the same character type at four, so five digits still show as "dddd"). A three-token pattern would never match — without the ruler, the model even labeled the ID as a TIME. PRODUCT and ORDER_ID now come from the ruler; people, places and dates from the model. Running the ruler first means the model can't overwrite or split your known products.

**Exercise 3.3**

```python
import time
terms = [f"model {i}" for i in range(2000)]
docs = list(nlp.pipe([f"I bought the model {i % 2500} last week" for i in range(1000)],
                     disable=["parser", "ner"]))

pm2 = PhraseMatcher(nlp.vocab, attr="LOWER")
pm2.add("TERMS", list(nlp.tokenizer.pipe(terms)))
m2 = Matcher(nlp.vocab)
m2.add("TERMS", [[{"LOWER": w} for w in term.split()] for term in terms])

for name, matcher_obj in [("PhraseMatcher", pm2), ("Matcher", m2)]:
    t0 = time.perf_counter()
    hits = sum(len(matcher_obj(d)) for d in docs)
    print(f"{name}: {hits} matches in {time.perf_counter() - t0:.2f}s")
```

*Why:* `nlp.tokenizer.pipe` creates pattern Docs with just the tokenizer, which is quick. Both find the same matches; the PhraseMatcher is typically much faster with many patterns, because it looks terms up efficiently instead of trying each pattern. For long lists of exact phrases, it's the right tool.

**Quiz answers**

1. Runs the ruler before the statistical NER, so rule-based entities take priority.
2. The character offsets don't line up with token boundaries.
3. `"?"`: the token is optional (0 or 1 times). `"+"`: one or more times.
4. For long lists of exact phrases — it's faster and simpler.
5. Rules: precise and need no training data. Models: generalize to unseen names and wording.

---

# Chapter 4 — Customizing spaCy Models

### 4.1 Why train?

Pretrained models are trained on general text (news, web pages). They struggle when your domain has:

- **New entity types** (products, drugs, part numbers, legal clauses).
- **Different language** (medical notes, chat messages, code comments).
- **Different conventions** for what counts as an entity.

Check a sample first:

```python
import random
import spacy
from spacy.training import Example

nlp = spacy.load("en_core_web_sm")
for text in ["I ordered the Zenbook Air and the Pulse Pro.", "The AquaBlend 3000 leaks.",
             "Swap my Pulse Pro for a Zenbook Air please."]:
    print([(e.text, e.label_) for e in nlp(text).ents], "|", text)
```

The model labels some products as other things (or misses them) — it has no `PRODUCT` examples like these. Rules (Chapter 3) solve this for a fixed list; **training** helps the model recognize products it has never seen, from context ("I ordered the ___").

### 4.2 Training data format

Training examples pair a text with **character offsets** of each entity:

```python
TRAIN_DATA = [
    ("I ordered the Zenbook Air last week.", {"entities": [(14, 25, "PRODUCT")]}),
    ("The Pulse Pro stopped charging.", {"entities": [(4, 13, "PRODUCT")]}),
    ("My AquaBlend leaks from the bottom.", {"entities": [(3, 12, "PRODUCT")]}),
    ("Can I return the Nova Phone 2?", {"entities": [(17, 29, "PRODUCT")]}),
    ("The Zenbook Air arrived in Dallas.", {"entities": [(4, 15, "PRODUCT"), (27, 33, "GPE")]}),
    ("I love my new StreamBox Mini.", {"entities": [(14, 28, "PRODUCT")]}),
    ("Sarah says the Pulse Pro is great.", {"entities": [(0, 5, "PERSON"), (15, 24, "PRODUCT")]}),
    ("The AquaBlend 3000 is too loud.", {"entities": [(4, 18, "PRODUCT")]}),
    ("Ordered a Nova Phone 2 on Monday.", {"entities": [(10, 22, "PRODUCT"), (26, 32, "DATE")]}),
    ("Is the StreamBox Mini compatible with my TV?", {"entities": [(7, 21, "PRODUCT")]}),
]

for text, ann in TRAIN_DATA[:3]:
    print([text[s:e] for s, e, _ in ann["entities"]])
```

Getting offsets right is the fiddliest part. Always check that the slices print the intended text — and that each span lines up with token boundaries:

```python
def check(nlp, data):
    for text, ann in data:
        doc = nlp.make_doc(text)
        for s, e, label in ann["entities"]:
            if doc.char_span(s, e, label=label) is None:
                print("Misaligned:", repr(text[s:e]), "in", repr(text))
check(nlp, TRAIN_DATA)
print("check done")
```

`nlp.make_doc` only tokenizes, which is all you need for checking. In practice, labels come from an annotation tool (spaCy's companion tool Prodigy, or free tools like Label Studio or doccano), or are bootstrapped from rules and then corrected by hand.

### 4.3 Updating an existing model with a new label

Training means: show the model examples, compare its predictions with the right answers, and nudge its weights to reduce the error — repeated over several passes (**epochs**).

```python
nlp = spacy.load("en_core_web_sm")
ner = nlp.get_pipe("ner")
ner.add_label("PRODUCT")

examples = [Example.from_dict(nlp.make_doc(t), ann) for t, ann in TRAIN_DATA]
optimizer = nlp.resume_training()
other_pipes = [p for p in nlp.pipe_names if p not in ("ner", "tok2vec")]

random.seed(0)
with nlp.select_pipes(disable=other_pipes):
    for epoch in range(20):
        random.shuffle(examples)
        losses = {}
        for batch in spacy.util.minibatch(examples, size=4):
            nlp.update(batch, sgd=optimizer, drop=0.2, losses=losses)
        if epoch % 5 == 0:
            print(f"epoch {epoch:>2}: loss {losses['ner']:.2f}")
```

- `Example.from_dict` pairs an unannotated `Doc` with the correct annotations.
- `resume_training()` returns an optimizer that continues from the pretrained weights.
- Only `ner` (and the shared `tok2vec` it depends on) are updated; the other components are disabled so they aren't changed.
- `drop=0.2` is **dropout**: randomly ignoring 20% of internal signals during training, which reduces memorization.
- The **loss** should fall as the model learns.

Test on sentences it hasn't seen — including new product names and a sentence with no products:

```python
for text in ["I want to return my Nova Phone 2.", "The SkyLight Lamp arrived broken.",
             "Apple opened a store in Austin on Friday."]:
    print([(e.text, e.label_) for e in nlp(text).ents], "|", text)
```

The model now finds products it never saw in training ("SkyLight Lamp") from context alone, and the third sentence keeps its ORG, GPE and DATE — partly because several training examples include old labels (Section 4.4). Don't over-trust it, though: with only ten examples it has learned "capitalized name in a sentence about buying or returning = product", so test on many more sentences — company names next to verbs like "ordered" are a likely failure.

### 4.4 Catastrophic forgetting

Training on only the new label can make the model **forget** what it knew: after many epochs on product sentences, it may stop finding people or places correctly. Remedies:

- Include examples of the **old** entity types in the training data (several of our examples include PERSON, GPE and DATE).
- Generate "revision" examples by running the **original** model on unlabeled text and adding its predictions as extra training data.
- Use fewer epochs and evaluate old labels as well as new ones.

### 4.5 Training a model from scratch

For a completely new domain, start from a blank pipeline:

```python
nlp_new = spacy.blank("en")
ner_new = nlp_new.add_pipe("ner")
ner_new.add_label("PRODUCT")

examples_new = []
for text, ann in TRAIN_DATA:
    product_only = {"entities": [e for e in ann["entities"] if e[2] == "PRODUCT"]}
    examples_new.append(Example.from_dict(nlp_new.make_doc(text), product_only))

optimizer = nlp_new.initialize(lambda: examples_new)
random.seed(0)
for epoch in range(40):
    random.shuffle(examples_new)
    losses = {}
    for batch in spacy.util.minibatch(examples_new, size=4):
        nlp_new.update(batch, sgd=optimizer, drop=0.2, losses=losses)
print("final loss:", round(losses["ner"], 3))
print([(e.text, e.label_) for e in nlp_new("Please replace my StreamBox Mini.").ents])
```

`initialize` sets up the model's weights from the examples. The loss reaches zero — it has memorized ten sentences — and it finds "StreamBox Mini", yet it also labels "Please replace" as a product. A blank model knows nothing about English, so it needs **far more data** than updating a pretrained one; ten sentences is only enough to see the mechanics. Real projects need hundreds to thousands of examples.

### 4.6 Evaluating and saving

Evaluate on **held-out** examples the model never trained on:

```python
TEST_DATA = [
    ("My Nova Phone 2 won't turn on.", {"entities": [(3, 15, "PRODUCT")]}),
    ("The StreamBox Mini remote is missing.", {"entities": [(4, 18, "PRODUCT")]}),
    ("I bought a Zenbook Air for my son.", {"entities": [(11, 22, "PRODUCT")]}),
]
test_examples = [Example.from_dict(nlp.make_doc(t), a) for t, a in TEST_DATA]
scores = nlp.evaluate(test_examples)
print("Precision:", round(scores["ents_p"], 2), " Recall:", round(scores["ents_r"], 2),
      " F1:", round(scores["ents_f"], 2))
print(scores["ents_per_type"].get("PRODUCT"))
```

For NER, precision, recall and F1 count **exact span matches**: "Nova Phone" for "Nova Phone 2" counts as wrong.

Save and reload the whole pipeline:

```python
nlp.to_disk("product_ner_model")
reloaded = spacy.load("product_ner_model")
print([(e.text, e.label_) for e in reloaded("The Pulse Pro is on sale.").ents])
```

### 4.7 Training the production way

For real projects, spaCy recommends its **config-based training** instead of a Python loop:

```bash
python -m spacy init config config.cfg --lang en --pipeline ner --optimize efficiency
python -m spacy train config.cfg --output ./model --paths.train train.spacy --paths.dev dev.spacy
```

The `.spacy` files are training data saved as `DocBin` objects. The config records every setting, which makes training reproducible and easy to version — the same idea as saving a pipeline with `joblib` in earlier courses. The Python loop above is the clearest way to *learn* what training does; the config system is how you'd do it at work.

### Chapter 4 exercises

**Exercise 4.1 — Bootstrap labels with rules.** Write ten new support messages mentioning the products. Use an EntityRuler (Chapter 3) to label them automatically, convert the results into `(text, {"entities": [...]})` format using each entity's `start_char` and `end_char`, and print them. Correct any mistakes by hand.

**Exercise 4.2 — Measure forgetting.** Before and after the training in 4.3, run both the original `en_core_web_sm` and the updated model on five sentences with people, places and organizations but **no products**. Count how many of the original entities each finds. Then retrain with 40 epochs and only product-only examples (drop the PERSON/GPE/DATE annotations). Does forgetting get worse?

```python
general = ["Barack Obama visited Berlin in 2013.", "Amazon opened offices in Seattle.",
           "Angela Merkel met Emmanuel Macron in Paris.", "Toyota is based in Japan.",
           "Serena Williams won in London last July."]
```

**Exercise 4.3 — Save training data properly.** Convert `TRAIN_DATA` into a `DocBin`, save it as `train.spacy`, and load it back to check the entities survived.

```python
from spacy.tokens import DocBin

db = DocBin()
for text, ann in TRAIN_DATA:
    doc = nlp.make_doc(text)
    # TODO: build the entity spans with doc.char_span and set doc.ents
    db.add(doc)
db.to_disk("train.spacy")
```

### Chapter 4 quiz

1. Name two situations where a pretrained NER model needs customizing.
2. What do training examples contain?
3. What is catastrophic forgetting, and how do you reduce it?
4. Why does a blank model need more training data than an updated pretrained one?
5. In NER evaluation, is "Nova Phone" counted as correct when the true entity is "Nova Phone 2"?

### Chapter 4 solutions

**Exercise 4.1**

```python
labeler = spacy.blank("en")
r = labeler.add_pipe("entity_ruler")
r.add_patterns([{"label": "PRODUCT", "pattern": [{"LOWER": "zenbook"}, {"LOWER": "air"}]},
                {"label": "PRODUCT", "pattern": [{"LOWER": "pulse"}, {"LOWER": "pro"}]},
                {"label": "PRODUCT", "pattern": [{"LOWER": "aquablend"}, {"IS_DIGIT": True, "OP": "?"}]},
                {"label": "PRODUCT", "pattern": [{"LOWER": "nova"}, {"LOWER": "phone"}, {"IS_DIGIT": True, "OP": "?"}]},
                {"label": "PRODUCT", "pattern": [{"LOWER": "streambox"}, {"LOWER": "mini"}]}])
messages = ["My zenbook air keeps freezing.", "The Pulse Pro case cracked.", "AquaBlend 3000 motor smells burnt.",
            "Nova Phone 2 battery drains fast.", "StreamBox Mini won't connect.", "Is the Pulse Pro waterproof?",
            "I'd like to swap the AquaBlend for a Zenbook Air.", "The Nova Phone screen flickers.",
            "Where is my StreamBox Mini order?", "Does the Zenbook Air support USB-C?"]
auto = []
for d in labeler.pipe(messages):
    auto.append((d.text, {"entities": [(e.start_char, e.end_char, e.label_) for e in d.ents]}))
for item in auto:
    print(item)
```

*Why:* rules produce consistent, correctly aligned labels quickly. Check each one: optional tokens may grab too much or too little ("AquaBlend 3000" vs. "AquaBlend"). Rule-labeled data teaches the model your products in context, so it can then recognize **new** products the rules don't list.

**Exercise 4.2** — example approach:

```python
general = ["Barack Obama visited Berlin in 2013.", "Amazon opened offices in Seattle.",
           "Angela Merkel met Emmanuel Macron in Paris.", "Toyota is based in Japan.",
           "Serena Williams won in London last July."]
original = spacy.load("en_core_web_sm")

def count_ents(model):
    return sum(len(model(s).ents) for s in general)

print("Original model:", count_ents(original))
print("Updated model (mixed examples, 20 epochs):", count_ents(nlp))

forgetful = spacy.load("en_core_web_sm")
forgetful.get_pipe("ner").add_label("PRODUCT")
prod_only = [Example.from_dict(forgetful.make_doc(t), {"entities": [e for e in a["entities"] if e[2] == "PRODUCT"]})
             for t, a in TRAIN_DATA]
opt = forgetful.resume_training()
with forgetful.select_pipes(disable=[p for p in forgetful.pipe_names if p not in ("ner", "tok2vec")]):
    for _ in range(40):
        random.shuffle(prod_only)
        for batch in spacy.util.minibatch(prod_only, size=4):
            forgetful.update(batch, sgd=opt, drop=0.2)
print("Product-only, 40 epochs:", count_ents(forgetful))
```

*Why:* product-only training tells the model that people and places in those sentences are **not** entities, so it tends to forget them; more epochs make it worse. Mixed examples soften the effect. Always evaluate old labels when you add new ones.

**Exercise 4.3**

```python
from spacy.tokens import DocBin

db = DocBin()
for text, ann in TRAIN_DATA:
    doc = nlp.make_doc(text)
    doc.ents = [doc.char_span(s, e, label=lab) for s, e, lab in ann["entities"]]
    db.add(doc)
db.to_disk("train.spacy")

loaded = list(DocBin().from_disk("train.spacy").get_docs(nlp.vocab))
print(len(loaded), "docs;", [(e.text, e.label_) for e in loaded[4].ents])
```

*Why:* a `DocBin` stores Docs with their annotations compactly — the format `spacy train` expects. Because `check()` passed earlier, every `char_span` lines up and none are `None`.

**Quiz answers**

1. Any two of: new entity types, different language or domain, different labeling conventions.
2. Text plus the correct annotations — for NER, character offsets and labels of each entity.
3. Forgetting old abilities when training only on new examples; include old-label examples, add "revision" examples from the original model, and evaluate old labels.
4. It starts with no knowledge of language; a pretrained model already understands words and context and only needs to learn the new task.
5. No — NER metrics count exact span matches.

---

# Course project — News Entity Extractor

### The brief

An analyst team tracks company news. They want a tool that reads articles and extracts **companies, people, places, money amounts and dates** — plus a custom entity type, **PRODUCT** (the products the companies announce), which the standard model doesn't know.

### Data

**BBC News dataset** (2,225 articles from 2004–2005 in five categories; widely mirrored, e.g. on Kaggle as "BBC News Classification"), or a selection of articles from **CC-News** on the Hugging Face Hub. Use the business and technology sections.

### Steps

1. **Repo and README** (`news-entity-extractor`), problem statement first.
2. **Baseline extraction.** Run `en_core_web_sm` (and `_md` or `_lg`) over the articles with `nlp.pipe`. Build a table of entities: article, text, label, sentence.
3. **Analysis.** Most-mentioned organizations and people; money amounts per article; a co-occurrence table (which companies appear together).
4. **Rules.** An EntityRuler for known product names (start with 30–50 from the articles), plus Matcher patterns for money with scale words and for percentage changes ("rose 5%").
5. **Labels.** Use the rules to pre-label 300+ sentences with PRODUCT, then **hand-correct** at least 100 of them. Keep 20% as a test set.
6. **Train.** Update the NER model with PRODUCT, including old-label examples to limit forgetting. Use the config-based `spacy train` if you can.
7. **Evaluate** on the test set: precision, recall and F1 for PRODUCT and for the original labels, before and after training.
8. **Relationships.** Use dependency patterns to extract "COMPANY → launched/acquired/announced → PRODUCT/COMPANY" triples.
9. **Package.** Save the pipeline; write `extract.py` that reads a folder of text files and writes a CSV of entities and triples.
10. **README** for the analysts: what's extracted, how accurate each entity type is, and known failure modes.

### What "done" looks like

| Area | Done when… |
|---|---|
| Extraction | Entities table from the full dataset with `nlp.pipe` |
| Rules | Ruler and Matcher patterns, with examples of what they catch and miss |
| Labels | 100+ hand-corrected sentences; held-out test set |
| Training | PRODUCT learned; old labels evaluated before and after |
| Relations | Triples extracted with dependency patterns |
| Packaging | Saved pipeline and a working `extract.py` |

### Stretch goals

- Compare your trained model with the Hugging Face NER model from Course 13 on the shared labels.
- Add **entity linking**: map different spellings ("Microsoft Corp", "Microsoft") to one canonical name.
- Track sentiment around each company (Course 13's sentiment pipeline on the sentences that mention it).

---

# Cheat sheet

```python
nlp = spacy.load("en_core_web_sm")            # _md / _lg for word vectors
doc = nlp(text); docs = nlp.pipe(texts, batch_size=256)
t.text, t.lemma_, t.pos_, t.tag_, t.dep_, t.head, t.ent_type_, t.shape_, t.is_stop, t.like_num
doc.sents; doc.ents; doc[2:5]; doc.char_span(start, end, label="X")
spacy.explain("GPE"); nlp.pipe_names; nlp.select_pipes(disable=["parser"])
displacy.render(doc, style="ent")             # or "dep"

# Rules
ruler = nlp.add_pipe("entity_ruler", before="ner"); ruler.add_patterns([{"label": ..., "pattern": ...}])
Matcher(nlp.vocab).add("NAME", [[{"LOWER": "x"}, {"LIKE_NUM": True, "OP": "?"}]])
PhraseMatcher(nlp.vocab, attr="LOWER").add("NAME", list(nlp.pipe(terms)))
from spacy.util import filter_spans

# Training
nlp.get_pipe("ner").add_label("PRODUCT")
Example.from_dict(nlp.make_doc(text), {"entities": [(start, end, "PRODUCT")]})
opt = nlp.resume_training()     # or nlp.initialize(lambda: examples) for a blank model
nlp.update(batch, sgd=opt, drop=0.2, losses=losses)
nlp.evaluate(test_examples); nlp.to_disk("dir"); spacy.load("dir")
```

| Situation | Reach for |
|---|---|
| Fixed list of names or codes | EntityRuler / PhraseMatcher |
| Patterns over token attributes | Matcher |
| Fixed formats (IDs, phones) | Regex + `char_span` |
| Open-ended names in a new domain | Train NER (start from a pretrained model) |
| Relationships between words | Dependency parse |
| Only need tokens or sentences, fast | Blank pipeline + `sentencizer`, or disable components |

# Glossary

- **Language object (`nlp`):** tokenizer plus a pipeline of components.
- **`Doc` / `Token` / `Span`:** processed text / one token / a slice of tokens.
- **Pipeline component:** a step that adds annotations (tagger, parser, ner…).
- **POS tag:** a word's grammatical category.
- **Dependency parse / head:** links between words / the word another depends on.
- **Lexeme / StringStore:** a context-free word type / spaCy's store of strings by hash.
- **Named entity / IOB:** a real-world name with a type / Begin–Inside–Outside labeling scheme.
- **EntityRuler / Matcher / PhraseMatcher:** rule-based entities / token-attribute patterns / exact phrase lists.
- **Training example:** text plus correct annotations.
- **Epoch / loss / dropout:** one pass over the data / the error being reduced / randomly ignoring signals during training to reduce memorization.
- **Catastrophic forgetting:** losing old abilities when training on new examples only.
- **DocBin:** spaCy's compact format for storing annotated Docs.

**Next:** Course 15 — Feature Engineering for NLP in Python.
