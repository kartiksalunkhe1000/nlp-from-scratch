<div align="center">

[← Prev: Day 1](../day-01-text-preprocessing/README.md) · [🏠 Home](../README.md) · [Next: Day 3 →](../day-03-simple-rnn/README.md)

# 🔢 Day 2 — Text to Numbers: Vectorization & Word2Vec

![Date](https://img.shields.io/badge/Date-26%20Dec%202026-informational?style=flat-square)
![Libraries](https://img.shields.io/badge/Libraries-NumPy%20%7C%20scikit--learn-F7931E?style=flat-square)
![Code](https://img.shields.io/badge/Script-text__vectorization.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Goal

Transform clean text into **number vectors** so ML models can read it — progressing from simple counting tricks to meaning-aware **Word2Vec embeddings**.

```mermaid
flowchart LR
    A["1️⃣ One-Hot Encoding\n(Binary slots)"] --> B["2️⃣ Bag of Words\n(Word counts)"]
    B --> C["3️⃣ N-Grams\n(Word pairs)"]
    C --> D["4️⃣ TF-IDF\n(Important words)"]
    D --> E["5️⃣ Word2Vec\n(True meaning!)"]
```

---

## 🧩 Concepts Covered

### 1️⃣ One-Hot Encoding (OHE)
> 💡 **Attendance sheet idea:** If your class has `[good, bad, pizza]`, then `good = [1, 0, 0]`, `bad = [0, 1, 0]`, `pizza = [0, 0, 1]`.

- **Pros:** Super easy to understand.
- **Cons:** Huge sparse matrix (mostly zeros), zero understanding of word order or meaning.

---

### 2️⃣ Bag of Words (BoW)
Toss all words from a sentence into a bag and count them — order doesn't matter!
- **Binary BoW:** `1` if present, `0` if missing.
- **Count BoW:** Exact number of times a word appears.
- **Limits:** Sparse vectors, ignores word order (`"good boy"` == `"boy good"`), Out-of-Vocabulary (OOV) issue.

---

### 3️⃣ N-Grams (Keeping Short Context)
Look at neighboring word groups instead of lonely single words:
- **Unigram `(1, 1)`:** `"food"`, `"not"`, `"good"`
- **Bigram `(2, 2)`:** `"food not"`, `"not good"` *(catches negation!)*
- **Trigram `(3, 3)`:** `"food is not"`

---

### 4️⃣ TF-IDF (Smart Weighting)
Rewards words that appear **often in one sentence** but **rarely across the whole corpus**:
- **TF** = `(word count in sentence) / (total words in sentence)`
- **IDF** = `log(total sentences / sentences containing the word)`
- **Score** = `TF × IDF`

Words appearing in every sentence get `IDF = log(1) = 0`!

---

### 5️⃣ Word Embeddings & Word2Vec
Replaces huge sparse vectors with **small, dense vectors** (e.g., `300` numbers) that capture **meaning**:
- 😊 `happy` & `excited` sit **close together**
- 😡 `happy` & `angry` sit **far apart**
- ✨ **Vector Math:** `king - man + woman ≈ queen`
- 📐 **Cosine Similarity:** Measures the angle between two word vectors

### CBOW vs Skip-Gram

| Feature | CBOW (Continuous Bag of Words) | Skip-Gram |
| --- | --- | --- |
| **Direction** | Context words → predict middle word | Middle word → predict context words |
| **Example** (`"the cat sits on the mat"`) | `[cat, on]` → `sits` | `sits` → `cat`, `on` |
| **Strength** | Faster training | Better for **rare words** |

> ⚠️ **Remember:** *Context Window Size* and *Embedding Dimension* are two completely different settings!

---

### 6️⃣ Average Word2Vec
Word2Vec gives one vector per **word**, while ML models usually want one vector per **sentence**.
Take the **element-wise average** of all word vectors in the sentence → one clean fixed-size vector! *(Trade-off: loses word order.)*

---

## 🌍 Real World Usage

- 🚫 Spam vs Ham classifiers
- ❤️ Customer review sentiment analysis
- 🔎 Search engines & document ranking
- 🎬 Content & product recommendations
- 📄 Finding similar documents

---

## ✅ What I Learned

- [x] One-Hot Encoding, Bag of Words, N-Grams, and TF-IDF
- [x] Why sparse count vectors miss word order & meaning
- [x] How Word2Vec stores relationships in dense vectors
- [x] CBOW vs Skip-Gram training pairs
- [x] Turning word vectors into a sentence vector with Average Word2Vec

---

## ▶️ How to Run

```bash
pip install numpy scikit-learn
python text_vectorization.py
```

> **Note:** Uses tiny toy vectors so it runs instantly offline without downloading the 1.6 GB Google News model! (For real 300-dim vectors, try `pip install gensim` and `api.load('word2vec-google-news-300')`.)

---

<div align="center">

[← Prev: Day 1](../day-01-text-preprocessing/README.md) · [🏠 Home](../README.md) · [Next: Day 3 →](../day-03-simple-rnn/README.md)

</div>
