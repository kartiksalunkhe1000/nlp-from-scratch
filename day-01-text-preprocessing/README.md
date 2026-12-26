<div align="center">

[🏠 Home](../README.md) · **Day 1 of 3** · [Next: Day 2 →](../day-02-text-vectorization/README.md)

# 🧹 Day 1 — Text Preprocessing & Cleaning

![Date](https://img.shields.io/badge/Date-25%20Dec%202026-informational?style=flat-square)
![Library](https://img.shields.io/badge/Library-NLTK-154f5b?style=flat-square)
![Code](https://img.shields.io/badge/Script-text__preprocessing.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Goal

Learn the core NLP vocabulary and turn messy raw text into clean, structured words using **Python + NLTK**.

> 💡 **Think of it like a school notebook:**
> - **Corpus** = the whole notebook (all text)
> - **Document** = a single page or sentence
> - **Vocabulary** = the list of *unique* words you used (no duplicates!)

```mermaid
flowchart LR
    A["📝 Raw Paragraph"] --> B["✂️ Tokenize\n(Sentences & Words)"]
    B --> C["🧽 Lowercase & Clean\n(Regex)"]
    C --> D["🚫 Drop Stopwords\n(the, is, am...)"]
    D --> E["🌱 Stem or Lemmatize"]
    E --> F["🏷️ POS Tag & NER"]
```

---

## 🧩 Concepts Covered

### 1️⃣ Tokenization (Breaking Text into Pieces)
- **Sentence Tokenization:** Splits a paragraph into sentences (`sent_tokenize`).
- **Word Tokenization:** Splits a sentence into individual words/tokens.

| Tokenizer | How It Splits | Best To Remember |
| --- | --- | --- |
| `word_tokenize()` | Normal words + punctuation; keeps `'s` together | Best all-rounder |
| `wordpunct_tokenize()` | Splits *every* punctuation mark (`'`, `s`, `.`) | Very strict splitting |
| `TreebankWordTokenizer()` | Keeps inner dots attached; splits only the final `.` | Classic Penn Treebank style |

---

### 2️⃣ Stemming vs Lemmatization

| Feature | 🪓 Stemming | 📖 Lemmatization |
| --- | --- | --- |
| **How it works** | Chops off prefix/suffix letters | Looks up the real dictionary base word (*Lemma*) |
| **Example** | `history` → `histori` ❌ | `history` → `history` ✅ |
| **Speed** | ⚡ Faster | 🐢 Slightly slower |
| **Best for** | Spam detection, search indexing | Chatbots, Q&A, text summarization |

**3 NLTK Stemmers:**
- `PorterStemmer` — classic and most popular
- `RegexpStemmer` — uses your own regex rule (e.g., `ing$|s$|ed$|able$`)
- `SnowballStemmer` — improved version of Porter (`fairly` → `fair` instead of `fairli`)

**Lemmatization Tip:** Always pass the Part of Speech (`pos='v'` verb, `'n'` noun, `'a'` adjective, `'r'` adverb) to `WordNetLemmatizer` for accurate results!

---

### 3️⃣ Stopwords Removal
Common words like `i`, `am`, `the`, `is`, `with` appear everywhere and rarely carry strong meaning.
- **Pro Tip:** Convert the list to a Python `set()` — lookup becomes super fast!

---

### 4️⃣ Parts of Speech (POS) Tagging
Labels every word with its grammar role. Remember: `nltk.pos_tag()` takes a **list of words**, not a raw string!

<details>
<summary><b>📋 Open POS Tags Cheat Sheet</b></summary>

<br>

| Tag | Meaning | Tag | Meaning |
| --- | --- | --- | --- |
| `NN` / `NNS` | Noun (singular / plural) | `VB` / `VBD` | Verb (base / past) |
| `NNP` / `NNPS` | Proper Noun (singular / plural) | `VBG` / `VBN` | Verb (gerund / past participle) |
| `JJ` / `JJR` / `JJS` | Adjective (base / comp. / super.) | `VBP` / `VBZ` | Verb (present) |
| `RB` / `RBR` / `RBS` | Adverb (base / comp. / super.) | `DT` | Determiner (`a`, `an`, `the`) |
| `PRP` / `PRP$` | Pronoun / Possessive | `IN` | Preposition / subordinating conj. |
| `CC` | Coordinating conj. (`and`, `but`) | `CD` | Number / digit |
| `MD` | Modal (`can`, `will`, `must`) | `TO` | The word `to` |
| `WDT` / `WP` / `WRB` | Wh-determiner / pronoun / adverb | `RP` | Particle (`give up`) |

</details>

---

### 5️⃣ Named Entity Recognition (NER)
Like taking a highlighter to a newspaper and automatically marking:
- 👤 **Person** (`Virat Kohli`)
- 🏢 **Organization** (`ISRO`)
- 📍 **Location** (`Mumbai`, `India`)
- 📅 **Date / Time / Money / Percent**

---

## 🌍 Real World Usage

- 💬 Chatbots & Q&A assistants
- 📧 Email spam filters
- ⭐ Product review sentiment analysis
- 📰 Automatic entity extraction from news
- 📝 Text summarization

---

## ✅ What I Learned

- [x] Corpus, Document, Vocabulary, and Tokenization
- [x] Differences between 3 NLTK word tokenizers
- [x] Stemming vs Lemmatization trade-offs
- [x] Fast stopword removal using `set()`
- [x] POS tagging and basic Named Entity Recognition (NER)

---

## ▶️ How to Run

```bash
pip install nltk
python text_preprocessing.py
```

---

<div align="center">

[🏠 Home](../README.md) · [Next: Day 2 →](../day-02-text-vectorization/README.md)

</div>
