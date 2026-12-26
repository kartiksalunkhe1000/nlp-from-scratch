# Day 1 - Text Preprocessing & Cleaning (25 Dec 2026)

## Goal

Understand the basic terms of NLP and learn how to clean raw text using Python and NLTK before converting it into numbers.

> **Basic Idea:** Computers only understand numbers (0, 1, 2...). The NLP pipeline is:
> **Clean Text → Split into Tokens → Convert to Numbers → Train ML/DL Model**

---

## Concepts Covered

### 1. Basic Terminologies
- **Corpus:** The full collection of text (all paragraphs or documents).
- **Document:** A smaller unit inside the corpus (usually one sentence).
- **Vocabulary:** The list of unique words in the corpus. The count of unique words is the **Vocabulary Size**.
- **Tokenization:** Splitting big text into small pieces (tokens).
  - **Sentence Tokenization:** Splitting a paragraph into sentences.
  - **Word Tokenization:** Splitting a sentence into words.

### 2. Word Tokenization Types (NLTK)
| Tokenizer | How It Splits |
| --- | --- |
| `word_tokenize()` | Splits words and punctuation; keeps contractions like `'s` together. |
| `wordpunct_tokenize()` | Splits every punctuation mark separately (`'`, `s`, `.`). |
| `TreebankWordTokenizer()` | Keeps inner periods attached to words; separates only the final period. |

### 3. Stemming
Cuts prefixes or suffixes from a word to get its rough root form (e.g., `playing` → `play`). It is fast, but sometimes produces non-dictionary words (e.g., `history` → `histori`).
- **PorterStemmer:** Classic and most common stemmer.
- **RegexpStemmer:** Cuts words using your own custom regex rules (e.g., `ing$|s$|e$|able$`).
- **SnowballStemmer:** Improved version of PorterStemmer (better results on words like `fairly` → `fair`).

### 4. Lemmatization
Converts a word into its **real dictionary base form** called a **Lemma** (e.g., `am/are/is` → `be`, `history` → `history`). Uses WordNet dictionary and works better when you pass the Part of Speech (`pos='v'` for verb, `'n'` for noun, `'a'` for adjective, `'r'` for adverb).

### 5. Stopwords Removal
Removes common helper words like `i`, `am`, `the`, `is`, `with` that do not add much meaning. Converting the stopwords list to a Python `set()` makes lookup much faster.

### 6. Parts of Speech (POS) Tagging
Labels each word with its grammar role (Noun, Verb, Adjective, etc.). Note that `nltk.pos_tag()` needs a **list of words**, not a raw string.

Common POS Tags Cheat Sheet:

| Tag | Meaning | Tag | Meaning |
| --- | --- | --- | --- |
| `NN` / `NNS` | Noun (singular / plural) | `VB` / `VBD` | Verb (base / past) |
| `NNP` / `NNPS` | Proper Noun (singular / plural) | `VBG` / `VBN` | Verb (gerund / past participle) |
| `JJ` / `JJR` / `JJS` | Adjective (base / comparative / superlative) | `VBP` / `VBZ` | Verb (present) |
| `RB` / `RBR` / `RBS` | Adverb (base / comparative / superlative) | `DT` | Determiner (`a`, `an`, `the`) |
| `PRP` / `PRP$` | Pronoun / Possessive pronoun | `IN` | Preposition / subordinating conj. |
| `CC` | Coordinating conjunction (`and`, `but`) | `CD` | Number / cardinal digit |
| `MD` | Modal (`can`, `will`, `must`) | `TO` | The word `to` |
| `WDT` / `WP` / `WRB` | Wh-determiner / pronoun / adverb | `RP` | Particle (`give up`) |

### 7. Named Entity Recognition (NER)
Automatically finds and labels real-world entities in text:
- **Person** (e.g., `Virat Kohli`)
- **Organization** (e.g., `ISRO`)
- **Location** (e.g., `Bengaluru`)
- **Date / Time / Money / Percent**

### 8. Complete NLP Workflow
1. **Preprocess:** Tokenize, lowercase, remove extra symbols with regex.
2. **Clean Further:** Remove stopwords, apply stemming or lemmatization.
3. **Vectorize:** Convert text to numbers (One-Hot Encoding, BoW, TF-IDF, Word2Vec).
4. **Train & Evaluate:** Feed numbers into an ML or DL model.

---

## Real World Usage

Used in:
- Chatbots and Q&A systems
- Spam filters
- Sentiment analysis for product reviews
- News article entity extraction
- Text summarization

---

## What I Learned

- Corpus, Document, Vocabulary, and Tokenization
- Difference between 3 NLTK word tokenizers
- Stemming vs Lemmatization (speed vs dictionary accuracy)
- Removing stopwords efficiently using `set()`
- POS tagging and basic Named Entity Recognition (NER)

---

## How to Run

```bash
pip install nltk
python text_preprocessing.py
```
