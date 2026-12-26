# Day 2 - Text to Numbers: Vectorization & Word2Vec (26 Dec 2026)

## Goal

Learn how to convert cleaned text into numbers (vectors) so machine learning models can understand it — starting from simple counting methods to dense Word2Vec embeddings.

---

## Concepts Covered

### 1. One-Hot Encoding (OHE)
Each unique word gets a binary vector with size equal to the vocabulary size: `1` at its own position and `0` everywhere else.
- **Example:** Vocabulary = `["apple", "banana", "mango"]` → `apple` = `[1, 0, 0]`, `banana` = `[0, 1, 0]`, `mango` = `[0, 0, 1]`.
- **Pros:** Very simple to understand.
- **Cons:** Creates huge sparse vectors (mostly zeros), loses word order, and does not capture word meaning.

### 2. Bag of Words (BoW)
Treats each sentence like a bag of words and counts word appearances without caring about order.
- **Binary BoW:** `1` if the word is present, `0` if not.
- **Count BoW:** Total number of times the word appears in the sentence.
- **Pros:** Fixed-size vectors for every sentence, easy to implement.
- **Cons:** Sparse matrix, ignores word order (`"good boy"` and `"boy good"` look identical), Out-of-Vocabulary (OOV) problem, ignores meaning and importance.

### 3. N-Grams
Groups neighboring words together to capture short context.
- **Unigram `(1, 1)`:** Single words (`"not"`, `"good"`).
- **Bigram `(2, 2)`:** Pairs of consecutive words (`"not good"`).
- **Trigram `(3, 3)`:** Groups of three words (`"food is not"`).
- Useful for catching negation like `"not good"` vs `"good"`.

### 4. TF-IDF (Term Frequency - Inverse Document Frequency)
Gives higher weight to words that appear often in one sentence, and lower weight to words that appear in almost every sentence.
- **TF:** `(count of word in sentence) / (total words in sentence)`
- **IDF:** `log(total sentences / sentences containing the word)`
- **Score:** `TF * IDF`
- **Pros:** Highlights important words and produces fixed-size vectors.
- **Cons:** Still sparse and still has the OOV problem.

### 5. Word Embeddings & Word2Vec
Maps each word to a small, dense vector (e.g., 300 numbers) that captures **meaning**:
- Similar words (`happy`, `excited`) sit close together in vector space.
- Opposite words (`happy`, `angry`) sit farther apart.
- **Vector Math:** `king - man + woman ≈ queen`.
- **Cosine Similarity:** Measures the angle between two word vectors to check how similar they are.

### 6. CBOW vs Skip-Gram
| Feature | CBOW (Continuous Bag of Words) | Skip-Gram |
| --- | --- | --- |
| How it works | Uses surrounding context words to predict the middle target word. | Uses the middle target word to predict surrounding context words. |
| Example (`"the cat sits on the mat"`) | `[cat, on]` → `sits` | `sits` → `cat`, `on` |
| Best for | Faster training | Better for rare words |

*(Important: Context Window Size and Embedding Dimension are two different settings.)*

### 7. Average Word2Vec
Word2Vec creates one vector per word, but ML models usually need one vector per sentence. **Average Word2Vec** takes the element-wise average of all word vectors in a sentence.
- **Limitation:** Averaging loses word order.

---

## Real World Usage

Used in:
- Email spam vs ham classification
- Sentiment analysis
- Search engines and document ranking
- Recommendation systems
- Text similarity detection

---

## What I Learned

- Converting text to vectors using One-Hot Encoding, BoW, N-Grams, and TF-IDF
- Why sparsity and word order are big limits of count-based methods
- How Word2Vec stores meaning inside dense vectors
- Difference between CBOW and Skip-Gram training pairs
- How Average Word2Vec builds a single vector for a full sentence

---

## How to Run

```bash
pip install numpy scikit-learn
python text_vectorization.py
```

*(Optional for pre-trained Google News Word2Vec using Gensim: `pip install gensim`.)*
