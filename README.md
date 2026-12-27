<div align="center">

# 🧠 NLP From Scratch 🚀

**My hands-on journey from cleaning raw text to building ANNs, LSTMs, GRUs & Next-Word Predictors — in simple English with runnable Python code.**

![Days Completed](https://img.shields.io/badge/Progress-4%20%2F%204%20Days-2ea44f?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-Preprocessing-154f5b?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-DL%20Math-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Vectorization-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

[📚 Daily Roadmap](#-daily-roadmap) • [🧪 Quick Start](#-quick-start) • [🔮 What's Next](#-whats-next) • [🤝 Connect](#-connect-with-me)

</div>

---

## 💡 The Big Picture

Computers don't read English or Hindi — they only understand **numbers (`0, 1, 2...`)**.
Every NLP & Deep Learning project follows one simple story:

```mermaid
flowchart LR
    A["📝 Raw Text"] --> B["🧹 Clean & Tokenize\n(Day 1)"]
    B --> C["🔢 Convert to Numbers\n(Day 2)"]
    C --> D["🧠 Simple RNN\n(Day 3)"]
    D --> E["🚀 ANN, LSTM, GRU &\nNext-Word Predictor (Day 4)"]
```

---

## 📚 Daily Roadmap

| Day | Date | Module | Key Concepts | Notes | Code | Status |
| :-: | :-: | --- | --- | :-: | :-: | :-: |
| **01** | 25 Dec 2026 | **Text Preprocessing** | Tokenization, Stemming, Lemmatization, Stopwords, POS Tagging, NER | [📖 Notes](./day-01-text-preprocessing/README.md) | [🐍 Code](./day-01-text-preprocessing/text_preprocessing.py) | ✅ Done |
| **02** | 26 Dec 2026 | **Text to Numbers** | One-Hot Encoding, BoW, N-Grams, TF-IDF, Word2Vec (CBOW / Skip-Gram), Avg Word2Vec | [📖 Notes](./day-02-text-vectorization/README.md) | [🐍 Code](./day-02-text-vectorization/text_vectorization.py) | ✅ Done |
| **03** | 27 Dec 2026 | **Simple RNN** | ANN vs RNN, Forward Pass, Parameter Count, BPTT, Vanishing Gradient | [📖 Notes](./day-03-simple-rnn/README.md) | [🐍 Code](./day-03-simple-rnn/simple_rnn.py) | ✅ Done |
| **04** | 27 Dec 2026 | **ANN, LSTM, GRU & Next-Word App** | Activations, Optimizers, Loss Functions, Dropout, Early Stopping, LSTM Gates, Peephole, GRU, Next-Word Pipeline | [📖 Notes](./day-04-ann-lstm-gru/README.md) | [🐍 3 Demos](./day-04-ann-lstm-gru/README.md#-subfolders) | ✅ Done |

<details>
<summary><b>⚡ Quick TL;DR — Click to peek inside each day</b></summary>

<br>

- **Day 1 — Cleaning Text:** Split paragraphs into sentences/words, drop noisy stopwords (`the`, `is`, `am`), cut words with Stemming or normalize cleanly with Lemmatization, and tag grammar (POS) + names/places (NER).
- **Day 2 — Counting → Meaning:** Start with sparse counts (`OHE`, `BoW`, `N-Grams`, `TF-IDF`) and upgrade to dense meaning-aware vectors (`Word2Vec`: `king - man + woman ≈ queen`).
- **Day 3 — Reading in Order:** Unlike ANNs, RNNs remember previous words via hidden state. On long sentences, Sigmoid's tiny max derivative (`0.25`) shrinks gradients toward `0` (`0.25^50 ≈ 7.89e-31`) — motivating LSTMs & GRUs!
- **Day 4 — Long Memory & Real Apps:** Master ANN building blocks (Activations, Optimizers, Loss Functions, Early Stopping, Dropout, Tuning), fix vanishing gradients with **LSTM (3 gates + cell state)** & **GRU (2 gates + 1 state)**, and build an end-to-end **Next-Word Prediction** pipeline!

</details>

---

## 🎯 My Daily Rules

1. 📖 Learn one core NLP theme in simple English
2. 🐍 Build & run clean, self-contained Python examples
3. ✍️ Write notes anyone can understand in 3 minutes
4. 🚀 Commit to GitHub & share progress on LinkedIn & X

---

## 🗂️ Repository Structure

```text
nlp-from-scratch/
├── 📄 README.md                        # You are here!
├── 📄 LICENSE                          # MIT License
├── 📄 .gitignore                       # Standard Python ignores
│
├── 📁 day-01-text-preprocessing/       # 25 Dec 2026 — Cleaning text with NLTK
│   ├── README.md
│   └── text_preprocessing.py
│
├── 📁 day-02-text-vectorization/       # 26 Dec 2026 — Turning text into vectors
│   ├── README.md
│   └── text_vectorization.py
│
├── 📁 day-03-simple-rnn/               # 27 Dec 2026 — Sequence models & math
│   ├── README.md
│   └── simple_rnn.py
│
└── 📁 day-04-ann-lstm-gru/             # 27 Dec 2026 — ANN, LSTM, GRU & Next-Word App
    ├── README.md
    ├── 📁 01-ann-fundamentals/
    ├── 📁 02-lstm-and-gru-architecture/
    └── 📁 03-next-word-prediction/
```

---

## 🧪 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/kartiksalunkhe1000/nlp-from-scratch.git
cd nlp-from-scratch

# 2. Install dependencies
pip install nltk numpy scikit-learn

# 3. Run any day!
python day-01-text-preprocessing/text_preprocessing.py
python day-02-text-vectorization/text_vectorization.py
python day-03-simple-rnn/simple_rnn.py
python day-04-ann-lstm-gru/01-ann-fundamentals/ann_concepts_demo.py
python day-04-ann-lstm-gru/02-lstm-and-gru-architecture/lstm_gru_gates_demo.py
python day-04-ann-lstm-gru/03-next-word-prediction/next_word_pipeline_demo.py
```

> **Tip:** Days 2, 3, and 4 run completely offline using pure Python, NumPy, and scikit-learn! Day 1 downloads small NLTK packages on its first run.

---

## 🔮 What's Next

- [x] LSTM & GRU (fixing the Vanishing Gradient problem)
- [x] Next-Word Prediction Pipeline (LSTM vs GRU)
- [ ] Bidirectional RNN
- [ ] Encoder–Decoder Architecture
- [ ] Self-Attention Mechanism
- [ ] Transformers & Modern LLMs

---

## 🤝 Connect With Me

<div align="center">

I'm learning in public and documenting every step. Feel free to ⭐ the repo or say hello!

[![GitHub](https://img.shields.io/badge/GitHub-kartiksalunkhe1000-181717?style=for-the-badge&logo=github)](https://github.com/kartiksalunkhe1000)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Kartik%20Salunkhe-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kartik-salunkhe-07b3aa399/)
[![X](https://img.shields.io/badge/X-@KartikS25022004-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/KartikS25022004)

</div>
