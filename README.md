<div align="center">

# 🧠 NLP From Scratch 🚀

**My hands-on journey from cleaning raw text to mastering Bi-RNNs, Seq2Seq, Attention & Transformers — in simple English with runnable Python code.**

![Days Completed](https://img.shields.io/badge/Progress-5%20%2F%205%20Days-2ea44f?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-Preprocessing-154f5b?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-DL%20%26%20Attention-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Vectorization-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

[📚 Daily Roadmap](#-daily-roadmap) • [🧪 Quick Start](#-quick-start) • [🔮 What's Next](#-whats-next) • [🤝 Connect](#-connect-with-me)

</div>

---

## 💡 The Big Picture

Computers don't read English or Hindi — they only understand **numbers (`0, 1, 2...`)**.
Here is the full journey from raw text to modern LLMs:

```mermaid
flowchart LR
    A["📝 Raw Text\n(Day 1)"] --> B["🔢 Vectors\n(Day 2)"]
    B --> C["🧠 Simple RNN\n(Day 3)"]
    C --> D["🚀 ANN, LSTM & GRU\n(Day 4)"]
    D --> E["⚡ Bi-RNN & Transformers\n(Day 5)"]
```

---

## 📚 Daily Roadmap

| Day | Date | Module | Key Concepts | Notes | Code | Status |
| :-: | :-: | --- | --- | :-: | :-: | :-: |
| **01** | 25 Dec 2026 | **Text Preprocessing** | Tokenization, Stemming, Lemmatization, Stopwords, POS Tagging, NER | [📖 Notes](./day-01-text-preprocessing/README.md) | [🐍 Code](./day-01-text-preprocessing/text_preprocessing.py) | ✅ Done |
| **02** | 26 Dec 2026 | **Text to Numbers** | One-Hot Encoding, BoW, N-Grams, TF-IDF, Word2Vec (CBOW / Skip-Gram), Avg Word2Vec | [📖 Notes](./day-02-text-vectorization/README.md) | [🐍 Code](./day-02-text-vectorization/text_vectorization.py) | ✅ Done |
| **03** | 27 Dec 2026 | **Simple RNN** | ANN vs RNN, Forward Pass, Parameter Count, BPTT, Vanishing Gradient | [📖 Notes](./day-03-simple-rnn/README.md) | [🐍 Code](./day-03-simple-rnn/simple_rnn.py) | ✅ Done |
| **04** | 27 Dec 2026 | **ANN, LSTM, GRU & Next-Word App** | Activations, Optimizers, Loss Functions, Dropout, Early Stopping, LSTM Gates, GRU, Next-Word Pipeline | [📖 Notes](./day-04-ann-lstm-gru/README.md) | [🐍 3 Demos](./day-04-ann-lstm-gru/README.md#-subfolders) | ✅ Done |
| **05** | 29 Dec 2026 | **Bi-RNN, Seq2Seq & Transformers** | Bidirectional RNN, Seq2Seq, Bahdanau Attention, Self-Attention (Q/K/V), Multi-Head, Positional Encoding, LayerNorm, Masked & Cross-Attention, Interview Q&A & Practice | [📖 Notes](./day-05-birnn-transformers/README.md) | [🐍 4 Demos](./day-05-birnn-transformers/README.md#-subfolders) | ✅ Done |

<details>
<summary><b>⚡ Quick TL;DR — Click to peek inside each day</b></summary>

<br>

- **Day 1 — Cleaning Text:** Split paragraphs into sentences/words, drop stopwords, normalize with Stemming/Lemmatization, tag grammar (POS) + names/places (NER).
- **Day 2 — Counting → Meaning:** Start with sparse counts (`OHE`, `BoW`, `N-Grams`, `TF-IDF`) and upgrade to dense meaning-aware vectors (`Word2Vec`: `king - man + woman ≈ queen`).
- **Day 3 — Reading in Order:** RNNs carry memory across words, but Sigmoid's tiny max derivative (`0.25`) causes vanishing gradients (`0.25^50 ≈ 7.89e-31`).
- **Day 4 — Long Memory & Real Apps:** ANN building blocks + **LSTM (3 gates + cell state)** & **GRU (2 gates, ~25% fewer params)** + end-to-end **Next-Word Prediction** pipeline.
- **Day 5 — Modern AI Foundations:** Read both ways (**Bi-RNN**), solve the Seq2Seq bottleneck (**Attention**), go fully parallel (**Transformer Encoder & Decoder**: `Q/K/V`, Multi-Head, Positional Encoding, Add & Norm, Causal & Cross-Attention), plus 16 Interview Q&A and verified numericals!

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
├── 📁 day-02-text-vectorization/       # 26 Dec 2026 — Turning text into vectors
├── 📁 day-03-simple-rnn/               # 27 Dec 2026 — Sequence models & math
├── 📁 day-04-ann-lstm-gru/             # 27 Dec 2026 — ANN, LSTM, GRU & Next-Word App
└── 📁 day-05-birnn-transformers/       # 29 Dec 2026 — Bi-RNN, Seq2Seq, Attention & Transformers
    ├── README.md
    ├── 📁 01-birnn-seq2seq-attention/
    ├── 📁 02-transformers-encoder/
    ├── 📁 03-transformers-decoder/
    └── 📁 04-cheat-sheet-interview-practice/
```

---

## 🧪 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/kartiksalunkhe1000/nlp-from-scratch.git
cd nlp-from-scratch

# 2. Install dependencies
pip install nltk numpy scikit-learn

# 3. Run Day 5 Transformer demos (pure NumPy, works offline!)
python day-05-birnn-transformers/01-birnn-seq2seq-attention/birnn_and_attention_demo.py
python day-05-birnn-transformers/02-transformers-encoder/encoder_math_demo.py
python day-05-birnn-transformers/03-transformers-decoder/decoder_attention_demo.py
python day-05-birnn-transformers/04-cheat-sheet-interview-practice/verify_numericals.py
```

---

## 🔮 What's Next

- [x] LSTM & GRU (fixing the Vanishing Gradient problem)
- [x] Next-Word Prediction Pipeline (LSTM vs GRU)
- [x] Bidirectional RNN
- [x] Encoder–Decoder (Seq2Seq) & Bahdanau Attention
- [x] Self-Attention & Complete Transformer Architecture
- [ ] Hugging Face Transformers (BERT, GPT fine-tuning)
- [ ] Modern LLMs, RAG & Prompt Engineering

---

## 🤝 Connect With Me

<div align="center">

I'm learning in public and documenting every step. Feel free to ⭐ the repo or say hello!

[![GitHub](https://img.shields.io/badge/GitHub-kartiksalunkhe1000-181717?style=for-the-badge&logo=github)](https://github.com/kartiksalunkhe1000)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Kartik%20Salunkhe-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kartik-salunkhe-07b3aa399/)
[![X](https://img.shields.io/badge/X-@KartikS25022004-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/KartikS25022004)

</div>
