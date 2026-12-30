<div align="center">

# 🧠 NLP From Scratch → GenAI & RAG 🚀

**Hey! I'm documenting my daily journey from cleaning plain text to building real LLM & RAG apps — kept simple, friendly, and backed by runnable Python code. 😊**

![Days Completed](https://img.shields.io/badge/Progress-7%20%2F%207%20Days-2ea44f?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-GenAI%20%26%20RAG-1C3C3C?style=for-the-badge)
![NLTK](https://img.shields.io/badge/NLTK-Preprocessing-154f5b?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-DL%20Math-013243?style=for-the-badge&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

[📚 Daily Roadmap](#-daily-roadmap) • [🧪 Quick Start](#-quick-start) • [🔮 What's Next](#-whats-next) • [🤝 Say Hi](#-connect-with-me)

</div>

---

## 💡 The Big Picture

Computers don't understand English or Hindi — only **numbers**! Here's how my first 7 days connect together:

```mermaid
flowchart LR
    A["🧹 Clean Text\n(Day 1)"] --> B["🔢 Vectors\n(Day 2)"]
    B --> C["🧠 RNNs\n(Day 3)"]
    C --> D["🚀 ANN, LSTM & GRU\n(Day 4)"]
    D --> E["⚡ Transformers\n(Day 5)"]
    E --> F["🦜 LangChain Basics\n(Day 6)"]
    F --> G["🔍 Full RAG Pipeline\n(Day 7)"]
```

---

## 📚 Daily Roadmap

| Day | Date | Module | What I Explored | Notes | Code | Status |
| :-: | :-: | --- | --- | :-: | :-: | :-: |
| **01** | 25 Dec 2026 | **Text Preprocessing** | Tokenization, Stemming, Lemmatization, Stopwords, POS, NER | [📖 Notes](./day-01-text-preprocessing/README.md) | [🐍 Code](./day-01-text-preprocessing/text_preprocessing.py) | ✅ Done |
| **02** | 26 Dec 2026 | **Text to Numbers** | One-Hot, BoW, N-Grams, TF-IDF, Word2Vec (CBOW / Skip-Gram) | [📖 Notes](./day-02-text-vectorization/README.md) | [🐍 Code](./day-02-text-vectorization/text_vectorization.py) | ✅ Done |
| **03** | 27 Dec 2026 | **Simple RNN** | ANN vs RNN, Forward Pass, Parameters, BPTT, Vanishing Gradient | [📖 Notes](./day-03-simple-rnn/README.md) | [🐍 Code](./day-03-simple-rnn/simple_rnn.py) | ✅ Done |
| **04** | 27 Dec 2026 | **ANN, LSTM & GRU** | Activations, Losses, Dropout, LSTM Gates, GRU, Next-Word App | [📖 Notes](./day-04-ann-lstm-gru/README.md) | [🐍 3 Demos](./day-04-ann-lstm-gru/README.md#-subfolders) | ✅ Done |
| **05** | 29 Dec 2026 | **Bi-RNN & Transformers** | Bi-RNN, Seq2Seq, Attention, Q/K/V, Multi-Head, PE, LayerNorm, Masked & Cross-Attention | [📖 Notes](./day-05-birnn-transformers/README.md) | [🐍 4 Demos](./day-05-birnn-transformers/README.md#-subfolders) | ✅ Done |
| **06** | 30 Dec 2026 | **GenAI, LangChain & First RAG** | AI vs ML vs DL vs GenAI, LLM training & evolution, LCEL chains (`\|`), `.env` safety, Ollama & first RAG app | [📖 Notes](./day-06-genai-langchain-basics/README.md) | [🐍 Demo](./day-06-genai-langchain-basics/langchain_chain_demo.py) | ✅ Done |
| **07** | 30 Dec 2026 | **RAG Pipeline & Vector DBs** | Document Loaders, Text Splitters, Embeddings (OpenAI/Ollama/HF), FAISS vs Chroma, Retrievers & Interview Q&A | [📖 Notes](./day-07-rag-pipeline-vectordbs/README.md) | [🐍 Demo](./day-07-rag-pipeline-vectordbs/rag_pipeline_demo.py) | ✅ Done |

<details>
<summary><b>⚡ Quick TL;DR — Click to peek inside the whole week!</b></summary>

<br>

- **Day 1:** Clean raw text first — tokenize, drop noisy stopwords, normalize words, and tag grammar/entities.
- **Day 2:** Turn words into numbers — from simple counting (`BoW`, `TF-IDF`) to real meaning (`Word2Vec`).
- **Day 3:** Read words in order with RNNs — and see why long sentences suffer from vanishing gradients.
- **Day 4:** Fix forgetting with **LSTM (3 gates)** & **GRU (2 gates)**, plus core ANN training tricks.
- **Day 5:** Go parallel with **Transformers** (`Q, K, V`, Multi-Head, Positional Encoding, LayerNorm, Causal & Cross-Attention) + verified math!
- **Day 6:** Step into **GenAI & LangChain** — stitch prompts, LLMs, and output parsers cleanly using LCEL (`|`) + keep API keys safe in `.env`.
- **Day 7:** Build a complete **RAG pipeline** — Load → Split → Embed → Store (`FAISS` / `Chroma`) → Retrieve → Answer!

</details>

---

## 🎯 How I Study Every Day

1. 📖 Understand the idea with a real-life analogy first
2. 🐍 Run a small, clean Python demo (offline-friendly whenever possible!)
3. ✍️ Write human-friendly notes anyone can skim in 3 minutes
4. 🚀 Share progress on GitHub, LinkedIn & X

---

## 🗂️ Repository Structure

```text
nlp-from-scratch/
├── 📄 README.md                          # You are here!
├── 📄 LICENSE                            # MIT License
├── 📄 .gitignore                         # Standard Python + .env ignores
│
├── 📁 day-01-text-preprocessing/         # 25 Dec 2026 — NLTK cleaning
├── 📁 day-02-text-vectorization/         # 26 Dec 2026 — BoW, TF-IDF & Word2Vec
├── 📁 day-03-simple-rnn/                 # 27 Dec 2026 — Simple RNN & BPTT
├── 📁 day-04-ann-lstm-gru/               # 27 Dec 2026 — ANN, LSTM, GRU & Next-Word
├── 📁 day-05-birnn-transformers/         # 29 Dec 2026 — Bi-RNN & Transformers
├── 📁 day-06-genai-langchain-basics/     # 30 Dec 2026 — GenAI, LangChain & LCEL
└── 📁 day-07-rag-pipeline-vectordbs/     # 30 Dec 2026 — Loaders, Splitters, FAISS & Chroma
```

---

## 🧪 Quick Start

```bash
git clone https://github.com/kartiksalunkhe1000/nlp-from-scratch.git
cd nlp-from-scratch

# Run the newest Day 6 & Day 7 offline demos (zero API keys needed!)
python day-06-genai-langchain-basics/langchain_chain_demo.py
python day-07-rag-pipeline-vectordbs/rag_pipeline_demo.py
```

---

## 🔮 What's Next

- [x] NLTK, Vectorization & Word2Vec
- [x] Simple RNN, LSTM, GRU & Bi-RNN
- [x] Complete Transformer Architecture
- [x] LangChain Basics, LCEL & Ollama
- [x] RAG Pipeline (Loaders, Splitters, Embeddings, FAISS & Chroma)
- [ ] Chat History, Agents & Tool Calling
- [ ] Deploying Real GenAI Web Apps
- [ ] Fine-tuning (LoRA / QLoRA)

---

## 🤝 Connect With Me

<div align="center">

Learning in public, one day at a time! If these notes helped you, drop a ⭐ or say hi! 👋

[![GitHub](https://img.shields.io/badge/GitHub-kartiksalunkhe1000-181717?style=for-the-badge&logo=github)](https://github.com/kartiksalunkhe1000)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Kartik%20Salunkhe-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kartik-salunkhe-07b3aa399/)
[![X](https://img.shields.io/badge/X-@KartikS25022004-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/KartikS25022004)

</div>
