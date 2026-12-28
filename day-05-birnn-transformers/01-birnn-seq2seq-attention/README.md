<div align="center">

[🏠 Home](../../README.md) · [📂 Day 5](../README.md) · [Next: Transformer Encoder →](../02-transformers-encoder/README.md)

# 01 — Bidirectional RNN, Seq2Seq & Bahdanau Attention

![Demo](https://img.shields.io/badge/Script-birnn__and__attention__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 1️⃣ Bidirectional RNN (Bi-LSTM / Bi-GRU)

Look at these two sentences:
1. `"He said, 'Teddy _____ is a great president.'"` → **`Roosevelt`**
2. `"He said, 'Teddy _____ are on sale today.'"` → **`bears`**

Before the blank, both sentences are **100% identical**! You *must* read the **future words** after the blank to know the answer.

```mermaid
flowchart LR
    subgraph BWD["← Backward Layer (Right to Left)"]
        B3["← b₃"] --> B2["← b₂"] --> B1["← b₁"]
    end
    subgraph FWD["Forward Layer (Left to Right) →"]
        F1["f₁ →"] --> F2["f₂ →"] --> F3["f₃ →"]
    end
    W1["'Teddy'"] --> F1
    W2["'___'"] --> F2
    W3["'bears'"] --> F3
```

At every word position `t`, the model concatenates both directions:
**`hₜ = [hₜ→ , hₜ←]`** *(Past + Future context!)*

| Feature | Unidirectional RNN / LSTM | Bidirectional RNN / LSTM |
| --- | --- | --- |
| **Direction** | Left → Right only (past) | Both ways: Left → Right & Right → Left |
| **Parameters** | 1× | **~2×** (2 layers stacked side by side) |
| **Use When** | Live typing, **Next-Word Prediction**, Text Generation, Time-Series | Full sentence available: **Sentiment Analysis, NER, POS Tagging, Fake News** |

> ⚠️ **Interview Trap:** Never use Bi-RNN for real-time **next-word prediction** — future words don't exist yet!

**Keras Snippet:**
```python
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.models import Sequential

model = Sequential([
    Input(shape=(max_len,)),
    Embedding(input_dim=vocab_size, output_dim=100),
    Bidirectional(LSTM(64, return_sequences=False)),  # Output = 128-dim (64 forward + 64 backward)
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])
```

---

## 2️⃣ Encoder–Decoder (Seq2Seq) & Its Bottleneck

When **both input and output are sequences** of different lengths (e.g., English → Hindi translation):
- **Encoder (LSTM)** reads the full input and squashes it into **one final Context Vector `C`**.
- **Decoder (LSTM)** generates output words one by one from `C`.

> 💡 **Analogy:** You heard a 2-minute story, and now you must retell it in Hindi using **one tiny sticky note**. On long stories, details fall off the note — that is the **Context Vector Bottleneck**!

---

## 3️⃣ Bahdanau Attention (2014): The Full Notebook Instead of a Sticky Note

Instead of looking at *only* the final encoder state, the Decoder looks at **all encoder hidden states** at every output step:
1. Score how relevant each encoder state is
2. Apply **Softmax** to get attention weights (sum = `1`)
3. Compute the **weighted sum** → fresh context vector for *this* step!

Example: `"I love India"` → `"Mujhe Bharat pasand hai"`. When writing `"Bharat"`, weights focus heavily on `"India"` (`I: 0.05, love: 0.05, India: 0.90`).

**The Evolution Chain:**
`Seq2Seq (1 fixed vector)` → `Seq2Seq + Attention (dynamic context, still sequential)` → **`Transformer (no RNN, pure attention, fully parallel!)`**

---

## ▶️ Run Demo

```bash
python birnn_and_attention_demo.py
```

---

<div align="center">

[📂 Day 5](../README.md) · [Next: Transformer Encoder →](../02-transformers-encoder/README.md)

</div>
