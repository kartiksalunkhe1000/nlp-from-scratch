<div align="center">

[← Prev: LSTM & GRU](../02-lstm-and-gru-architecture/README.md) · [📂 Day 4](../README.md) · [🏠 Home](../../README.md)

# 03 — Next-Word Prediction Project (LSTM, GRU & Streamlit)

![Part](https://img.shields.io/badge/Part-4%20of%20Notes-informational?style=flat-square)
![Demo](https://img.shields.io/badge/Script-next__word__pipeline__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Goal (Mobile Keyboard Autocomplete!)

Train a sequence model (on Shakespeare's **Hamlet**) so when someone types `"To be or not to"`, it predicts the most likely next word: **`"be"`**!

```mermaid
flowchart LR
    A["📜 Text Corpus\n(hamlet.txt)"] --> B["🔢 Tokenize\n(word → ID)"]
    B --> C["🃏 N-Gram Flashcards\n([to]→be, [to,be]→or)"]
    C --> D["📏 Pre-Pad Sequences\n(Equal length)"]
    D --> E["🧠 Embedding + Stacked\nLSTM/GRU + Softmax"]
    E --> F["🌐 Streamlit Web App"]
```

---

## 🃏 Step 1: N-Gram Flashcards & Pre-Padding

For a line like `"to be or not"`:
- `[to]` → `be`
- `[to, be]` → `or`
- `[to, be, or]` → `not`

Short sequences get **zeros added at the front (`padding='pre'`)** so every row has the same length (`max_sequence_len`).
- **`X = input_sequences[:, :-1]`** (all words except the last)
- **`y = input_sequences[:, -1]`** (the last word — One-Hot Encoded via `to_categorical`)
- **Save `tokenizer.pickle`** so prediction & Streamlit reuse the exact same word-to-ID map!

---

## 🧠 Step 2: Stacked LSTM Model (vs GRU Swap!)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
# Want GRU instead? Just replace LSTM with GRU!

model = Sequential([
    Embedding(total_words, 100, input_length=max_sequence_len - 1),
    LSTM(150, return_sequences=True),  # return_sequences=True passes full sequence to next layer!
    Dropout(0.2),
    LSTM(100),
    Dense(total_words, activation="softmax"),
])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
```

- **Why `total_words = len(word_index) + 1`?** Index `0` is reserved for padding!
- **Why `return_sequences=True`?** Required when stacking another LSTM/GRU layer right after it.
- **Why `softmax` + `categorical_crossentropy`?** Predicting 1 word out of thousands of vocabulary classes!
- **GRU Variant (Assignment):** Replace the two `LSTM` lines with `GRU(150, return_sequences=True)` and `GRU(100)` — fewer parameters & faster training!

---

## 🔮 Step 3: Predicting the Next Word & Streamlit App

1. Convert user text to token IDs using the **saved `tokenizer.pickle`**
2. Keep only the last `max_sequence_len - 1` tokens if input is too long
3. Pre-pad with zeros to match training input shape
4. Run `model.predict()` → pick highest-probability index with `np.argmax()`
5. Look up that index back to an English word
6. Wrap in `streamlit run app.py` with `st.text_input()` + `st.button("Predict Next Word")`!

> 🎯 **Interview Takeaway:** No single architecture always wins — **GRU** trains faster with fewer parameters, while **LSTM** excels on complex long sequences. Always compare both on the same validation set!

---

## ▶️ Run Offline Pipeline Demo

```bash
python next_word_pipeline_demo.py
```

*(Runs completely offline with pure Python + NumPy to show tokenization, N-gram flashcards, pre-padding, `X`/`y` split, and next-word prediction logic!)*

---

<div align="center">

[← Prev: LSTM & GRU](../02-lstm-and-gru-architecture/README.md) · [📂 Day 4](../README.md) · [🏠 Home](../../README.md)

</div>
