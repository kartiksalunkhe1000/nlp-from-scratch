<div align="center">

[← Prev: Transformer Decoder](../03-transformers-decoder/README.md) · [📂 Day 5](../README.md) · [🏠 Home](../../README.md)

# 04 — Master Cheat Sheet, Interview Q&A & Practice Set

![Demo](https://img.shields.io/badge/Script-verify__numericals.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 📋 Master Formula Cheat Sheet

### Parameters (`i` = input size, `h` = hidden units)
- **Simple RNN:** `h(h + i) + h`
- **LSTM:** `4 × [h(h + i) + h]`
- **GRU:** `3 × [h(h + i) + h]` *(Note: Keras default `reset_after=True` adds a second bias: `3 × [h(h + i) + 2h]`!)*
- **Dense:** `inputs × units + units`

### Core Equations
- **Cosine Similarity:** `(A · B) / (|A| × |B|)`
- **TF-IDF:** `TF × log(N / df)` *(scikit-learn uses a smoothed variant)*
- **Attention:** `softmax((Q · Kᵀ) / √dₖ) · V` where `dₖ = d_model / heads`
- **Add & Norm:** `LayerNorm(x + Sublayer(x))`
- **FFN:** `W₂ · ReLU(W₁x + b₁) + b₂`

### When to Use What?
- **Small text classification:** `TF-IDF` + classical ML
- **Order matters, medium data:** `GRU` / `LSTM` *(full sentence available → `Bi-LSTM`)*
- **Large data / pretrained models:** **Transformer** (BERT / GPT)
- **Overfitting:** Dropout, EarlyStopping, more data
- **Underfitting:** Bigger model, more training

---

## 🎤 16 Rapid-Fire Interview Q&A

| # | Question | Short Answer |
| :-: | --- | --- |
| Q1 | Stemming vs Lemmatization? | Stemming chops ends (fast, rough). Lemmatization returns real dictionary form (slower, accurate). |
| Q2 | Why is TF-IDF better than BoW? | Lowers weight of common words and boosts rare informative words. |
| Q3 | CBOW vs Skip-Gram? | CBOW: context → word (faster). Skip-Gram: word → context (better for rare words). |
| Q4 | How to stop data leakage? | `fit_transform` encoders/scalers **only on train**, and only `transform` on test. |
| Q5 | Why not LabelEncode `Geography`? | `0, 1, 2` creates a fake ranking (`Spain > France`); use One-Hot Encoding instead. |
| Q6 | Does Dropout run during testing? | **No** — training only! |
| Q7 | What is Vanishing Gradient? | Multiplying many small derivatives shrinks gradients to ~0 so early weights stop updating. |
| Q8 | How does LSTM help? | Additive cell state updates carry gradients much farther (reduces the problem, doesn't eliminate it completely). |
| Q9 | LSTM vs GRU? | LSTM: 3 gates, 2 states. GRU: 2 gates, 1 state, fewer parameters & faster. |
| Q10 | Why not Bi-RNN for text generation? | Future tokens don't exist yet! |
| Q11 | Why divide by `√dₖ` in Self-Attention? | Prevents huge dot products from saturating Softmax and killing gradients. |
| Q12 | Why Positional Encoding? | Parallel attention has no built-in sense of word order. |
| Q13 | LayerNorm vs BatchNorm? | LayerNorm normalizes across *features of one token*; BatchNorm across *the batch for one feature*. |
| Q14 | Self vs Cross Attention? | Self: `Q, K, V` from the same sequence. Cross: `Q` from Decoder; `K, V` from Encoder. |
| Q15 | BERT vs GPT? | **BERT:** Encoder-only (bidirectional, understanding). **GPT:** Decoder-only (causal/left-to-right, generation). |
| Q16 | What is Teacher Forcing? | Feeding the true previous target token (not the model's guess) to the Decoder during training. |

---

## 🧪 Practice Set (MCQs & Numericals)

**MCQs:**
- **M1.** Always aims for a real dictionary word? `A) Stemming  B) Lemmatization  C) Tokenization`
- **M2.** Basic IDF of a word appearing in *every* document? `A) 0  B) 1  C) infinity`
- **M3.** Output activation for binary classification? `A) ReLU  B) Softmax  C) Sigmoid`
- **M4.** Which LSTM gate decides what to delete? `A) Forget  B) Output  C) Embedding`
- **M5.** Number of gates in GRU? `A) 3  B) 2  C) 4`
- **M6.** NOT suitable for real-time next-word prediction? `A) LSTM  B) GRU  C) Bi-LSTM`
- **M7.** How does the Decoder hide future words? `A) Dropout  B) Look-ahead mask  C) Pooling`
- **M8.** In Cross-Attention, where does `Q` come from? `A) Decoder  B) Encoder  C) Tokenizer`

**Numericals:**
- **N1.** Compute `Softmax([2, 1, 0])`.
- **N2.** `LayerNorm([1, 3, 5, 7])` (`γ=1, β=0`).
- **N3.** LSTM: `c=[4, 2]`, `f=[0.5, 0]`, `i=[1, 1]`, `c̃=[0.5, -1]` → new `c`?
- **N4.** Input `5`, hidden `3` → textbook LSTM parameter count?
- **N5.** `Q=[1,0]`, `K₁=[1,0]`, `K₂=[0,1]`, `V₁=[10,0]`, `V₂=[0,10]`, `dₖ=2` → output?
- **N6.** `d_model = 768`, `heads = 12` → `dₖ`?
- **N7.** `y = 1`, `ŷ = 0.5` → Binary Cross-Entropy (natural log)?

<details>
<summary><b>✅ Click to reveal answers</b></summary>

<br>

- **MCQs:** `M1-B, M2-A, M3-C, M4-A, M5-B, M6-C, M7-B, M8-A`
- **N1:** `[0.665, 0.245, 0.090]`
- **N2:** `[-1.342, -0.447, 0.447, 1.342]`
- **N3:** `[2.5, -1.0]`
- **N4:** `4 × [3×(3+5) + 3] = 108`
- **N5:** `[6.7, 3.3]`
- **N6:** `768 / 12 = 64`
- **N7:** `-ln(0.5) = 0.693`

</details>

---

## 🔄 Modern Library Version Notes (Quick Reference)
- **NLTK (3.9+):** Download `punkt_tab`, `averaged_perceptron_tagger_eng`, `maxent_ne_chunker_tab`, `wordnet`
- **Keras 3:**
  - Use `Input(shape=...)` instead of `input_length` / `input_shape` inside `Embedding` or `Dense`
  - `Tokenizer` is legacy → prefer `tf.keras.layers.TextVectorization(output_mode='int')`
  - Save models as `.keras` instead of `.h5` (`model.save('model.keras')`)
- **SciKeras:** Use `model=create_model` instead of `build_fn=create_model`

---

## ▶️ Verify All 7 Numericals in Python

```bash
python verify_numericals.py
```

---

<div align="center">

[← Prev: Transformer Decoder](../03-transformers-decoder/README.md) · [📂 Day 5](../README.md) · [🏠 Home](../../README.md)

</div>
