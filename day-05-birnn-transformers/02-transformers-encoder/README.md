<div align="center">

[← Prev: Bi-RNN & Attention](../01-birnn-seq2seq-attention/README.md) · [📂 Day 5](../README.md) · [Next: Transformer Decoder →](../03-transformers-decoder/README.md)

# 02 — Transformer Encoder (Self-Attention, Multi-Head, PE & LayerNorm)

![Paper](https://img.shields.io/badge/Paper-Attention%20Is%20All%20You%20Need%20(2017)-blue?style=flat-square)
![Demo](https://img.shields.io/badge/Script-encoder__math__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Why Transformers Replaced RNNs

| Problem with RNN / LSTM | How Transformer Solves It |
| --- | --- |
| **Context Vector Bottleneck** (one tiny vector for long text) | Every word directly attends to every other word |
| **Slow Sequential Processing** (`t=1 → t=2 → t=3`) | Reads the **entire sentence in parallel**! |
| **Static Embeddings** (`"bank"` same in `"river bank"` & `"money bank"`) | Builds **Contextual Embeddings** using surrounding words |

```mermaid
flowchart LR
    A["Input Tokens\nEmbedding + PE"] --> B["Multi-Head\nSelf-Attention\n(8 heads × 64)"]
    B --> C["Add & Norm"]
    C --> D["Feed-Forward\nNetwork (FFN)"]
    D --> E["Add & Norm\n(Encoder Output)"]
```

*(The original paper stacks **6 Encoder blocks** and **6 Decoder blocks**!)*

---

## 🔍 Scaled Dot-Product Self-Attention (`Q, K, V`)

> 💡 **YouTube Search Analogy:**
> - **Query (`Q`)** = your search keyword (*"What am I looking for?"*)
> - **Key (`K`)** = video title/tags (*"What does each word offer?"*)
> - **Value (`V`)** = actual video content (*"The info I pull when it matches!"*)

### Master Formula
`Attention(Q, K, V) = softmax((Q · Kᵀ) / √dₖ) · V`

1. Create `Q = X·W_Q`, `K = X·W_K`, `V = X·W_V`
2. Score similarity with dot product `Q · Kᵀ`
3. **Scale by `÷ √dₖ`** so large dot products don't push Softmax into flat saturation / vanishing gradients!
   - Without scaling: `softmax([6, 4]) ≈ [0.88, 0.12]` *(extreme!)*
   - With scaling (`dₖ=4, √dₖ=2`): `softmax([3, 2]) ≈ [0.73, 0.27]` *(smooth!)*
4. Apply **Softmax** (weights sum to `1`)
5. Multiply weights by **`V`** → new Contextual Embedding!

### ✅ Verified `"The Cat Sat"` Numerical (`dₖ = 4, W_Q = W_K = W_V = I`)
- `E_The = [1, 0, 1, 0]`, `E_Cat = [0, 1, 0, 1]`, `E_Sat = [1, 1, 1, 1]`
- Raw scores for `"The"`: `[2, 0, 2]` → scaled (`÷ 2`): `[1, 0, 1]` → weights: **`[0.4223, 0.1554, 0.4223]`**
- Weighted sum vector: **`[0.8446, 0.5777, 0.8446, 0.5777]`**
  *(Correction fixed from raw notes: `[1.2669, 0.9999, ...]` was a calculation typo; `0.4223×1 + 0.1554×0 + 0.4223×1 = 0.8446`!)*

---

## 👀 Multi-Head Attention (8 Different Perspectives!)
- Original paper: **`d_model = 512`**, **`8` heads** → each head has **`dₖ = 512 / 8 = 64`**.
- Example: `"The animal didn't cross the street because it was too tired."` — one head links `it → animal`, another links `it → tired`.
- Concatenate all 8 head outputs and project back with `W_O`:
  `MultiHead(Q, K, V) = Concat(head₁, …, head₈) · W_O`

---

## 📍 Positional Encoding (Keeping Word Order!)
`"Lion kills Tiger"` ≠ `"Tiger kills Lion"` — since Transformers read in parallel, we **add** a position wave vector (`xᵢ = eᵢ + pᵢ`):
- Even index: `PE(pos, 2i) = sin(pos / 10000^(2i / d_model))`
- Odd index: `PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))`

**Verified example (`d_model = 4`):**
- `pos = 0`: `[0.00, 1.00, 0.00, 1.00]`
- `pos = 1`: `[0.84, 0.54, 0.01, 1.00]` *(Correction: `cos(0.01) = 0.99995 ≈ 1.00`, not `0.99`!)*

---

## 🧠 FFN & Add & Norm
- **FFN (Feed-Forward Network):** After group discussion (Attention), each token thinks alone through the same 2-layer network: `FFN(x) = W₂ · ReLU(W₁x + b₁) + b₂`.
- **Add (Residual Shortcut):** `x + Sublayer(x)` gives gradients a direct highway so deep 6+ layer networks don't vanish.
- **Norm (LayerNorm vs BatchNorm):**
  - **BatchNorm:** Normalizes one *feature column* across the whole batch (great for CNNs / tabular).
  - **LayerNorm:** Normalizes *all features of one token row* independently (best for variable-length NLP!).
  - **Numerical (`[2, 4, 6, 8]`):** `μ = 5.0`, `σ = √5 ≈ 2.236` → **`[-1.342, -0.447, 0.447, 1.342]`**.

---

## ▶️ Run Verified NumPy Demo

```bash
python encoder_math_demo.py
```

---

<div align="center">

[← Prev: Bi-RNN & Attention](../01-birnn-seq2seq-attention/README.md) · [📂 Day 5](../README.md) · [Next: Transformer Decoder →](../03-transformers-decoder/README.md)

</div>
