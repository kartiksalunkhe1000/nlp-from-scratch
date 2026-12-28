<div align="center">

[← Prev: Transformer Encoder](../02-transformers-encoder/README.md) · [📂 Day 5](../README.md) · [Next: Cheat Sheet & Practice →](../04-cheat-sheet-interview-practice/README.md)

# 03 — Transformer Decoder (Masked & Cross-Attention)

![Demo](https://img.shields.io/badge/Script-decoder__attention__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 How the Decoder Generates Text

The Decoder builds the output sentence **one token at a time** (autoregressively) from `<sos>` until `<eos>`:

```mermaid
flowchart LR
    A["Shifted Target\nEmbedding + PE"] --> B["Masked Multi-Head\nSelf-Attention\n(No cheating!)"]
    B --> C["Cross-Attention\n(Q=Decoder,\nK & V=Encoder)"]
    C --> D["Feed-Forward\n(FFN)"]
    D --> E["Linear → Softmax\n→ Next Token"]
```

*(Each sublayer is wrapped with **Add & Norm**. **Linear + Softmax** runs once at the very end after all 6 Decoder layers!)*

### Training vs Inference
- **Training (Teacher Forcing):** Feed the whole shifted target sequence in parallel; the **Look-Ahead Mask** hides future words so training is super fast and parallel!
- **Inference (Live Generation):** No target exists yet — start at `<sos>`, predict token 1, feed it back in, predict token 2, repeat until `<eos>`.

---

## 🙈 Masked Multi-Head Self-Attention (Stopping Cheating!)

When generating `"like"` in `"I like tea"`, the model must **only see `"I"`**, never `"tea"`!

**2 Types of Masks:**
1. **Padding Mask:** Ignores trailing `0` pad tokens (e.g., `[4, 5, 0]` → `[1, 1, 0]`).
2. **Look-Ahead (Causal) Mask:** Adds **`-∞`** to future positions — after Softmax, **`e^(-∞) = 0`** (zero attention!).

### ✅ Verified Masked Softmax Numerical
- **Row 1:** `[0.3, -∞, -∞, -∞]` → **`[1.00, 0.00, 0.00, 0.00]`** *(Token 1 sees only itself)*
- **Row 2:** `[0.7, 1.9, -∞, -∞]` → **`[0.23, 0.77, 0.00, 0.00]`**
  *(Correction fixed from raw notes: `0.23 / 0.77`, not `0.30 / 0.70`!)*

---

## 🌉 Cross-Attention (Connecting Encoder & Decoder)

> 💡 **Translator Analogy:** While writing English output (`"I"` → predicting `"am"`), the translator sends a **Query (`Q`)** back to the French source sentence (`"Je suis étudiant"`) stored as **Keys (`K`) & Values (`V`)** and locks onto `"suis"`!

- **`Q`** comes from **Decoder** (`H_decoder · W_Q`)
- **`K, V`** come from **Encoder** (`H_encoder · W_K`, `H_encoder · W_V`)

---

## ⚔️ All 3 Attention Types Side by Side

| Attention Type | Where Do `Q, K, V` Come From? | Masking | Job |
| --- | --- | --- | --- |
| **Encoder Self-Attention** | All 3 from **Encoder** | Padding Mask only | Every source word reads every source word |
| **Decoder Masked Self-Attention** | All 3 from **Decoder** | **Look-Ahead + Padding Mask** | Output tokens see only past tokens |
| **Cross-Attention** | **`Q` from Decoder; `K, V` from Encoder** | Encoder Padding Mask | Aligns target generation with source words |

---

## 🎲 Final Linear + Softmax Layer
1. **Linear Layer (Logits):** Projects final hidden vector `hₜ` to `vocab_size` raw scores (`zₜ = hₜW + b`).
2. **Softmax:** Converts logits to probabilities summing to `1`.
3. **Greedy Decoding (`argmax`):** Picks the highest-probability token (e.g., `"am"`).

---

## ▶️ Run Verified NumPy Demo

```bash
python decoder_attention_demo.py
```

---

<div align="center">

[← Prev: Transformer Encoder](../02-transformers-encoder/README.md) · [📂 Day 5](../README.md) · [Next: Cheat Sheet & Practice →](../04-cheat-sheet-interview-practice/README.md)

</div>
