<div align="center">

[← Prev: Day 4](../day-04-ann-lstm-gru/README.md) · [🏠 Home](../README.md) · [Next: Day 6 →](../day-06-genai-langchain-basics/README.md)

# ⚡ Day 5 — Bi-RNN, Seq2Seq, Attention & Complete Transformers

![Date](https://img.shields.io/badge/Date-29%20Dec%202026-informational?style=flat-square)
![Modules](https://img.shields.io/badge/Parts-4%20Focused%20Subfolders-8957e5?style=flat-square)
![Libraries](https://img.shields.io/badge/Demos-Pure%20NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

</div>

---

## 🎯 Goal

Bridge the gap from **sequential RNNs** to the **Transformer architecture** behind BERT, GPT & ChatGPT — with **NumPy-verified math**, clean diagrams, **16 Interview Q&A**, and **practice MCQs & numericals**.

```mermaid
flowchart LR
    A["01️⃣ Bi-RNN, Seq2Seq\n& Bahdanau Attention"] --> B["02️⃣ Transformer\nEncoder (Q/K/V, PE,\nMulti-Head, LayerNorm)"]
    B --> C["03️⃣ Transformer\nDecoder (Causal Mask,\nCross-Attention, Softmax)"]
    C --> D["04️⃣ Cheat Sheet,\nInterview Q&A &\nPractice Set"]
```

---

## 📂 Subfolders

| # | Subfolder | What You'll Learn | Notes | Runnable Demo |
| :-: | --- | --- | :-: | :-: |
| **01** | **Bi-RNN, Seq2Seq & Attention** | Past + future context (`Bi-RNN`), Encoder–Decoder bottleneck, Bahdanau Attention (2014) | [📖 Read](./01-birnn-seq2seq-attention/README.md) | [🐍 Run](./01-birnn-seq2seq-attention/birnn_and_attention_demo.py) |
| **02** | **Transformer Encoder** | Why Transformers win, Scaled Dot-Product Self-Attention (`Q, K, V`), Multi-Head (`8×64=512`), Positional Encoding, FFN, Add & Norm (LayerNorm vs BatchNorm) | [📖 Read](./02-transformers-encoder/README.md) | [🐍 Run](./02-transformers-encoder/encoder_math_demo.py) |
| **03** | **Transformer Decoder** | Autoregressive generation, Teacher Forcing vs Inference, Look-Ahead & Padding Masks, Cross-Attention, Linear + Softmax decoding | [📖 Read](./03-transformers-decoder/README.md) | [🐍 Run](./03-transformers-decoder/decoder_attention_demo.py) |
| **04** | **Cheat Sheet, Interview & Practice** | Master formula sheet, **16 Interview Q&A**, **8 MCQs + 7 Numericals** (with answers!), NLTK 3.9 / Keras 3 updates | [📖 Read](./04-cheat-sheet-interview-practice/README.md) | [🐍 Run](./04-cheat-sheet-interview-practice/verify_numericals.py) |

> ✅ **Math Verified!** All 3 calculation corrections noted in the PDF (`The Cat Sat` weighted sum, `Masked Softmax Row 2`, and `cos(0.01)`) are fixed and verified directly in NumPy.

---

<div align="center">

[← Prev: Day 4](../day-04-ann-lstm-gru/README.md) · [🏠 Home](../README.md) · [Start: 01 Bi-RNN & Attention →](./01-birnn-seq2seq-attention/README.md) · [Next: Day 6 →](../day-06-genai-langchain-basics/README.md)

</div>
