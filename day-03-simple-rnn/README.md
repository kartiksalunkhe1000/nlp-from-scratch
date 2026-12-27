<div align="center">

[← Prev: Day 2](../day-02-text-vectorization/README.md) · [🏠 Home](../README.md) · [Next: Day 4 →](../day-04-ann-lstm-gru/README.md)

# 🧠 Day 3 — Simple RNN, BPTT & Vanishing Gradient

![Date](https://img.shields.io/badge/Date-27%20Dec%202026-informational?style=flat-square)
![Library](https://img.shields.io/badge/Library-NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Code](https://img.shields.io/badge/Script-simple__rnn.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Goal

Understand why **sequence models** matter for language, walk through **Simple RNN** forward & backward math step by step, count trainable parameters, and see the **Vanishing Gradient Problem** in action.

```mermaid
flowchart LR
    H0["h₀ = 0"] --> R1["RNN\n(t=1: 'the')"]
    R1 --> R2["RNN\n(t=2: 'food')"]
    R2 --> R3["RNN\n(t=3: 'is')"]
    R3 --> R4["RNN\n(t=4: 'good')"]
    R4 --> Y["🎯 ŷ = sigmoid(h₄ · Wₒ + b)"]
```

---

## 🧩 Concepts Covered

### 1️⃣ ANN vs RNN
Language is **sequential data** — changing word order changes the meaning!

| Model | How It Reads Text | Good for NLP? |
| --- | --- | --- |
| **ANN** | Swallows all features at once as a fixed block | ❌ Forgets word order & earlier context |
| **RNN** | Reads **one word per time step**, passing memory forward | ✅ Remembers sequence & context |

**Modern Sequence Roadmap:**
`Simple RNN` → `LSTM & GRU` → `Bidirectional RNN` → `Encoder–Decoder` → `Self-Attention` → **`Transformers / LLMs`**

---

### 2️⃣ Forward Propagation Through Time
For each word `xₜ` at time step `t`:
- **Hidden state:** `Oₜ = f(xₜ · Wᵢ + Oₜ₋₁ · Wₕ + b₁)` *(starts with `O₀ = 0`)*
- **Output:** `ŷ = sigmoid(O_final · Wₒ + b)` *(use Softmax for multi-class)*
- **Loss:** gap between true label `y` and prediction `ŷ`

#### 🧮 Counting Trainable Parameters
Example: **Input = 5**, **Hidden = 3**, **Output = 1**

| Layer / Matrix | Formula | Count |
| --- | --- | :-: |
| Input → Hidden (`Wᵢ`) | `5 × 3` | **15** |
| Hidden → Hidden (`Wₕ`) | `3 × 3` | **9** |
| Hidden → Output (`Wₒ`) | `3 × 1` | **3** |
| Biases (`bₕ + bₒ`) | `3 + 1` | **4** |
| **Total Trainable Parameters** | | **31** |

---

### 3️⃣ Backpropagation Through Time (BPTT)
> 💡 Like reviewing past chapters after a low test score — the model walks **backward through time** to fix its weights!

**Gradient Descent Update:**
`W_new = W_old - η × (∂L / ∂W_old)` *(where `η` = learning rate)*

- **`Wₒ` (Output):** Connected straight to output → short chain rule.
- **`Wₕ` & `Wᵢ` (Hidden & Input):** Used at *every* time step → gradients are **summed** across all steps (`t=3`, `t=2`, `t=1`...).

---

### 4️⃣ The Vanishing Gradient Problem
- **Short sentence (4 words):** `"The food is good"` → Simple RNN remembers easily! ✅
- **Long sentence (50–100 words):** Chain rule multiplies many small derivatives together!
- Since Sigmoid's max derivative is **`0.25`**:

| Sentence Length | `0.25ⁿ` | What Happens? |
| :-: | :-: | --- |
| 1 word | `2.50e-01` | Learns normally |
| 4 words | `3.91e-03` | Learns fine |
| 10 words | `9.54e-07` | Very tiny gradient |
| 20 words | `9.09e-13` | Almost frozen |
| 50 words | **`7.89e-31`** | ≈ **ZERO** — early words stop learning! ❌ |

When gradient ≈ `0`, `W_new ≈ W_old` — the network forgets early words (*Long-Term Dependency Problem*).
- **Fixes:** ReLU / Leaky ReLU help slightly, while **LSTM** and **GRU** solve long-term memory properly!

---

## 🌍 Real World Usage

- 😊 Sentiment analysis
- ✍️ Text generation & autocomplete
- 🌐 Machine translation
- 🎙️ Speech recognition
- 📈 Sales & time-series forecasting

---

## ✅ What I Learned

- [x] Why RNNs beat ANNs on sequential text
- [x] Passing memory forward with hidden states (`hₜ`)
- [x] Counting trainable parameters accurately (`31` for 5→3→1)
- [x] How BPTT sums gradients across time steps
- [x] Why Sigmoid causes vanishing gradients on long sentences

---

## ▶️ How to Run

```bash
pip install numpy
python simple_rnn.py
```

---

<div align="center">

[← Prev: Day 2](../day-02-text-vectorization/README.md) · [🏠 Home](../README.md) · [Next: Day 4 →](../day-04-ann-lstm-gru/README.md)

</div>
