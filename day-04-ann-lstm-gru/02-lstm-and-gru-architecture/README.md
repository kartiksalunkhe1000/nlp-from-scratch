<div align="center">

[← Prev: ANN Fundamentals](../01-ann-fundamentals/README.md) · [📂 Day 4](../README.md) · [Next: Next-Word App →](../03-next-word-prediction/README.md)

# 02 — LSTM & GRU Architecture (Solving Vanishing Gradients)

![Part](https://img.shields.io/badge/Part-3%20of%20Notes-informational?style=flat-square)
![Demo](https://img.shields.io/badge/Script-lstm__gru__gates__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Why Simple RNN Isn't Enough

- **Short gap:** `"The color of the sky is ___"` → `blue` (Simple RNN handles easily).
- **Long gap:** `"I grew up in India, ... (50 words later) ... I speak fluent ___"` → `Hindi / English` (Simple RNN forgets `"India"` because of **Vanishing Gradient**!).

> 💡 **Airport Conveyor Belt / Notebook vs Sticky Note Analogy:**
> - **Cell State (`Cₜ`)** = your **Notebook** (Long-Term Memory running straight across time)
> - **Hidden State (`hₜ`)** = your **Sticky Note** (Short-Term Memory for the current word)

```mermaid
flowchart LR
    Cprev["Cₜ₋₁\n(Long-Term)"] --> Forget["✖ Forget Gate (fₜ)"]
    Forget --> Add["➕ Update Memory"]
    Input["iₜ ⊙ c̃ₜ\n(Input + Candidate)"] --> Add
    Add --> Cnew["Cₜ\n(Updated Cell State)"]
    Cnew --> Out["oₜ ⊙ tanh(Cₜ)\n(Output Gate)"]
    Out --> Hnew["hₜ\n(Hidden State / Output)"]
```

---

## 🚪 The 3 LSTM Gates (Formula Cheat Sheet)

At every time step `t`, LSTM takes `[hₜ₋₁, xₜ]` (concatenated) and `Cₜ₋₁`:

| Gate / Step | Formula | Simple One-Liner |
| --- | --- | --- |
| **1. Forget Gate** | `fₜ = σ(W_f · [hₜ₋₁, xₜ] + b_f)` | What old memory should I delete? |
| **2. Input Gate** | `iₜ = σ(W_i · [hₜ₋₁, xₜ] + b_i)` | How much *new* info should enter? |
| **Candidate Memory** | `c̃ₜ = tanh(W_c · [hₜ₋₁, xₜ] + b_c)` | What *could* be added? |
| **Cell State Update** | `Cₜ = (fₜ ⊙ Cₜ₋₁) + (iₜ ⊙ c̃ₜ)` | Kept old memory + selected new memory |
| **3. Output Gate** | `oₜ = σ(W_o · [hₜ₋₁, xₜ] + b_o)` | What part of memory to show now? |
| **Final Hidden State** | `hₜ = oₜ ⊙ tanh(Cₜ)` | Current output & next sticky note |

> 🎯 **Interview Gold:** Why does LSTM use **both Sigmoid and Tanh**?
> - **Sigmoid (`0` to `1`)** acts as a **percentage gate** (`0` = block/forget, `1` = keep/allow).
> - **Tanh (`-1` to `+1`)** keeps candidate/memory values **balanced & normalized**.

### Quick Forget Gate Numerical Example (`Cₜ₋₁ = [6, 8, 9]`)
- `fₜ = [0, 0, 0]` → `[0, 0, 0]` (**Complete Forget**)
- `fₜ = [1, 1, 1]` → `[6, 8, 9]` (**Complete Retain**)
- `fₜ = [0.5, 1, 0.5]` → `[3, 8, 4.5]` (**Partial Retain**)

---

## 🔧 LSTM Variants

1. **Peephole LSTM:** Gates can also *peek* directly at the Cell State `Cₜ₋₁`:
   `fₜ = σ(W_f · [hₜ₋₁, xₜ] + V_f · Cₜ₋₁ + b_f)`
2. **Combined Forget & Input Gate:** Uses a single coordinated gate:
   `Cₜ = fₜ ⊙ Cₜ₋₁ + (1 - fₜ) ⊙ c̃ₜ` *(whatever you forget makes room for new info)*

---

## 🏎️ GRU — Gated Recurrent Unit

> 💡 If **LSTM is a heavy truck** (3 gates, 2 states), **GRU is a compact sports car** (2 gates, 1 state — lighter, faster, similar accuracy!).

### The 4 GRU Equations
1. **Update Gate (`zₜ`):** `zₜ = σ(W_z · xₜ + U_z · hₜ₋₁ + b_z)` *(blend old vs new)*
2. **Reset Gate (`rₜ`):** `rₜ = σ(W_r · xₜ + U_r · hₜ₋₁ + b_r)` *(how much past to ignore)*
3. **Candidate State (`h̃ₜ`):** `h̃ₜ = tanh(W_h · xₜ + U_h · (rₜ ⊙ hₜ₋₁) + b_h)`
4. **Final Hidden State (`hₜ`):** `hₜ = zₜ ⊙ hₜ₋₁ + (1 - zₜ) ⊙ h̃ₜ`

---

## ⚔️ Standard RNN vs LSTM vs GRU

| Feature | Simple RNN | LSTM | GRU |
| --- | --- | --- | --- |
| **Gates** | 0 | **3** (Forget, Input, Output) | **2** (Update, Reset) |
| **States** | 1 (`hₜ`) | **2** (`Cₜ` + `hₜ`) | **1** (`hₜ`) |
| **Long-Term Memory** | ❌ Weak (Vanishing Gradient) | ✅ Strong | ✅ Strong |
| **Parameters & Speed** | Fewest / Fastest | Most / Slower | Fewer / Faster than LSTM |
| **When to Choose?** | Tiny sequences only | Large data / complex dependencies | Small–medium data / fast training |

> 💡 **Best Practice:** Try **both LSTM and GRU** on the same validation split and compare metrics!

---

## ▶️ Run Demo

```bash
python lstm_gru_gates_demo.py
```

---

<div align="center">

[← Prev: ANN Fundamentals](../01-ann-fundamentals/README.md) · [📂 Day 4](../README.md) · [Next: Next-Word App →](../03-next-word-prediction/README.md)

</div>
