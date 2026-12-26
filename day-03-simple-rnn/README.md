# Day 3 - Simple RNN, BPTT & Vanishing Gradient (27 Dec 2026)

## Goal

Understand why sequential deep learning models are needed for language, how a Simple RNN processes words step by step, how Backpropagation Through Time (BPTT) updates weights, and why the Vanishing Gradient problem happens on long sentences.

---

## Concepts Covered

### 1. ANN vs RNN
Language is **sequential data** — word order matters.

| Model | How It Works | Fit for NLP |
| --- | --- | --- |
| **ANN** | Takes all features at once as a fixed input. | Weak: forgets word order and earlier context. |
| **RNN** | Reads one word at a time and passes memory (hidden state) to the next step. | Strong: remembers sequence and context. |

**Next Roadmap:** Simple RNN → LSTM & GRU → Bidirectional RNN → Encoder-Decoder → Self-Attention → Transformers.

### 2. Simple RNN: Forward Propagation With Time
For a sentence like `"the food is good"`, the RNN processes one word per time step (`t=1, 2, 3, 4`):
- At each step: `O_t = f(x_t * W_i + O_{t-1} * W_h + b_1)` (starting with `O_0 = 0`)
- Final prediction: `y_hat = sigmoid(O_final * W_o + b)` (use Softmax for multi-class)
- Loss: difference between actual value `y` and predicted value `y_hat`

**Counting Trainable Parameters (Example: Input=5, Hidden=3, Output=1):**
- Input → Hidden weights (`W_i`): `5 * 3 = 15`
- Hidden → Hidden feedback weights (`W_h`): `3 * 3 = 9`
- Hidden → Output weights (`W_o`): `3 * 1 = 3`
- Biases: `3 (hidden) + 1 (output) = 4`
- **Total Trainable Parameters = 31**

### 3. Backpropagation Through Time (BPTT)
To reduce the loss, the RNN goes backward through every time step and updates all three weight sets (`W_i`, `W_h`, `W_o`) using Gradient Descent:

`W_new = W_old - learning_rate * (dL / dW_old)`

- **`W_o`:** Connected directly to the output, so its chain rule is short.
- **`W_h` and `W_i`:** Used at every time step, so their gradients are the **sum** of derivatives across all time steps (`t=3`, `t=2`, `t=1`, ...).

### 4. Vanishing Gradient Problem (Long-Term Dependency)
- On **short sentences** (e.g., 4 words), a Simple RNN remembers well.
- On **long sentences** (50–100 words), the chain rule multiplies many small derivatives together.
- The maximum derivative of Sigmoid is `0.25`. Multiplying `0.25` fifty times gives almost `0`!
- When the gradient becomes near zero, `W_new ≈ W_old`, so weights stop updating and the model forgets early words.
- **Solutions:** ReLU / Leaky ReLU help a little, and **LSTM** / **GRU** solve long-term memory much better.

---

## Real World Usage

Used in:
- Sentiment analysis
- Text generation and language modeling
- Machine translation
- Speech recognition
- Time-series / sales forecasting

---

## What I Learned

- Why RNNs handle sequential text better than ANNs
- How hidden state carries memory forward through time steps
- How to count trainable parameters in a Simple RNN
- How BPTT sums gradients across time steps to update weights
- Why multiplying small derivatives causes vanishing gradients (and why LSTM/GRU are needed)

---

## How to Run

```bash
pip install numpy
python simple_rnn.py
```
