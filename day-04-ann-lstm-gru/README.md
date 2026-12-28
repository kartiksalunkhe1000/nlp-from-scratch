<div align="center">

[← Prev: Day 3](../day-03-simple-rnn/README.md) · [🏠 Home](../README.md) · [Next: Day 5 →](../day-05-birnn-transformers/README.md)

# 🚀 Day 4 — ANN, LSTM, GRU & Next-Word Prediction

![Date](https://img.shields.io/badge/Date-27%20Dec%202026-informational?style=flat-square)
![Modules](https://img.shields.io/badge/Parts-3%20Focused%20Subfolders-8957e5?style=flat-square)
![Libraries](https://img.shields.io/badge/Demos-Pure%20Python%20%7C%20NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

</div>

---

## 🎯 Goal

Go from **Deep Learning building blocks (ANN)** → **Long-term memory (LSTM & GRU)** → an end-to-end **Next-Word Prediction** pipeline (inspired by Hamlet autocomplete + Streamlit deployment).

```mermaid
flowchart LR
    A["01️⃣ ANN Fundamentals\n(Layers, Loss, Tuning,\nChurn & Salary Apps)"] --> B["02️⃣ LSTM & GRU\n(3 Gates, Cell State,\nPeephole, 2 Gates)"]
    B --> C["03️⃣ Next-Word Predictor\n(N-Grams, Padding,\nLSTM vs GRU + Streamlit)"]
```

---

## 📂 Subfolders

| # | Subfolder | What You'll Learn | Notes | Runnable Demo |
| :-: | --- | --- | :-: | :-: |
| **01** | **ANN Fundamentals** | Hidden Layers, Activations, Optimizers, Early Stopping, Dropout, Fitting, Loss Functions (MSE/MAE/RMSE/Huber/BCE/CCE), Churn & Salary Apps, GridSearchCV | [📖 Read](./01-ann-fundamentals/README.md) | [🐍 Run](./01-ann-fundamentals/ann_concepts_demo.py) |
| **02** | **LSTM & GRU Architecture** | Why LSTM beats RNN, Cell vs Hidden State, Forget/Input/Output Gates, Exact Board Math, Peephole & Combined Variants, GRU Equations, LSTM vs GRU | [📖 Read](./02-lstm-and-gru-architecture/README.md) | [🐍 Run](./02-lstm-and-gru-architecture/lstm_gru_gates_demo.py) |
| **03** | **Next-Word Prediction** | N-gram flashcards, Pre-padding, Stacked LSTM & GRU models, `predict_next_word()`, Streamlit web app workflow | [📖 Read](./03-next-word-prediction/README.md) | [🐍 Run](./03-next-word-prediction/next_word_pipeline_demo.py) |

> 💡 All 3 Python demos run **instantly offline** with pure Python + NumPy (no TensorFlow or huge dataset downloads required!). Reference Keras/TensorFlow/Streamlit code is included inside each README.

---

<div align="center">

[← Prev: Day 3](../day-03-simple-rnn/README.md) · [🏠 Home](../README.md) · [Start: 01 ANN Fundamentals →](./01-ann-fundamentals/README.md) · [Next: Day 5 →](../day-05-birnn-transformers/README.md)

</div>
