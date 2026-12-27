<div align="center">

[🏠 Home](../../README.md) · [📂 Day 4](../README.md) · [Next: LSTM & GRU →](../02-lstm-and-gru-architecture/README.md)

# 01 — ANN Fundamentals, Projects & Tuning

![Part](https://img.shields.io/badge/Part-2%20of%20Notes-informational?style=flat-square)
![Demo](https://img.shields.io/badge/Script-ann__concepts__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 🎯 Core Building Blocks

### 1️⃣ Hidden Layers & Neurons
- Dense layers between input and output that learn hidden patterns.
- **Rule of thumb for tabular data:** Start small with 1–2 hidden layers in a funnel shape (e.g., `64 → 32`). Only add more layers if validation score truly improves.

### 2️⃣ Activation Functions — Which One Where?
> 💡 Think of a **dimmer switch**: it decides which neurons turn ON and how strongly they fire. Without activations, even 10 hidden layers collapse into a single straight line!

| Activation | Range | Where to Use | Why |
| --- | :-: | --- | --- |
| **ReLU** | `0` to `∞` | Hidden layers (default best) | Fast & reduces vanishing gradients |
| **Leaky ReLU** | `-∞` to `∞` | Hidden layers (fixes Dying ReLU) | Small slope prevents dead neurons |
| **Sigmoid** | `0` to `1` | Binary Classification output | Outputs probability (`threshold = 0.5`) |
| **Softmax** | `0` to `1` (sum = `1`) | Multi-Class output | Probability for each of 3+ classes |
| **Tanh** | `-1` to `+1` | RNN / zero-centered layers | Balances positive and negative values |
| **Linear** | `-∞` to `∞` | Regression output | Predicts any continuous number (salary, price) |

### 3️⃣ Optimizers
| Optimizer | Best Use Case | How It Works |
| --- | --- | --- |
| **SGD** | Simple baselines | Fixed step size; can zigzag |
| **SGD + Momentum** | Computer vision / faster SGD | Remembers previous step velocity |
| **RMSprop** | RNNs, LSTMs, noisy data | Adapts learning rate per weight |
| **Adam** | **Default best (90% ANN/NLP)** | Combines Momentum + RMSprop |
| **AdamW** | Large DL / Transformers | Adam + cleaner Weight Decay |

### 4️⃣ Early Stopping & Dropout (Fighting Overfitting)
- **Early Stopping:** Watches `val_loss` and stops training when improvement stalls (`patience=10`, `restore_best_weights=True`).
- **Dropout:** Randomly turns off `20%–30%` of neurons during *training only* so the network doesn't rely on just a few neurons. Automatically turns off at test/prediction time!

### 5️⃣ Model Fitting: Underfitting vs Good Fit vs Overfitting

| Model Type | Train Accuracy | Val/Test Accuracy | Bias & Variance | Fix |
| --- | :-: | :-: | --- | --- |
| **Underfitting** | Low (~60%) | Low (~58%) | High Bias, Low Variance | Add layers/neurons, more epochs, better features |
| **Balanced (Good Fit)** | High (~87%) | High (~85%) | Low Bias, Low Variance | Ready to deploy! ✅ |
| **Overfitting** | Very High (~99%) | Low (~70%) | Low Bias, High Variance | EarlyStopping, Dropout, more data, smaller model |

---

## 📏 Loss Functions Cheat Sheet

| Problem Type | Output Activation | Loss Function | Example |
| --- | :-: | --- | --- |
| Regression (clean) | Linear | **MSE** (`mean_squared_error`) | Punishes big errors (outliers) heavily |
| Regression (outliers) | Linear | **MAE** / **Huber** | Salary prediction (`MAE = mean(|y - ŷ|)`) |
| Binary Classification | `sigmoid` | **Binary Cross-Entropy** | Bank Customer Churn (`0` or `1`) |
| Multi-Class (One-Hot `y`) | `softmax` | **Categorical Cross-Entropy** | Next-word prediction (one-hot target) |
| Multi-Class (Integer `y`) | `softmax` | **Sparse Categorical Cross-Entropy** | Large vocab (saves RAM!) |

- **RMSE** = `√MSE` (puts error back in original units like ₹ or `$`).
- **Huber Loss** = MSE for small errors + MAE for large outliers.

---

## 🏗️ End-to-End Tabular ANN Workflow (Bank Churn & Salary)

1. **Preprocess & Save `.pkl` Files:**
   - Drop ID columns (`RowNumber`, `CustomerId`, `Surname`)
   - `LabelEncoder` for binary text column (`Gender` → `0/1`)
   - `OneHotEncoder` for 3+ categories (`Geography` → binary columns so the model doesn't assume `Spain > France`)
   - `StandardScaler` (`fit_transform` on `X_train`, **only `transform`** on `X_test` to prevent **data leakage!**)
   - Save encoders & scaler with `pickle.dump()` so prediction & Streamlit reuse the exact same fit!
2. **Train & Save Model:**
   - Classification: `Dense(64, 'relu') → Dense(32, 'relu') → Dense(1, 'sigmoid')`, `BinaryCrossentropy`
   - Regression: `Dense(64, 'relu') → Dense(32, 'relu') → Dense(1)`, `mean_absolute_error`
   - Callbacks: `TensorBoard` + `EarlyStopping`
3. **Predict & Deploy:**
   - Load `model.h5` + `.pkl` files → encode & scale new input → `streamlit run app.py` → deploy on Streamlit Community Cloud using `requirements.txt` (keep secrets in Cloud Secrets, never in GitHub!).
4. **Hyperparameter Tuning (`GridSearchCV`):**
   - Wrap Keras model using `scikeras.wrappers.KerasClassifier`
   - Search grid like `neurons: [16, 32, 64, 128]`, `layers: [1, 2]`, `epochs: [50, 100]` with `cv=3`.

---

## ▶️ Run Demo

```bash
python ann_concepts_demo.py
```

---

<div align="center">

[📂 Day 4](../README.md) · [Next: LSTM & GRU →](../02-lstm-and-gru-architecture/README.md)

</div>
