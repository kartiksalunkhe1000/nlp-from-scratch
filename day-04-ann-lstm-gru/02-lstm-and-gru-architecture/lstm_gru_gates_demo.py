"""Day 4 - Part 3: LSTM & GRU Gate Operations + Parameter Comparison (Pure NumPy)."""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def demo_forget_gate_examples() -> None:
    print("=== 1. LSTM Forget Gate Numerical Examples ===")
    c_prev = np.array([6.0, 8.0, 9.0])
    for label, f_t in [
        ("Complete Forget", np.array([0.0, 0.0, 0.0])),
        ("Complete Retain", np.array([1.0, 1.0, 1.0])),
        ("Partial Retain ", np.array([0.5, 1.0, 0.5])),
    ]:
        print(f"  {label} | f_t={f_t} -> retained={c_prev * f_t}")


def demo_single_lstm_step() -> None:
    print("\n=== 2. Single LSTM Cell Forward Step (h_dim=3, x_dim=4) ===")
    np.random.seed(42)
    h_prev = np.array([0.1, 0.2, 0.3])   # 3D
    c_prev = np.array([0.5, 0.4, 0.2])   # 3D
    x_t = np.array([0.0, 1.0, 0.5, 0.2]) # 4D

    concat = np.concatenate([h_prev, x_t])  # 7D
    W_f = np.random.randn(7, 3) * 0.3
    W_i = np.random.randn(7, 3) * 0.3
    W_c = np.random.randn(7, 3) * 0.3
    W_o = np.random.randn(7, 3) * 0.3
    b = np.zeros(3)

    f_t = sigmoid(concat @ W_f + b)
    i_t = sigmoid(concat @ W_i + b)
    c_tilde = np.tanh(concat @ W_c + b)
    c_t = (f_t * c_prev) + (i_t * c_tilde)
    o_t = sigmoid(concat @ W_o + b)
    h_t = o_t * np.tanh(c_t)

    print("  Forget gate (f_t)   :", np.round(f_t, 3))
    print("  Input gate  (i_t)   :", np.round(i_t, 3))
    print("  Candidate   (c~_t)  :", np.round(c_tilde, 3))
    print("  New Cell    (C_t)   :", np.round(c_t, 3))
    print("  Output gate (o_t)   :", np.round(o_t, 3))
    print("  New Hidden  (h_t)   :", np.round(h_t, 3))


def demo_single_gru_step() -> None:
    print("\n=== 3. Single GRU Cell Forward Step (h_dim=3, x_dim=4) ===")
    np.random.seed(42)
    h_prev = np.array([0.1, 0.2, 0.3])
    x_t = np.array([0.0, 1.0, 0.5, 0.2])

    W_z, U_z = np.random.randn(4, 3) * 0.3, np.random.randn(3, 3) * 0.3
    W_r, U_r = np.random.randn(4, 3) * 0.3, np.random.randn(3, 3) * 0.3
    W_h, U_h = np.random.randn(4, 3) * 0.3, np.random.randn(3, 3) * 0.3

    z_t = sigmoid(x_t @ W_z + h_prev @ U_z)
    r_t = sigmoid(x_t @ W_r + h_prev @ U_r)
    h_tilde = np.tanh(x_t @ W_h + (r_t * h_prev) @ U_h)
    h_t = (z_t * h_prev) + ((1.0 - z_t) * h_tilde)

    print("  Update gate (z_t)   :", np.round(z_t, 3))
    print("  Reset gate  (r_t)   :", np.round(r_t, 3))
    print("  Candidate   (h~_t)  :", np.round(h_tilde, 3))
    print("  New Hidden  (h_t)   :", np.round(h_t, 3))


def compare_parameter_counts(input_dim: int = 100, units: int = 150) -> None:
    print(f"\n=== 4. Parameter Count Comparison (input={input_dim}, units={units}) ===")
    rnn_params = units * (input_dim + units + 1)
    gru_params = 3 * units * (input_dim + units + 1)
    lstm_params = 4 * units * (input_dim + units + 1)
    print(f"  Simple RNN : {rnn_params:,}")
    print(f"  GRU        : {gru_params:,}  (~25% fewer than LSTM!)")
    print(f"  LSTM       : {lstm_params:,}")


if __name__ == "__main__":
    demo_forget_gate_examples()
    demo_single_lstm_step()
    demo_single_gru_step()
    compare_parameter_counts()
