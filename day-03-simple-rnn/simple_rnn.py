"""Day 3 - Simple RNN Forward Pass, Parameter Count, BPTT & Vanishing Gradient."""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(sig_out: np.ndarray) -> np.ndarray:
    return sig_out * (1.0 - sig_out)


def count_rnn_parameters(input_size: int, hidden_size: int, output_size: int) -> None:
    print("=== 1. Trainable Parameters in Simple RNN ===")
    w_i = input_size * hidden_size
    w_h = hidden_size * hidden_size
    w_o = hidden_size * output_size
    biases = hidden_size + output_size
    total = w_i + w_h + w_o + biases

    print(f"  Input={input_size}, Hidden={hidden_size}, Output={output_size}")
    print(f"  W_i (input->hidden)  : {w_i}")
    print(f"  W_h (hidden->hidden) : {w_h}")
    print(f"  W_o (hidden->output) : {w_o}")
    print(f"  Biases (hidden+out)  : {biases}")
    print(f"  Total Parameters     : {total}")


def demo_forward_and_simple_bptt() -> None:
    print("\n=== 2. Simple RNN Forward Pass + Mini BPTT Update ===")
    np.random.seed(42)

    # Tiny sentence: "the food is good" -> 4 one-hot word vectors (vocab size = 4)
    # Target y = 1 (Positive sentiment)
    inputs = [
        np.array([[1.0, 0.0, 0.0, 0.0]]),  # t=1: "the"
        np.array([[0.0, 1.0, 0.0, 0.0]]),  # t=2: "food"
        np.array([[0.0, 0.0, 1.0, 0.0]]),  # t=3: "is"
        np.array([[0.0, 0.0, 0.0, 1.0]]),  # t=4: "good"
    ]
    y_true = np.array([[1.0]])

    input_size, hidden_size, output_size = 4, 3, 1
    lr = 0.1

    W_i = np.random.randn(input_size, hidden_size) * 0.5
    W_h = np.random.randn(hidden_size, hidden_size) * 0.5
    W_o = np.random.randn(hidden_size, output_size) * 0.5
    b_h = np.zeros((1, hidden_size))
    b_o = np.zeros((1, output_size))

    # --- Forward Propagation Through Time ---
    h_states = [np.zeros((1, hidden_size))]  # O_0 = 0
    for t, x_t in enumerate(inputs, start=1):
        h_next = sigmoid(x_t @ W_i + h_states[-1] @ W_h + b_h)
        h_states.append(h_next)
        print(f"  t={t} hidden state: {np.round(h_next[0], 4)}")

    y_pred = sigmoid(h_states[-1] @ W_o + b_o)
    loss = 0.5 * float(((y_true - y_pred) ** 2).item())
    print(f"  Predicted y_hat: {y_pred[0, 0]:.4f} | True y: {y_true[0, 0]:.1f} | Loss: {loss:.4f}")

    # --- Simple Backpropagation Through Time (BPTT) ---
    d_y = (y_pred - y_true) * sigmoid_derivative(y_pred)
    dW_o = h_states[-1].T @ d_y
    db_o = d_y

    dW_i = np.zeros_like(W_i)
    dW_h = np.zeros_like(W_h)
    db_h = np.zeros_like(b_h)

    d_h_next = d_y @ W_o.T
    for t in reversed(range(len(inputs))):
        d_raw = d_h_next * sigmoid_derivative(h_states[t + 1])
        dW_i += inputs[t].T @ d_raw
        dW_h += h_states[t].T @ d_raw
        db_h += d_raw
        d_h_next = d_raw @ W_h.T

    # Gradient descent update
    W_o -= lr * dW_o
    W_h -= lr * dW_h
    W_i -= lr * dW_i
    b_o -= lr * db_o
    b_h -= lr * db_h

    # Check prediction after 1 BPTT step
    h_check = np.zeros((1, hidden_size))
    for x_t in inputs:
        h_check = sigmoid(x_t @ W_i + h_check @ W_h + b_h)
    y_after = sigmoid(h_check @ W_o + b_o)
    loss_after = 0.5 * float(((y_true - y_after) ** 2).item())
    print(f"  After 1 BPTT step -> y_hat: {y_after[0, 0]:.4f} | Loss: {loss_after:.4f}")


def demo_vanishing_gradient() -> None:
    print("\n=== 3. Vanishing Gradient Problem Demo (Max Sigmoid Derivative = 0.25) ===")
    max_sigmoid_deriv = 0.25
    for steps in [1, 4, 10, 20, 50]:
        product = max_sigmoid_deriv**steps
        print(f"  Sentence length {steps:>2} words -> 0.25^{steps:<2} = {product:.12e}")


if __name__ == "__main__":
    count_rnn_parameters(input_size=5, hidden_size=3, output_size=1)
    demo_forward_and_simple_bptt()
    demo_vanishing_gradient()
