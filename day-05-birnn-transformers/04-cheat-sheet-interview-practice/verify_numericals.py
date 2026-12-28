"""Day 5 - 04: Verify All 7 Practice Numericals (N1-N7) in Pure NumPy."""

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def main() -> None:
    print("=== Verifying Practice Numericals N1-N7 ===")

    # N1: Softmax([2, 1, 0])
    n1 = softmax(np.array([2.0, 1.0, 0.0]))
    print("N1 Softmax([2,1,0])  :", np.round(n1, 3).tolist())

    # N2: LayerNorm([1, 3, 5, 7])
    x = np.array([1.0, 3.0, 5.0, 7.0])
    n2 = (x - x.mean()) / np.sqrt(x.var() + 1e-5)
    print("N2 LayerNorm([1..7]) :", np.round(n2, 3).tolist())

    # N3: LSTM cell update
    c = np.array([4.0, 2.0])
    f = np.array([0.5, 0.0])
    i = np.array([1.0, 1.0])
    c_tilde = np.array([0.5, -1.0])
    n3 = f * c + i * c_tilde
    print("N3 New LSTM cell c   :", n3.tolist())

    # N4: Textbook LSTM params (input=5, hidden=3)
    inp, h = 5, 3
    n4 = 4 * (h * (h + inp) + h)
    print("N4 LSTM params (5,3) :", n4)

    # N5: Scaled dot-product attention
    q = np.array([1.0, 0.0])
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    V = np.array([[10.0, 0.0], [0.0, 10.0]])
    weights = softmax((K @ q) / np.sqrt(2.0))
    n5 = weights @ V
    print("N5 Attention output  :", np.round(n5, 2).tolist(), f"(weights={np.round(weights, 3).tolist()})")

    # N6: Head dimension d_k
    print("N6 d_k (768 / 12)    :", 768 // 12)

    # N7: BCE(y=1, y_hat=0.5)
    print("N7 BCE(1, 0.5)       :", round(float(-np.log(0.5)), 3))


if __name__ == "__main__":
    main()
