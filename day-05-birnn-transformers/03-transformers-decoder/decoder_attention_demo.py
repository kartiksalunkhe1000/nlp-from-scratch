"""Day 5 - 03: Transformer Decoder Masked Softmax, Cross-Attention & Greedy Decoding (NumPy)."""

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def demo_masked_softmax() -> None:
    print("=== 1. Verified Look-Ahead Masked Softmax ===")
    row1 = np.array([0.3, -1e9, -1e9, -1e9])
    row2 = np.array([0.7, 1.9, -1e9, -1e9])
    print("  Row 1 [0.3, -inf, -inf, -inf] ->", np.round(softmax(row1), 2).tolist())
    print("  Row 2 [0.7,  1.9, -inf, -inf] ->", np.round(softmax(row2), 2).tolist(), "(verified!)")


def demo_cross_attention() -> None:
    print("\n=== 2. Cross-Attention ('Je suis etudiant' -> predicting 'am') ===")
    src_tokens = ["Je", "suis", "etudiant"]
    # Encoder K, V (3 source tokens x 2 dims)
    K_enc = np.array([[0.2, 0.1], [0.9, 0.9], [0.1, 0.4]])
    V_enc = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    # Decoder Q while predicting "am"
    Q_dec = np.array([1.2, 1.1])

    scores = (K_enc @ Q_dec) / np.sqrt(K_enc.shape[1])
    weights = softmax(scores)
    out = weights @ V_enc

    print("  Source tokens :", src_tokens)
    print("  Attn weights  :", np.round(weights, 3).tolist(), "(highest on 'suis'!)")
    print("  Cross output  :", np.round(out, 3).tolist())


def demo_linear_softmax_decoding() -> None:
    print("\n=== 3. Final Linear + Softmax Greedy Decoding ===")
    vocab = ["a", "am", "I", "thanks", "student", "<eos>"]
    logits = np.array([0.5, 2.8, 1.1, 0.2, 0.4, 0.1])
    probs = softmax(logits)
    best_idx = int(np.argmax(probs))

    for word, p in zip(vocab, probs):
        print(f"  {word:<8}: {p:.3f}")
    print(f"  -> Greedy argmax picks: '{vocab[best_idx]}' (index={best_idx})")


if __name__ == "__main__":
    demo_masked_softmax()
    demo_cross_attention()
    demo_linear_softmax_decoding()
