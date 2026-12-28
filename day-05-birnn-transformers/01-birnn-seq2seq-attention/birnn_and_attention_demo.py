"""Day 5 - 01: Bidirectional RNN Concatenation & Bahdanau-Style Attention Demo (NumPy)."""

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def demo_bidirectional_concat() -> None:
    print("=== 1. Bidirectional RNN Output Concatenation ===")
    words = ["Teddy", "___", "bears"]
    # Toy 2-dim forward (past) & 2-dim backward (future) hidden states
    fwd = np.array([[0.2, 0.4], [0.5, 0.1], [0.8, 0.3]])
    bwd = np.array([[0.9, 0.2], [0.7, 0.6], [0.1, 0.5]])

    combined = np.concatenate([fwd, bwd], axis=1)
    for w, h in zip(words, combined):
        print(f"  {w:<6} -> [fwd, bwd] = {h.tolist()}  (dim={len(h)})")


def demo_bahdanau_attention() -> None:
    print("\n=== 2. Bahdanau Attention ('I love India' -> generating 'Bharat') ===")
    source_words = ["I", "love", "India"]
    # Toy encoder hidden states (3 words x 2 dims)
    enc_states = np.array([
        [0.1, 0.2],   # "I"
        [0.3, 0.1],   # "love"
        [0.9, 0.8],   # "India"
    ])
    # Decoder query while generating "Bharat" aligns strongly with "India"
    dec_query = np.array([1.2, 1.1])

    scores = enc_states @ dec_query
    weights = softmax(scores * 2.0)  # Sharpen slightly for clearer illustration
    context = weights @ enc_states

    print("  Source words :", source_words)
    print("  Scores       :", np.round(scores, 3))
    print("  Attn weights :", np.round(weights, 3), f"(sum={weights.sum():.2f})")
    print("  Context vec  :", np.round(context, 3))


if __name__ == "__main__":
    demo_bidirectional_concat()
    demo_bahdanau_attention()
