"""Day 5 - 02: Transformer Encoder Math Demo & Verified Corrections (Pure NumPy)."""

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def demo_scaling_effect() -> None:
    print("=== 1. Why Dividing by sqrt(d_k) Matters ===")
    raw_scores = np.array([6.0, 4.0])
    d_k = 4.0
    print("  Without scaling softmax([6, 4]) :", np.round(softmax(raw_scores), 4))
    print("  With /sqrt(4)   softmax([3, 2]) :", np.round(softmax(raw_scores / np.sqrt(d_k)), 4))


def demo_the_cat_sat_attention() -> None:
    print("\n=== 2. Verified 'The Cat Sat' Self-Attention (d_k=4, W_Q=W_K=W_V=I) ===")
    X = np.array([
        [1.0, 0.0, 1.0, 0.0],  # The
        [0.0, 1.0, 0.0, 1.0],  # Cat
        [1.0, 1.0, 1.0, 1.0],  # Sat
    ])
    d_k = X.shape[1]
    scores = (X @ X.T) / np.sqrt(d_k)
    weights = softmax(scores, axis=1)
    context = weights @ X

    print("  Raw dot products for 'The'    :", (X[0] @ X.T).tolist())
    print("  Scaled scores for 'The'       :", np.round(scores[0], 4).tolist())
    print("  Softmax weights for 'The'     :", np.round(weights[0], 4).tolist())
    print("  Verified output vec for 'The' :", np.round(context[0], 4).tolist())


def demo_positional_encoding() -> None:
    print("\n=== 3. Sinusoidal Positional Encoding (d_model=4) ===")
    d_model = 4
    for pos in [0, 1]:
        pe = np.zeros(d_model)
        for i in range(0, d_model, 2):
            denom = 10000 ** (i / d_model)
            pe[i] = np.sin(pos / denom)
            pe[i + 1] = np.cos(pos / denom)
        print(f"  pos={pos} exact : {np.round(pe, 5).tolist()}  | 2dp: {np.round(pe, 2).tolist()}")


def demo_layer_norm() -> None:
    print("\n=== 4. LayerNorm Example (Token 'cat' = [2, 4, 6, 8]) ===")
    x = np.array([2.0, 4.0, 6.0, 8.0])
    mu = np.mean(x)
    var = np.var(x)
    eps = 1e-5
    x_hat = (x - mu) / np.sqrt(var + eps)
    print(f"  mean={mu:.1f}, variance={var:.1f}, std={np.sqrt(var):.3f}")
    print("  LayerNorm output:", np.round(x_hat, 3).tolist())


if __name__ == "__main__":
    demo_scaling_effect()
    demo_the_cat_sat_attention()
    demo_positional_encoding()
    demo_layer_norm()
