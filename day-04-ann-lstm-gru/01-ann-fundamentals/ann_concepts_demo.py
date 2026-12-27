"""Day 4 - Part 2: ANN Building Blocks, Activations, Losses & Dropout (Pure NumPy Demo)."""

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def demo_activations() -> None:
    print("=== 1. Activation Functions Comparison ===")
    vals = np.array([-2.0, -0.5, 0.0, 1.0, 3.0])
    print("Input      :", vals)
    print("ReLU       :", relu(vals))
    print("Leaky ReLU :", np.round(leaky_relu(vals), 3))
    print("Sigmoid    :", np.round(sigmoid(vals), 3))
    print("Tanh       :", np.round(tanh(vals), 3))
    print("Softmax    :", np.round(softmax(np.array([2.0, 1.0, 0.1])), 3), "(sum=1)")


def demo_losses() -> None:
    print("\n=== 2. Regression Losses (Notice Outlier Penalty!) ===")
    y_true = np.array([50.0, 60.0, 70.0])
    y_pred = np.array([48.0, 62.0, 80.0])  # Error on 3rd sample = 10 (outlier)
    errors = y_true - y_pred

    mse = float(np.mean(errors**2))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(mse))
    delta = 5.0
    huber = float(np.mean(np.where(np.abs(errors) <= delta, 0.5 * errors**2, delta * (np.abs(errors) - 0.5 * delta))))

    print(f"  Errors: {errors}")
    print(f"  MSE   : {mse:.2f}  (squares big errors heavily!)")
    print(f"  MAE   : {mae:.2f}  (steady linear penalty)")
    print(f"  RMSE  : {rmse:.2f}  (back to original unit)")
    print(f"  Huber : {huber:.2f}  (smooth for small, linear for outliers)")

    print("\n=== 3. Binary Cross-Entropy (True y = 1) ===")
    for p in [0.95, 0.90, 0.50, 0.10, 0.01]:
        bce = -np.log(p)
        print(f"  y_hat = {p:.2f} -> BCE Loss = {bce:.3f}")


def demo_dropout() -> None:
    print("\n=== 4. Dropout Demo (rate = 0.2 -> ~20% neurons OFF during training) ===")
    np.random.seed(7)
    layer_output = np.array([1.2, 0.8, 2.5, 0.4, 1.9, 3.1, 0.7, 1.5, 2.0, 0.9])
    rate = 0.2
    mask = (np.random.rand(*layer_output.shape) >= rate).astype(float)
    dropped = (layer_output * mask) / (1.0 - rate)  # Inverted dropout scaling
    print("  Original:", layer_output)
    print("  Mask    :", mask.astype(int))
    print("  Dropped :", np.round(dropped, 2))


def demo_standard_scaling_no_leakage() -> None:
    print("\n=== 5. StandardScaler (Fit on Train ONLY, Transform Test) ===")
    X_train = np.array([[25.0, 50000.0], [35.0, 80000.0], [45.0, 110000.0]])
    X_test = np.array([[40.0, 60000.0]])

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    print("  Train mean/std  :", mean, std)
    print("  Scaled X_train  :\n", np.round(X_train_scaled, 3))
    print("  Scaled X_test   :", np.round(X_test_scaled, 3))


if __name__ == "__main__":
    demo_activations()
    demo_losses()
    demo_dropout()
    demo_standard_scaling_no_leakage()
