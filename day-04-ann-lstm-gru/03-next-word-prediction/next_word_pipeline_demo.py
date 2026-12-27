"""Day 4 - Part 4: Next-Word Prediction Data Pipeline (Pure Python + NumPy Demo)."""

import re
import numpy as np


def build_vocab(lines: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Assign each unique word an integer ID starting at 1 (0 is reserved for padding)."""
    words = []
    for line in lines:
        tokens = re.findall(r"[a-z]+", line.lower())
        words.extend(tokens)

    unique_words = sorted(set(words))
    word_to_idx = {word: i + 1 for i, word in enumerate(unique_words)}
    idx_to_word = {i: word for word, i in word_to_idx.items()}
    return word_to_idx, idx_to_word


def make_ngram_sequences(lines: list[str], word_to_idx: dict[str, int]) -> list[list[int]]:
    """Create progressive flashcard sequences like [to, be], [to, be, or], ..."""
    sequences = []
    for line in lines:
        tokens = re.findall(r"[a-z]+", line.lower())
        ids = [word_to_idx[w] for w in tokens]
        for i in range(1, len(ids)):
            sequences.append(ids[: i + 1])
    return sequences


def pre_pad(sequences: list[list[int]], max_len: int) -> np.ndarray:
    """Pad shorter sequences with leading zeros (padding='pre')."""
    padded = np.zeros((len(sequences), max_len), dtype=int)
    for row_idx, seq in enumerate(sequences):
        seq = seq[-max_len:]
        padded[row_idx, -len(seq) :] = seq
    return padded


def demo_next_word_pipeline() -> None:
    lines = [
        "To be or not to be",
        "To sleep perchance to dream",
        "Words without thoughts never to heaven go",
    ]

    word_to_idx, idx_to_word = build_vocab(lines)
    total_words = len(word_to_idx) + 1  # +1 for padding index 0
    print("=== 1. Vocabulary ===")
    print(f"Total words (incl. pad=0): {total_words}")
    print("Sample word_index:", dict(list(word_to_idx.items())[:8]))

    raw_seqs = make_ngram_sequences(lines, word_to_idx)
    max_seq_len = max(len(s) for s in raw_seqs)
    padded = pre_pad(raw_seqs, max_seq_len)

    print("\n=== 2. First 5 Pre-Padded N-Gram Sequences ===")
    for row in padded[:5]:
        print(" ", row.tolist())

    X, y = padded[:, :-1], padded[:, -1]
    print(f"\n=== 3. X / y Shapes ===\n  X shape: {X.shape}  (input length = max_seq_len - 1)")
    print(f"  y shape: {y.shape}  (next-word IDs)")

    print("\n=== 4. Human-Readable Flashcards (First 4) ===")
    for i in range(4):
        input_words = [idx_to_word[tok] for tok in X[i] if tok != 0]
        target_word = idx_to_word[int(y[i])]
        print(f"  {input_words} -> '{target_word}'")

    print("\n=== 5. Simulated Argmax Next-Word Lookup ===")
    # Fake softmax probabilities just to demonstrate argmax -> word lookup
    probs = np.zeros(total_words)
    probs[word_to_idx["be"]] = 0.72
    probs[word_to_idx["dream"]] = 0.18
    probs[word_to_idx["go"]] = 0.10
    pred_id = int(np.argmax(probs))
    print(f"  Input: 'To be or not to' -> Predicted next word: '{idx_to_word[pred_id]}' (prob={probs[pred_id]:.2f})")


if __name__ == "__main__":
    demo_next_word_pipeline()
