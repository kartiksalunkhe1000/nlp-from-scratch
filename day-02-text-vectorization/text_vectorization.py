"""Day 2 - Text Vectorization & Word2Vec Concepts (Simple Runnable Examples)."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def demo_one_hot_encoding() -> None:
    print("=== 1. One-Hot Encoding (Custom Simple Example) ===")
    vocab = ["good", "bad", "pizza"]
    word_to_idx = {word: i for i, word in enumerate(vocab)}

    for word in vocab:
        vector = [0] * len(vocab)
        vector[word_to_idx[word]] = 1
        print(f"  {word:<6} -> {vector}")


def demo_bow_and_ngrams() -> None:
    print("\n=== 2. Bag of Words (Binary & Count) ===")
    sentences = [
        "the food is good very good",
        "the food is not good",
        "pizza is amazing and good",
    ]

    count_vec = CountVectorizer()
    X_count = count_vec.fit_transform(sentences).toarray()
    print("Vocabulary:", count_vec.get_feature_names_out().tolist())
    print("Count BoW:\n", X_count)

    binary_vec = CountVectorizer(binary=True)
    X_binary = binary_vec.fit_transform(sentences).toarray()
    print("Binary BoW:\n", X_binary)

    print("\n=== 3. N-Grams (Bigrams) ===")
    bigram_vec = CountVectorizer(ngram_range=(2, 2))
    X_bigram = bigram_vec.fit_transform(sentences).toarray()
    print("Bigrams:", bigram_vec.get_feature_names_out().tolist())
    print("Bigram Matrix:\n", X_bigram)


def demo_tfidf() -> None:
    print("\n=== 4. TF-IDF ===")
    sentences = [
        "good boy",
        "good girl",
        "boy girl good",
    ]
    tfidf = TfidfVectorizer()
    X = tfidf.fit_transform(sentences).toarray()
    print("Features:", tfidf.get_feature_names_out().tolist())
    print("TF-IDF Scores (rounded):\n", np.round(X, 3))


def demo_cbow_and_skipgram_pairs() -> None:
    print("\n=== 5. Word2Vec Training Pairs: CBOW vs Skip-Gram ===")
    tokens = ["the", "cat", "sits", "on", "the", "mat"]
    window = 1

    print("Sentence:", " ".join(tokens))
    print("\nCBOW pairs (context -> target):")
    for i in range(window, len(tokens) - window):
        context = tokens[i - window : i] + tokens[i + 1 : i + window + 1]
        print(f"  {context} -> '{tokens[i]}'")

    print("\nSkip-Gram pairs (target -> context):")
    for i in range(window, len(tokens) - window):
        target = tokens[i]
        for j in range(i - window, i + window + 1):
            if j != i:
                print(f"  '{target}' -> '{tokens[j]}'")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def demo_average_word2vec() -> None:
    print("\n=== 6. Average Word2Vec & Cosine Similarity (Toy Vectors) ===")
    # Small 3-dim toy embeddings just to show the idea without downloading 1.6 GB model
    embeddings = {
        "happy": np.array([0.9, 0.8, 0.1]),
        "excited": np.array([0.85, 0.9, 0.15]),
        "angry": np.array([-0.8, -0.7, 0.2]),
        "food": np.array([0.2, 0.1, 0.9]),
        "good": np.array([0.8, 0.7, 0.2]),
    }

    print("sim(happy, excited):", round(cosine_similarity(embeddings["happy"], embeddings["excited"]), 3))
    print("sim(happy, angry)  :", round(cosine_similarity(embeddings["happy"], embeddings["angry"]), 3))

    sentence = ["food", "good", "happy"]
    sent_vector = np.mean([embeddings[w] for w in sentence], axis=0)
    print(f"Average Word2Vec for {sentence}: {np.round(sent_vector, 3)}")

    print("\nTip: For real 300-dim vectors, use Gensim:")
    print("  import gensim.downloader as api")
    print("  wv = api.load('word2vec-google-news-300')")
    print("  wv.most_similar(positive=['king', 'woman'], negative=['man'])")


if __name__ == "__main__":
    demo_one_hot_encoding()
    demo_bow_and_ngrams()
    demo_tfidf()
    demo_cbow_and_skipgram_pairs()
    demo_average_word2vec()
