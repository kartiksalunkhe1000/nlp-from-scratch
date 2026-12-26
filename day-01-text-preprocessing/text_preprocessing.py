"""Day 1 - Text Preprocessing & Cleaning using NLTK (Simple Examples)."""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, RegexpStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer, sent_tokenize, word_tokenize, wordpunct_tokenize


def download_nltk_data() -> None:
    """Download required NLTK packages if they are missing."""
    packages = [
        "punkt",
        "punkt_tab",
        "stopwords",
        "wordnet",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
        "maxent_ne_chunker",
        "maxent_ne_chunker_tab",
        "words",
    ]
    for pkg in packages:
        nltk.download(pkg, quiet=True)


def demo_basic_terms_and_tokenization() -> None:
    print("=== 1. Tokenization & Basic Terms ===")
    corpus = (
        "Hello learners, welcome to Riya's Python club! "
        "We study NLP every day. It's fun and practical."
    )

    sentences = sent_tokenize(corpus)
    words = word_tokenize(corpus)
    vocab = sorted(set(w.lower() for w in words if w.isalpha()))

    print("Documents (Sentences):")
    for idx, sent in enumerate(sentences, start=1):
        print(f"  {idx}. {sent}")

    print(f"\nVocabulary Size: {len(vocab)}")
    print(f"Sample Vocabulary: {vocab}")

    sample = "Riya's Python notes are great. Let's revise NLP."
    print("\nComparing 3 Word Tokenizers:")
    print("  word_tokenize        :", word_tokenize(sample))
    print("  wordpunct_tokenize   :", wordpunct_tokenize(sample))
    print("  TreebankWordTokenizer:", TreebankWordTokenizer().tokenize(sample))


def demo_stemming() -> None:
    print("\n=== 2. Stemming (Porter, Regexp, Snowball) ===")
    words = ["playing", "plays", "played", "history", "fairly", "sportingly", "goes"]

    porter = PorterStemmer()
    snowball = SnowballStemmer("english")
    regexp = RegexpStemmer("ing$|s$|ed$|able$", min=4)

    print(f"{'Word':<12} {'Porter':<12} {'Snowball':<12} {'Regexp':<12}")
    print("-" * 48)
    for word in words:
        print(f"{word:<12} {porter.stem(word):<12} {snowball.stem(word):<12} {regexp.stem(word):<12}")


def demo_lemmatization() -> None:
    print("\n=== 3. Lemmatization (WordNetLemmatizer) ===")
    lemmatizer = WordNetLemmatizer()
    words = ["playing", "plays", "played", "going", "goes", "history", "finalized"]

    for word in words:
        print(f"  {word:<12} -> {lemmatizer.lemmatize(word, pos='v')}")


def demo_stopwords_cleaning() -> None:
    print("\n=== 4. Stopwords Removal + Lemmatization ===")
    paragraph = (
        "I am very happy with this phone. "
        "The battery lasts all day and the camera takes clear photos."
    )
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    cleaned_sentences = []
    for sent in sent_tokenize(paragraph):
        # Keep only letters, lowercase, and split into words
        tokens = re.sub(r"[^a-zA-Z]", " ", sent).lower().split()
        cleaned = [lemmatizer.lemmatize(w, pos="v") for w in tokens if w not in stop_words]
        cleaned_sentences.append(" ".join(cleaned))

    print("Original:", paragraph)
    print("Cleaned :", " | ".join(cleaned_sentences))


def demo_pos_and_ner() -> None:
    print("\n=== 5. POS Tagging & Named Entity Recognition (NER) ===")
    sentence = "Virat Kohli scored a century in Mumbai for India."

    tokens = word_tokenize(sentence)
    pos_tags = nltk.pos_tag(tokens)
    print("POS Tags:", pos_tags)

    ner_tree = nltk.ne_chunk(pos_tags)
    entities = []
    for chunk in ner_tree:
        if hasattr(chunk, "label"):
            entity_text = " ".join(word for word, _ in chunk)
            entities.append((entity_text, chunk.label()))

    print("Named Entities:", entities)


if __name__ == "__main__":
    download_nltk_data()
    demo_basic_terms_and_tokenization()
    demo_stemming()
    demo_lemmatization()
    demo_stopwords_cleaning()
    demo_pos_and_ner()
