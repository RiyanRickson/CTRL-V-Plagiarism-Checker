
import re
from difflib import SequenceMatcher

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", str(text).lower())


def split_sentences(text):
    """Split text into sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", str(text))
    return [s.strip() for s in sentences if s.strip()]


def compare_texts(text_a, text_b):
    """
    Compare two texts and return similarity metrics
    in the exact structure expected by ui.py.
    """

    text_a = str(text_a or "").strip()
    text_b = str(text_b or "").strip()

    if not text_a or not text_b:
        raise ValueError(
            "Both files must contain readable text."
        )

    words_a = tokenize(text_a)
    words_b = tokenize(text_b)

    if not words_a or not words_b:
        raise ValueError(
            "Could not find readable words in both files."
        )

    # 1. Lexical similarity
    score = SequenceMatcher(
        None,
        words_a,
        words_b
    ).ratio() * 100

    # 2. TF-IDF similarity
    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english"
        )

        tfidf_matrix = vectorizer.fit_transform(
            [text_a, text_b]
        )

        tfidf = cosine_similarity(
            tfidf_matrix[0:1],
            tfidf_matrix[1:2]
        )[0][0] * 100

    except ValueError:
        tfidf = 0.0

    # 3. Unique-word overlap (Jaccard)
    set_a = set(words_a)
    set_b = set(words_b)

    union = set_a | set_b
    intersection = set_a & set_b

    jaccard = (
        len(intersection) / len(union) * 100
        if union else 0.0
    )

    # 4. Directional vocabulary coverage
    coverage_a = (
        len(intersection) / len(set_a) * 100
        if set_a else 0.0
    )

    coverage_b = (
        len(intersection) / len(set_b) * 100
        if set_b else 0.0
    )

    # 5. Matching sentence pairs
    sentences_a = split_sentences(text_a)
    sentences_b = split_sentences(text_b)

    passages = []

    if sentences_a and sentences_b:
        try:
            sentence_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english"
            )

            sentence_matrix = sentence_vectorizer.fit_transform(
                sentences_a + sentences_b
            )

            count_a = len(sentences_a)

            similarities = cosine_similarity(
                sentence_matrix[:count_a],
                sentence_matrix[count_a:]
            )

            candidates = []

            for i in range(len(sentences_a)):
                for j in range(len(sentences_b)):
                    similarity = float(
                        similarities[i][j] * 100
                    )

                    if similarity >= 35:
                        candidates.append({
                            "similarity": round(similarity, 1),
                            "a": sentences_a[i],
                            "b": sentences_b[j]
                        })

            # Highest-scoring matches first
            candidates.sort(
                key=lambda item: item["similarity"],
                reverse=True
            )

            # Keep only the five strongest matches
            used_a = set()
            used_b = set()

            for pair in candidates:
                if (
                    pair["a"] not in used_a
                    and pair["b"] not in used_b
                ):
                    passages.append(pair)
                    used_a.add(pair["a"])
                    used_b.add(pair["b"])

                if len(passages) >= 5:
                    break

        except ValueError:
            passages = []

    return {
        "score": round(score, 2),
        "tfidf": round(float(tfidf), 2),
        "jaccard": round(jaccard, 2),
        "words_a": len(words_a),
        "words_b": len(words_b),
        "coverage_a": round(coverage_a, 2),
        "coverage_b": round(coverage_b, 2),
        "passages": passages
    }
