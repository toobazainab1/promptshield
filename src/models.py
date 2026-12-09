"""Models for PromptShield: TF-IDF + Logistic Regression and LinearSVC."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def build_tfidf_lr(seed=42):
    """TF-IDF (word 1-2 grams) + Logistic Regression."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(
            class_weight="balanced", random_state=seed, max_iter=1000)),
    ])


def build_tfidf_svm(seed=42):
    """TF-IDF (word 1-2 grams) + LinearSVC."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LinearSVC(class_weight="balanced", random_state=seed)),
    ])


def build_emb_lr(seed=42):
    """Logistic Regression on frozen sentence embeddings."""
    return LogisticRegression(class_weight="balanced", random_state=seed, max_iter=1000)


def build_emb_svm(seed=42):
    """LinearSVC on frozen sentence embeddings."""
    return LinearSVC(class_weight="balanced", random_state=seed)
