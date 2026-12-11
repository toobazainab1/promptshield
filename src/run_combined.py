"""TF-IDF + sentence-embedding features combined, scored on validation."""
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.dataset import build_split, grouped_validation_split
from src.embeddings import embed_texts
from src.evaluate import metrics
from src.models import build_emb_lr, build_emb_svm


if __name__ == "__main__":
    train_df = build_split("train")
    core_train, val = grouped_validation_split(train_df)
    E_train = embed_texts(core_train["text"], f"core_train_{len(core_train)}")
    E_val = embed_texts(val["text"], f"val_{len(val)}")

    tfidf = TfidfVectorizer(ngram_range=(1, 2))
    T_train = tfidf.fit_transform(core_train["text"])  # fitted on training only
    T_val = tfidf.transform(val["text"])

    X_train = hstack([T_train, csr_matrix(E_train)]).tocsr()
    X_val = hstack([T_val, csr_matrix(E_val)]).tocsr()

    models = {
        "Combined + LR": build_emb_lr(42),
        "Combined + SVM": build_emb_svm(42),
    }
    for name, model in models.items():
        model.fit(X_train, core_train["label"])
        pred = model.predict(X_val)
        print(name, metrics(val["label"], pred))
