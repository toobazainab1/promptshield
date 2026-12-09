"""Train and save the two models used by the Streamlit app."""
from pathlib import Path

import joblib

from src.dataset import build_split, grouped_validation_split
from src.embeddings import embed_texts
from src.models import build_emb_svm, build_tfidf_svm


if __name__ == "__main__":
    core_train, _ = grouped_validation_split(build_split("train"))
    X = embed_texts(core_train["text"], f"core_train_{len(core_train)}")
    Path("models").mkdir(exist_ok=True)
    joblib.dump(build_emb_svm(42).fit(X, core_train["label"]), "models/emb_svm.joblib")
    joblib.dump(build_tfidf_svm(42).fit(core_train["text"], core_train["label"]), "models/tfidf_svm.joblib")
    print("saved models/emb_svm.joblib and models/tfidf_svm.joblib")
