"""Train classifiers on frozen sentence embeddings and score them on validation."""
from src.dataset import build_split, grouped_validation_split
from src.embeddings import embed_texts
from src.evaluate import metrics
from src.models import build_emb_lr, build_emb_svm


if __name__ == "__main__":
    train_df = build_split("train")
    core_train, val = grouped_validation_split(train_df)
    X_train = embed_texts(core_train["text"], f"core_train_{len(core_train)}")
    X_val = embed_texts(val["text"], f"val_{len(val)}")

    models = {
        "Embeddings + LR": build_emb_lr(42),
        "Embeddings + SVM": build_emb_svm(42),
    }
    for name, model in models.items():
        model.fit(X_train, core_train["label"])
        pred = model.predict(X_val)
        print(name, metrics(val["label"], pred))
