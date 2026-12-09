"""Train TF-IDF models on core_train and score them on validation."""
from src.dataset import build_split, grouped_validation_split
from src.evaluate import metrics
from src.models import build_tfidf_lr, build_tfidf_svm


if __name__ == "__main__":
    train_df = build_split("train")
    core_train, val = grouped_validation_split(train_df)
    print("core_train:", len(core_train), "| val:", len(val))

    models = {
        "TF-IDF + LR": build_tfidf_lr(42),
        "TF-IDF + SVM": build_tfidf_svm(42),
    }
    for name, model in models.items():
        model.fit(core_train["text"], core_train["label"])
        pred = model.predict(val["text"])
        print(name, metrics(val["label"], pred))
