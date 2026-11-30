"""Train TF-IDF models on core_train and score them on validation."""
from sklearn.metrics import confusion_matrix

from src.dataset import build_split, grouped_validation_split
from src.models import build_tfidf_lr, build_tfidf_svm


def quick_metrics(y_true, y_pred):
    """Temporary metrics until we plug in Tooba's evaluate.metrics()."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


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
        print(name, quick_metrics(val["label"], pred))
