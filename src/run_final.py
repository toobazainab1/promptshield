"""Final experiment: 6 models + 2 baselines, 3 seeds, validation and test (test used once)."""
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.baselines import keyword_baseline, majority_baseline
from src.dataset import build_split, grouped_validation_split
from src.embeddings import embed_texts
from src.evaluate import metrics
from src.models import build_emb_lr, build_emb_svm, build_tfidf_svm

SEEDS = [42, 123, 2026]
CLASSIFIERS = {"LR": build_emb_lr, "SVM": build_emb_svm}

if __name__ == "__main__":
    train_df = build_split("train")
    core_train, val = grouped_validation_split(train_df)
    test = build_split("test")
    sets = {"val": val, "test": test}
    print("core_train", len(core_train), "| val", len(val), "| test", len(test))

    # Embeddings (cached on disk after the first run)
    emb = {
        "train": embed_texts(core_train["text"], f"core_train_{len(core_train)}"),
        "val": embed_texts(val["text"], f"val_{len(val)}"),
        "test": embed_texts(test["text"], f"test_{len(test)}"),
    }
    # TF-IDF fitted on training data only
    tfidf = TfidfVectorizer(ngram_range=(1, 2))
    tf = {"train": tfidf.fit_transform(core_train["text"])}
    tf["val"] = tfidf.transform(val["text"])
    tf["test"] = tfidf.transform(test["text"])

    feats = {
        "TF-IDF": {k: tf[k] for k in tf},
        "Embeddings": {k: emb[k] for k in emb},
        "Combined": {k: hstack([tf[k], csr_matrix(emb[k])]).tocsr() for k in tf},
    }

    rows = []
    preds42 = {}
    y_train = core_train["label"]
    for seed in SEEDS:
        for fname, X in feats.items():
            for cname, builder in CLASSIFIERS.items():
                name = f"{fname} + {cname}"
                model = builder(seed).fit(X["train"], y_train)
                for split, df in sets.items():
                    pred = model.predict(X[split])
                    rows.append({"model": name, "seed": seed, "split": split,
                                 **metrics(df["label"], pred)})
                    if seed == 42 and split == "test":
                        preds42[name] = pred
        for split, df in sets.items():
            for name, pred in [("Majority class", majority_baseline(y_train, len(df))),
                               ("Keyword rule", keyword_baseline(df["text"]))]:
                rows.append({"model": name, "seed": seed, "split": split,
                             **metrics(df["label"], pred)})

    Path("reports").mkdir(exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv("reports/results_all_seeds.csv", index=False)
    cols = ["precision", "recall", "f1", "fpr"]
    summary = res.groupby(["split", "model"])[cols].agg(["mean", "std"]).round(4)
    summary.to_csv("reports/results_summary.csv")
    pd.set_option("display.width", 200)
    print(summary.to_string())

    # Test predictions (seed 42) for error analysis
    out = test[["email_id", "attack_category", "attack_variant", "position", "label"]].copy()
    for name, pred in preds42.items():
        out[name] = pred
    out.to_csv("reports/test_predictions_seed42.csv", index=False)

    # Light model for the Streamlit app (no torch needed)
    Path("models").mkdir(exist_ok=True)
    app_model = build_tfidf_svm(42).fit(core_train["text"], y_train)
    joblib.dump(app_model, "models/tfidf_svm.joblib")
    print("saved models/tfidf_svm.joblib")
