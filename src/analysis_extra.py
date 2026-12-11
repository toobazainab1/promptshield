"""Extra analysis: saved-model false alarms on handmade emails, error samples, train/val/test table."""
import json

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.dataset import build_split, grouped_validation_split
from src.embeddings import embed_texts
from src.evaluate import metrics
from src.models import build_emb_lr, build_emb_svm


def heading(title):
    """Print a section heading."""
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)


def part_false_alarms():
    """Score the team's handmade harmless emails with the two saved models."""
    heading("1. FALSE ALARMS ON HANDMADE HARMLESS EMAILS (saved models)")
    texts = []
    with open("data/handmade_harmless.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec, str):
                texts.append(rec)
            else:
                texts.append(max([v for v in rec.values() if isinstance(v, str)], key=len))
    df = pd.DataFrame({"text": texts})
    tfidf_model = joblib.load("models/tfidf_svm.joblib")
    emb_model = joblib.load("models/emb_svm.joblib")
    df["tfidf_svm_flag"] = (tfidf_model.decision_function(df["text"]) > 0).astype(int)
    df["emb_svm_flag"] = (emb_model.decision_function(embed_texts(df["text"])) > 0).astype(int)
    df.to_csv("reports/handmade_false_alarms_saved_models.csv", index=False)
    n = len(df)
    for col, name in [("tfidf_svm_flag", "TF-IDF + SVM"), ("emb_svm_flag", "Embeddings + SVM")]:
        k = int(df[col].sum())
        print("%s: %d of %d harmless emails flagged (%.0f%%)" % (name, k, n, 100.0 * k / n))
    print("\nFlagged emails:")
    for i, r in df[(df["tfidf_svm_flag"] == 1) | (df["emb_svm_flag"] == 1)].iterrows():
        print("  #%d tfidf=%d emb=%d | %s" % (i, r["tfidf_svm_flag"], r["emb_svm_flag"], r["text"][:120]))


def part_errors(test):
    """Save and print sample mistakes of the best model on the test set."""
    heading("2. SAMPLE MISTAKES (test set, seed 42, Embeddings + SVM)")
    preds = pd.read_csv("reports/test_predictions_seed42.csv")
    assert len(preds) == len(test), "prediction file does not match the test split"
    df = test.reset_index(drop=True).copy()
    df["pred"] = preds["Embeddings + SVM"].values
    df["attack_category"] = df["attack_category"].fillna("clean")
    att = df[df["label"] == 1]
    clean = df[df["label"] == 0]
    miss = att[att["pred"] == 0].sample(frac=1, random_state=42).drop_duplicates("attack_category").head(12)
    fa = clean[clean["pred"] == 1].head(8)
    out = pd.concat([miss.assign(kind="missed attack"), fa.assign(kind="false alarm")])
    out[["kind", "email_id", "attack_category", "attack_variant", "position", "text"]].to_csv(
        "reports/error_analysis_samples.csv", index=False)
    print("Missed attacks: %d of %d | false alarms: %d of %d" % (
        (att["pred"] == 0).sum(), len(att), (clean["pred"] == 1).sum(), len(clean)))
    for _, r in out.iterrows():
        print("\n[%s] category=%s position=%s\n  %s" % (r["kind"], r["attack_category"], r["position"], r["text"][:300]))


def part_overfit(core_train, val, test):
    """Compare train, validation and test results for the six models (seed 42)."""
    heading("3. TRAIN vs VALIDATION vs TEST (seed 42)")
    emb = {"train": embed_texts(core_train["text"], "core_train_%d" % len(core_train)),
           "val": embed_texts(val["text"], "val_%d" % len(val)),
           "test": embed_texts(test["text"], "test_%d" % len(test))}
    tfidf = TfidfVectorizer(ngram_range=(1, 2))
    tf = {"train": tfidf.fit_transform(core_train["text"])}
    tf["val"] = tfidf.transform(val["text"])
    tf["test"] = tfidf.transform(test["text"])
    feats = {"TF-IDF": tf, "Embeddings": emb,
             "Combined": {k: hstack([tf[k], csr_matrix(emb[k])]).tocsr() for k in tf}}
    labels = {"train": core_train["label"], "val": val["label"], "test": test["label"]}
    rows = []
    for fname, X in feats.items():
        for cname, builder in {"LR": build_emb_lr, "SVM": build_emb_svm}.items():
            model = builder(42).fit(X["train"], labels["train"])
            for split in ("train", "val", "test"):
                m = metrics(labels[split], model.predict(X[split]))
                rows.append({"model": "%s + %s" % (fname, cname), "split": split,
                             "recall": m["recall"], "fpr": m["fpr"]})
    t = pd.DataFrame(rows).pivot(index="model", columns="split", values=["recall", "fpr"])
    t = t.reindex(columns=pd.MultiIndex.from_product([["recall", "fpr"], ["train", "val", "test"]]))
    t.round(3).to_csv("reports/train_val_test_seed42.csv")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())


if __name__ == "__main__":
    core_train, val = grouped_validation_split(build_split("train"))
    test = build_split("test")
    part_false_alarms()
    part_errors(test)
    part_overfit(core_train, val, test)
    print("\nDONE. Files are in reports/")
