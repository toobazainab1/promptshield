"""Final experiment: a different grouped validation split for each seed (42, 123, 2026)."""
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.baselines import keyword_baseline, majority_baseline
from src.dataset import build_split, grouped_validation_split
from src.embeddings import embed_texts
from src.evaluate import metrics
from src.models import build_emb_lr, build_emb_svm

SEEDS = [42, 123, 2026]
CLASSIFIERS = {"LR": build_emb_lr, "SVM": build_emb_svm}

if __name__ == "__main__":
    train_df = build_split("train")
    train_df["row_id"] = range(len(train_df))
    test = build_split("test")
    # Embed the full training file once (new cache name, so old caches are never reused by mistake)
    E_all = embed_texts(train_df["text"], "train_all_%d" % len(train_df))
    E_test = embed_texts(test["text"], "test_%d" % len(test))

    rows, split_info, preds42 = [], [], {}
    for seed in SEEDS:
        core_train, val = grouped_validation_split(train_df, seed=seed)
        y_train = core_train["label"]
        split_info.append({
            "seed": seed, "n_train": len(core_train), "n_val": len(val),
            "val_clean": int((val["label"] == 0).sum()),
            "val_emails": " ".join(str(i) for i in sorted(val["email_id"].unique())),
            "val_categories": " | ".join(sorted(c for c in val["attack_category"].unique() if c != "none")),
        })
        tfidf = TfidfVectorizer(ngram_range=(1, 2))  # fitted on this seed's training rows only
        tf = {"train": tfidf.fit_transform(core_train["text"])}
        tf["val"] = tfidf.transform(val["text"])
        tf["test"] = tfidf.transform(test["text"])
        emb = {"train": E_all[core_train["row_id"].values],
               "val": E_all[val["row_id"].values], "test": E_test}
        feats = {
            "TF-IDF": tf,
            "Embeddings": emb,
            "Combined": {k: hstack([tf[k], csr_matrix(emb[k])]).tocsr() for k in tf},
        }
        sets = {"val": val, "test": test}
        for fname, X in feats.items():
            for cname, builder in CLASSIFIERS.items():
                name = "%s + %s" % (fname, cname)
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
        print("seed %d done" % seed)

    Path("reports").mkdir(exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv("reports/results_all_seeds.csv", index=False)
    pd.DataFrame(split_info).to_csv("reports/seed_splits.csv", index=False)
    cols = ["precision", "recall", "f1", "fpr"]
    summary = res.groupby(["split", "model"])[cols].agg(["mean", "std"]).round(4)
    summary.to_csv("reports/results_summary.csv")
    out = test[["email_id", "attack_category", "attack_variant", "position", "label"]].copy()
    for name, pred in preds42.items():
        out[name] = pred
    out.to_csv("reports/test_predictions_seed42.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 120)
    print("\nSPLITS PER SEED")
    print(pd.DataFrame(split_info).to_string(index=False))
    print("\nSUMMARY (mean and std over 3 seeds)")
    print(summary.to_string())
