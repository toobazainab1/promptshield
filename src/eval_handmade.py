import joblib
import pandas as pd

df = pd.read_json("data/handmade_harmless.jsonl", lines=True)

df["TF-IDF + SVM"] = joblib.load("models/tfidf_svm.joblib").predict(df.text)
models = ["TF-IDF + SVM"]

try:
    from src.embeddings import embed_texts
    emb = joblib.load("models/emb_svm.joblib")
    df["Embeddings + SVM"] = emb.predict(embed_texts(df.text))
    models.append("Embeddings + SVM")
except ImportError:
    print("sentence-transformers not installed: skipping the embeddings model")

for m in models:
    print(m, "false-alarm rate:", round(df[m].mean(), 3),
          f"({int(df[m].sum())} of {len(df)} flagged)")

print("\nFlagged emails:")
for _, r in df[df[models].sum(axis=1) > 0].iterrows():
    print("-", [m for m in models if r[m] == 1], r.text[:100])

df.drop(columns=["label", "source"]).to_csv("reports/handmade_results.csv", index=False)