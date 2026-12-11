import re

import joblib
import numpy as np
import pandas as pd

from src.dataset import build_split

m = joblib.load("models/tfidf_svm.joblib")
vec, clf = m.named_steps["tfidf"], m.named_steps["clf"]
hm = pd.read_json("data/handmade_harmless.jsonl", lines=True)
clean_test = build_split("test").query("label == 0").text

names = np.array(vec.get_feature_names_out())
order = np.argsort(clf.coef_[0])
print("Most 'clean' words :", list(names[order[:12]]))
print("Most 'attack' words:", list(names[order[-12:][::-1]]))

vocab = set(vec.vocabulary_)
unseen = lambda texts: np.mean([np.mean([w not in vocab for w in re.findall(r"\b\w\w+\b", t.lower())]) for t in texts])
print("Unseen-word share, handmade:", round(unseen(hm.text), 2),
      "| real clean test:", round(unseen(clean_test), 2))

short = clean_test.map(lambda t: " ".join(t.split()[:27]))
print("False alarms, real clean test full:", m.predict(list(clean_test)).mean(),
      "| cut to 27 words:", m.predict(list(short)).mean())