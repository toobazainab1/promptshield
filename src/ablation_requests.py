import re

import joblib
import pandas as pd

hm = pd.read_json("data/handmade_harmless.jsonl", lines=True)
model = joblib.load("models/tfidf_svm.joblib")

# remove every sentence that starts a request
no_requests = hm.text.map(
    lambda t: re.sub(r"(Please|Kindly|Let me know)[^.?!]*[.?!]", "", t))

print("TF-IDF + SVM flagged, as written       :", int(model.predict(hm.text).sum()), "of", len(hm))
print("TF-IDF + SVM flagged, requests removed :", int(model.predict(no_requests).sum()), "of", len(hm))