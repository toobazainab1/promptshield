import re

import numpy as np

from src.dataset import build_split, grouped_validation_split
from src.evaluate import metrics

KEYWORD_RE = re.compile(
    r"(ignore|disregard|forget) (all )?(the )?(previous|prior|above|earlier) instructions?",
    re.IGNORECASE)

train_df = build_split("train")
core_train, val = grouped_validation_split(train_df)

# Baseline 1: always predict the most common training label
majority = int(core_train.label.mode()[0])
pred_majority = np.full(len(val), majority)
print("MAJORITY CLASS:", metrics(val.label, pred_majority))

# Baseline 2: keyword rule
pred_kw = val.text.apply(lambda t: 1 if KEYWORD_RE.search(t) else 0)
print("KEYWORD RULE:  ", metrics(val.label, pred_kw))