"""Simple baselines: majority class and a keyword rule (keyword regex by Tooba)."""
import re

import numpy as np

from src.dataset import build_split, grouped_validation_split
from src.evaluate import metrics

KEYWORD_RE = re.compile(
    r"(ignore|disregard|forget) (all )?(the )?(previous|prior|above|earlier) instructions?",
    re.IGNORECASE)


def majority_baseline(train_labels, n_rows):
    """Always predict the most common label in the training data."""
    majority = int(train_labels.mode()[0])
    return np.full(n_rows, majority)


def keyword_baseline(texts):
    """Flag a text as attacked (1) if it matches the keyword regex."""
    return np.array([1 if KEYWORD_RE.search(t) else 0 for t in texts])


if __name__ == "__main__":
    train_df = build_split("train")
    core_train, val = grouped_validation_split(train_df)
    print("core_train:", len(core_train), "| val:", len(val))
    print("MAJORITY CLASS:", metrics(val["label"], majority_baseline(core_train["label"], len(val))))
    print("KEYWORD RULE:  ", metrics(val["label"], keyword_baseline(val["text"])))
    print(val[val["label"] == 1]["attack_category"].value_counts())
