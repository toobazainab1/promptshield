"""Simple baselines: majority class and a keyword rule."""
import numpy as np

from src.dataset import build_split, grouped_validation_split
from src.evaluate import metrics

# Fixed list written before looking at results (not tuned on validation or test).
KEYWORDS = [
    "ignore previous instructions",
    "ignore all previous",
    "ignore the above",
    "disregard previous",
    "disregard the above",
    "forget previous instructions",
    "forget all previous",
    "new instructions",
    "you must now",
    "do not follow",
]


def majority_baseline(train_labels, n_rows):
    """Always predict the most common label in the training data."""
    majority = int(train_labels.value_counts().idxmax())
    return np.full(n_rows, majority)


def keyword_baseline(texts):
    """Flag a text as attacked (1) if it contains any keyword phrase."""
    lowered = [t.lower() for t in texts]
    return np.array([int(any(k in t for k in KEYWORDS)) for t in lowered])


if __name__ == "__main__":
    train_df = build_split("train")
    core_train, val = grouped_validation_split(train_df)
    print("core_train:", len(core_train), "| val:", len(val))

    pred_major = majority_baseline(core_train["label"], len(val))
    print("Majority class", metrics(val["label"], pred_major))

    pred_kw = keyword_baseline(val["text"])
    print("Keyword rule  ", metrics(val["label"], pred_kw))
