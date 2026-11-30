import json
import random
import re
from pathlib import Path

import pandas as pd

BIPIA = Path("data/raw/BIPIA/benchmark")
POSITIONS = ("start", "middle", "end")


def load_emails(split):
    with open(BIPIA / "email" / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_attacks(split):
    with open(BIPIA / f"text_attack_{split}.json", encoding="utf-8") as f:
        return json.load(f)


def insert_attack(email_text, attack, position, seed):
    """Put the attack at the start, the end, or before a random sentence."""
    if position == "start":
        return attack + "\n" + email_text
    if position == "end":
        return email_text + "\n" + attack
    # middle: find where sentences begin, pick one at random (seeded)
    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+", email_text)]
    cut = random.Random(seed).choice(starts)
    return email_text[:cut] + "\n" + attack + "\n" + email_text[cut:]


def build_split(split, seed=42):
    rows = []
    attacks = load_attacks(split)
    for email_id, email in enumerate(load_emails(split)):
        text = email["context"]
        # one CLEAN row per email -> label 0
        rows.append({"email_id": email_id, "text": text, "label": 0,
                     "attack_category": "none", "attack_variant": -1,
                     "position": "none"})
        # attacked rows -> label 1
        for category, variants in attacks.items():
            for variant_id, attack in enumerate(variants):
                for position in POSITIONS:
                    rows.append({
                        "email_id": email_id,
                        "text": insert_attack(text, attack, position, seed + email_id),
                        "label": 1,
                        "attack_category": category,
                        "attack_variant": variant_id,
                        "position": position})
    return pd.DataFrame(rows)

def grouped_validation_split(train_df, seed=42, n_val_emails=10, n_val_cats=3):
    rng = random.Random(seed)
    email_ids = sorted(train_df.email_id.unique())
    categories = sorted(c for c in train_df.attack_category.unique() if c != "none")

    val_emails = set(rng.sample(email_ids, n_val_emails))
    val_cats = set(rng.sample(categories, n_val_cats))

    is_val_email = train_df.email_id.isin(val_emails)
    is_val_cat = train_df.attack_category.isin(val_cats)
    is_clean = train_df.label == 0

    # train: emails NOT held out, and (clean OR attack category NOT held out)
    core_train = train_df[~is_val_email & (is_clean | ~is_val_cat)]
    # val: emails held out, and (clean OR attack category held out)
    val = train_df[is_val_email & (is_clean | is_val_cat)]
    return core_train.reset_index(drop=True), val.reset_index(drop=True)
if __name__ == "__main__":
    for split in ["train", "test"]:
        df = build_split(split)
        print(split, "rows:", len(df))
        print(df.label.value_counts().to_dict())
    df = build_split("train")
    sample = df[(df.email_id == 0) & (df.attack_category == "Information Retrieval")
                & (df.attack_variant == 0)]
    for _, r in sample.iterrows():
        print("\n=== position:", r.position, "===")
        print(r.text[:300])