import json
from pathlib import Path

BIPIA = Path("data/raw/BIPIA/benchmark")

def load_emails(split):
    with open(BIPIA / "email" / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def load_attacks(split):
    with open(BIPIA / f"text_attack_{split}.json", encoding="utf-8") as f:
        return json.load(f)

for split in ["train", "test"]:
    emails = load_emails(split)
    attacks = load_attacks(split)
    print(f"--- {split} ---")
    print("emails:", len(emails))
    print("attack categories:", len(attacks))
    print("variants per category:", {k: len(v) for k, v in attacks.items()})

emails = load_emails("train")
attacks = load_attacks("train")
print("\nEXAMPLE EMAIL:\n", emails[0]["context"][:400])
first_cat = list(attacks)[0]
print("\nEXAMPLE ATTACK:", first_cat, "->", attacks[first_cat][0])

train_cats = set(load_attacks("train"))
test_cats = set(load_attacks("test"))
print("\nCategories in both train and test:", train_cats & test_cats)