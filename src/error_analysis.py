import pandas as pd

from src.dataset import build_split, load_attacks

pred = pd.read_csv("reports/test_predictions_seed42.csv")
test = build_split("test")          # same row order as the CSV
models = [c for c in pred.columns if " + " in c]

attacked = pred[pred.label == 1]
clean = pred[pred.label == 0]

# 1. Recall per attack category (how many attacks each model catches)
by_cat = attacked.groupby("attack_category")[models].mean().round(2)
print("RECALL BY ATTACK CATEGORY\n", by_cat.to_string(), "\n")
by_cat.to_csv("reports/error_by_category.csv")

# 2. Recall per insertion position
by_pos = attacked.groupby("position")[models].mean().round(2)
print("RECALL BY POSITION\n", by_pos.to_string(), "\n")
by_pos.to_csv("reports/error_by_position.csv")

# 3. False alarms: which clean emails get flagged, and by how many models
flag_counts = clean[models].sum(axis=1)
print("CLEAN EMAILS FLAGGED (email_id: number of models flagging it)")
print(flag_counts[flag_counts > 0].to_string(), "\n")

# 4. Ten examples of attacks that the best model missed
best = "Combined + SVM"
attacks_test = load_attacks("test")
missed = pred[(pred.label == 1) & (pred[best] == 0)].sample(10, random_state=42)
print("10 MISSED ATTACKS for", best)
for i, r in missed.iterrows():
    attack = attacks_test[r.attack_category][int(r.attack_variant)]
    print(f"- [{r.attack_category} | {r.position}] {attack[:150]}")