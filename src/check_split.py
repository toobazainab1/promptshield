from dataset import build_split, grouped_validation_split

train_df = build_split("train")
core, val = grouped_validation_split(train_df)

print("core_train:", len(core), core.label.value_counts().to_dict())
print("val:", len(val), val.label.value_counts().to_dict())
print("emails shared:", set(core.email_id) & set(val.email_id))
print("categories shared:",
      (set(core.attack_category) & set(val.attack_category)) - {"none"})
print("val categories:", sorted(set(val.attack_category) - {"none"}))