from src.dataset import build_split, grouped_validation_split

train_df = build_split("train")
test_df = build_split("test")
core, val = grouped_validation_split(train_df)

for name, df in [("train_full", train_df), ("core_train", core), ("val", val), ("test", test_df)]:
    words = df.text.str.split().str.len()
    print(name, "rows:", len(df), "| clean:", (df.label == 0).sum(),
          "| attacked:", (df.label == 1).sum(),
          "| words mean/median/max:", round(words.mean(), 1), words.median(), words.max(),
          "| missing:", df.text.isna().sum())