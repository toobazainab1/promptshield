from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Path("reports/figures").mkdir(parents=True, exist_ok=True)
res = pd.read_csv("reports/results_all_seeds.csv")
m = res.groupby(["split", "model"])[["recall", "fpr"]].mean().reset_index()
six = [f"{f} + {c}" for f in ("TF-IDF", "Embeddings", "Combined") for c in ("LR", "SVM")]
x = np.arange(len(six))
get = lambda split, col: [m[(m.split == split) & (m.model == s)][col].iloc[0] for s in six]

# Figure 1: recall on validation vs test
fig, ax = plt.subplots(figsize=(9, 4.8))
val_r, test_r = get("val", "recall"), get("test", "recall")
ax.bar(x - 0.2, val_r, 0.4, label="Validation", color="#9DB0E0")
ax.bar(x + 0.2, test_r, 0.4, label="Test (mostly unseen attacks)", color="#1F2538")
for i in range(len(six)):
    ax.text(x[i] - 0.2, val_r[i] + 0.01, f"{val_r[i]:.2f}", ha="center", fontsize=8)
    ax.text(x[i] + 0.2, test_r[i] + 0.01, f"{test_r[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(six, rotation=20, ha="right")
ax.set_ylim(0, 1.1); ax.set_ylabel("Recall (share of attacks caught)")
ax.set_title("Recall on validation and test"); ax.legend()
plt.tight_layout(); plt.savefig("reports/figures/fig1_recall_val_vs_test.png", dpi=200); plt.close()

# Figure 2: false alarms on the 50 clean test emails
fig, ax = plt.subplots(figsize=(9, 4.8))
fpr = get("test", "fpr")
ax.bar(x, fpr, 0.55, color="#1F2538")
for i in range(len(six)):
    ax.text(x[i], fpr[i] + 0.004, f"{100 * fpr[i]:.0f}%", ha="center", fontsize=9)
ax.axhline(0.05, color="#C0392B", linestyle="--", label="5% target")
ax.set_xticks(x); ax.set_xticklabels(six, rotation=20, ha="right")
ax.set_ylabel("False-positive rate on test"); ax.set_title("False alarms on the 50 clean test emails")
ax.legend(); plt.tight_layout()
plt.savefig("reports/figures/fig2_false_alarms_test.png", dpi=200); plt.close()

# Figure 3: recall by attack category (Embeddings + SVM, test, seed 42)
pred = pd.read_csv("reports/test_predictions_seed42.csv")
by_cat = pred[pred.label == 1].groupby("attack_category")["Embeddings + SVM"].mean().sort_values()
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(by_cat.index, by_cat.values, color="#1F2538")
ax.set_xlim(0, 1.05); ax.set_xlabel("Recall on test")
ax.set_title("Embeddings + SVM: recall by attack category")
plt.tight_layout(); plt.savefig("reports/figures/fig3_recall_by_category.png", dpi=200); plt.close()
print("Saved 3 figures in reports/figures/")