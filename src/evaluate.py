from sklearn.metrics import confusion_matrix


def metrics(y_true, y_pred):
    """Label 1 (attack) is the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "fpr": round(float(fpr), 4),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}