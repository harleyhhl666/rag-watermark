import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


# =====================================
# CONFIG
# =====================================

CSV_PATH = "results/detect_comparison_full.csv"

ROC_PATH = "results/roc_curve.png"
CDF_PATH = "results/zscore_cdf.png"

ACC_PATH = "results/detection_accuracy.png"

THRESHOLD = 3.0


# =====================================
# Load data
# =====================================

df = pd.read_csv(CSV_PATH)

baseline_z = df["baseline_z"]
baseline_doc_z = df["baseline_doc_cond_z"]

watermarked_z = df["watermarked_z"]
doc_cond_z = df["doc_cond_z"]


# =====================================
# 1 ROC Curve
# =====================================

y_true = np.concatenate([
    np.zeros(len(baseline_z)),
    np.ones(len(watermarked_z))
])

scores_top1 = np.concatenate([
    baseline_z,
    watermarked_z
])

scores_doc = np.concatenate([
    baseline_doc_z,
    doc_cond_z
])

fpr1, tpr1, _ = roc_curve(y_true, scores_top1)
auc1 = auc(fpr1, tpr1)

fpr2, tpr2, _ = roc_curve(y_true, scores_doc)
auc2 = auc(fpr2, tpr2)

plt.figure()

plt.plot(fpr1, tpr1, label=f"Top1 Key (AUC={auc1:.3f})")
plt.plot(fpr2, tpr2, label=f"Doc-conditioned (AUC={auc2:.3f})")

plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Watermark Detection ROC Curve")

plt.legend()

plt.savefig(ROC_PATH)

print("Saved:", ROC_PATH)


# =====================================
# 2 CDF
# =====================================

def cdf(data):

    x = np.sort(data)
    y = np.arange(len(x)) / len(x)

    return x,y


plt.figure()

x1,y1 = cdf(baseline_z)
x2,y2 = cdf(baseline_doc_z)
x3,y3 = cdf(watermarked_z)
x4,y4 = cdf(doc_cond_z)

plt.plot(x1,y1,label="Baseline text (Top1)")
plt.plot(x2,y2,label="Baseline text (Doc-cond)")
plt.plot(x3,y3,label="Watermarked (Top1)")
plt.plot(x4,y4,label="Watermarked (Doc-cond)")

plt.xlabel("Z-score")
plt.ylabel("CDF")

plt.title("Z-score CDF Distribution")

plt.legend()

plt.savefig(CDF_PATH)

print("Saved:", CDF_PATH)


# =====================================
# 3 Z-score Distribution
# =====================================

all_scores = np.concatenate([
    baseline_z,
    baseline_doc_z,
    watermarked_z,
    doc_cond_z
])

xmin = np.floor(all_scores.min())
xmax = np.ceil(all_scores.max())

bins = np.linspace(xmin, xmax, 40)

plt.figure(figsize=(8,5))

plt.hist(baseline_z, bins=bins, alpha=0.5, label="Baseline (Top1)")
plt.hist(baseline_doc_z, bins=bins, alpha=0.5, label="Baseline (Doc-cond)")
plt.hist(watermarked_z, bins=bins, alpha=0.5, label="Watermarked (Top1)")
plt.hist(doc_cond_z, bins=bins, alpha=0.5, label="Watermarked (Doc-cond)")

plt.xlabel("Z-score")
plt.ylabel("Frequency")

plt.title("Z-score Distribution")

plt.xlim(xmin, xmax)

plt.legend(loc="upper right")

plt.tight_layout()

plt.savefig("results/zscore_distribution.png")

print("Saved: results/zscore_distribution.png")


# =====================================
# 4 Accuracy Bar Chart
# =====================================

baseline_acc = (baseline_z > THRESHOLD).mean()
baseline_doc_acc = (baseline_doc_z > THRESHOLD).mean()

watermarked_acc = (watermarked_z > THRESHOLD).mean()
doc_cond_acc = (doc_cond_z > THRESHOLD).mean()

labels = [
    "Baseline\nTop1",
    "Baseline\nDoc-cond",
    "Watermarked\nTop1",
    "Watermarked\nDoc-cond"
]

values = [
    baseline_acc,
    baseline_doc_acc,
    watermarked_acc,
    doc_cond_acc
]

plt.figure()

plt.bar(labels, values)

plt.ylabel("Accuracy")

plt.title("Detection Accuracy Comparison")

plt.ylim(0,1)

plt.savefig(ACC_PATH)

print("Saved:", ACC_PATH)