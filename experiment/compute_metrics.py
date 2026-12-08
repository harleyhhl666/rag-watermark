import pandas as pd
import numpy as np

CSV_PATH = "results/detect_comparison_full.csv"


def print_z_stats(name, data):
    print(f"\n{name}")
    print(f"  mean: {data.mean():.4f}")
    print(f"  std : {data.std():.4f}")


def main():

    df = pd.read_csv(CSV_PATH)

    print("=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)

    n = len(df)
    print(f"Number of samples: {n}")

    print("\n" + "=" * 60)
    print("DETECTION METRICS")
    print("=" * 60)

    # ----------------------------------
    # False positive rates
    # ----------------------------------

    fpr_top1 = df["baseline_correct"].mean()
    fpr_doc = df["baseline_doc_cond_correct"].mean()

    # ----------------------------------
    # True positive rates
    # ----------------------------------

    tpr_top1 = df["watermarked_correct"].mean()
    tpr_doc = df["doc_cond_correct"].mean()

    print(f"False Positive Rate (Top1 detection): {fpr_top1:.4f}")
    print(f"False Positive Rate (Doc-conditioned): {fpr_doc:.4f}")

    print()

    print(f"True Positive Rate (Top1 detection): {tpr_top1:.4f}")
    print(f"True Positive Rate (Doc-conditioned): {tpr_doc:.4f}")

    print("\nImprovement from document-conditioned detection:")
    print(f"{(tpr_doc - tpr_top1):.4f}")

    print("\n" + "=" * 60)
    print("Z-SCORE STATISTICS")
    print("=" * 60)

    print_z_stats("Baseline z-score (Top1)", df["baseline_z"])
    print_z_stats("Baseline z-score (Doc-conditioned)", df["baseline_doc_cond_z"])

    print_z_stats("Watermarked z-score (Top1)", df["watermarked_z"])
    print_z_stats("Watermarked z-score (Doc-conditioned)", df["doc_cond_z"])

    print("\n" + "=" * 60)
    print("Z-SCORE SEPARATION")
    print("=" * 60)

    separation_top1 = df["watermarked_z"].mean() - df["baseline_z"].mean()
    separation_doc = df["doc_cond_z"].mean() - df["baseline_doc_cond_z"].mean()

    print(f"Mean separation (Top1 detection): {separation_top1:.4f}")
    print(f"Mean separation (Doc-conditioned detection): {separation_doc:.4f}")

    print("\n" + "=" * 60)
    print("RAG RETRIEVAL METRIC")
    print("=" * 60)

    recall = df["topk_recall"].mean()
    print(f"Top-3 retrieval recall: {recall:.4f}")

    print("\n" + "=" * 60)
    print("SUMMARY (paper-ready)")
    print("=" * 60)

    print(
        f"At a false positive rate of {fpr_doc:.2%}, "
        f"document-conditioned detection achieves a true positive rate of {tpr_doc:.2%}, "
        f"compared to {tpr_top1:.2%} for standard top1-key detection."
    )


if __name__ == "__main__":
    main()