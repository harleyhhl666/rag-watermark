# experiment/detect_comparison.py
"""
Detect comparison experiment for RAG + KGW pipeline with parallelization.

- Uses a random 100-sample subset of rag_dataset_1k.json
- Generates baseline and watermarked text (RAG mode)
- Computes baseline z-score, document-conditioned z-score
- Records results in CSV and plots z-score & accuracy & recall
- Top-3 retrieval recall included
"""

import json
import os
import torch
import random
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from rag.retrieve import Retriever
from rag.prompt import build_prompt
from watermark_method.simple_kgw import SimpleKGW, SimpleKGWConfig
from rag.detect_document_conditioned import detect_document_conditioned

# ------------------------------
# Config
# ------------------------------
DATA_PATH = "data/rag_dataset_1k.json"
TOP_K = 3
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CSV_FILE = os.path.join(RESULTS_DIR, "detect_comparison_100.csv")
Z_HIST_FILE = os.path.join(RESULTS_DIR, "zscore_distribution_100.png")
ACC_FILE = os.path.join(RESULTS_DIR, "detection_accuracy_100.png")
RECALL_FILE = os.path.join(RESULTS_DIR, "recall_top3_100.png")

# ------------------------------
# Initialize retriever, KGW, and LLM
# ------------------------------
print("[INFO] Initializing retriever and KGW model...")
retriever = Retriever()
model_name = "Qwen/Qwen2.5-7B-Instruct"
from transformers import AutoTokenizer, AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name, device_map="auto", torch_dtype="auto", trust_remote_code=True
)

kgw_config = SimpleKGWConfig(device="cuda")
kgw = SimpleKGW(model, tokenizer, config=kgw_config)

device = model.device

# ------------------------------
# Load dataset and take random 100 samples
# ------------------------------
with open(DATA_PATH, "r", encoding="utf-8") as f:
    full_dataset = json.load(f)

dataset = random.sample(full_dataset, 100)
print(f"[INFO] Loaded {len(dataset)} random samples from {DATA_PATH}")

# ------------------------------
# Worker function per sample
# ------------------------------
def process_sample(entry):
    question = entry["question"]
    docs, top1_key = retriever.retrieve(question, top_k=TOP_K)
    top1_doc_text = " ".join(docs[0]) if isinstance(docs[0], list) else str(docs[0])

    prompt = build_prompt(question, docs)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        baseline_outputs = model.generate(**inputs, max_new_tokens=256)
    baseline_text = tokenizer.decode(baseline_outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

    watermarked_text = kgw.generate_with_watermark(prompt, key=top1_key)

    baseline_z = kgw.detect(baseline_text, key=top1_key)["score"]
    watermarked_z = kgw.detect(watermarked_text, key=top1_key)["score"]
    doc_cond_result = detect_document_conditioned(watermarked_text, retriever, kgw, top_k=TOP_K)
    doc_cond_z = doc_cond_result["max_z_score"]

    baseline_correct = kgw.detect(baseline_text, key=top1_key)["is_watermarked"]
    watermarked_correct = kgw.detect(watermarked_text, key=top1_key)["is_watermarked"]
    doc_cond_correct = doc_cond_result["is_watermarked"]

    retrieved_texts = [" ".join(d) if isinstance(d, list) else str(d) for d in docs]
    recall = 1 if top1_doc_text in retrieved_texts else 0

    return {
        "id": entry["id"],
        "question": question,
        "baseline_text": baseline_text,
        "watermarked_text": watermarked_text,
        "baseline_z": baseline_z,
        "watermarked_z": watermarked_z,
        "doc_cond_z": doc_cond_z,
        "baseline_correct": baseline_correct,
        "watermarked_correct": watermarked_correct,
        "doc_cond_correct": doc_cond_correct,
        "topk_recall": recall
    }

# ------------------------------
# Run experiment with ThreadPool
# ------------------------------
results = []
max_workers = 4
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = [executor.submit(process_sample, entry) for entry in dataset]
    for f in tqdm(as_completed(futures), total=len(futures), desc="Processing dataset"):
        results.append(f.result())

# ------------------------------
# Save CSV
# ------------------------------
df = pd.DataFrame(results)
df.to_csv(CSV_FILE, index=False)
print(f"[INFO] CSV results saved to {CSV_FILE}")

# ------------------------------
# Z-score histogram
# ------------------------------
plt.figure(figsize=(8, 5))
plt.hist(df["baseline_z"], bins=30, alpha=0.5, label="Baseline z-score")
plt.hist(df["watermarked_z"], bins=30, alpha=0.5, label="Watermarked z-score")
plt.hist(df["doc_cond_z"], bins=30, alpha=0.5, label="Document-conditioned z-score")
plt.xlabel("z-score")
plt.ylabel("Frequency")
plt.title("Z-score distribution comparison")
plt.legend()
plt.savefig(Z_HIST_FILE)
plt.close()
print(f"[INFO] Z-score distribution plot saved to {Z_HIST_FILE}")

# ------------------------------
# Detection accuracy plot
# ------------------------------
accuracy_df = pd.DataFrame({
    "Method": ["Baseline", "Watermarked", "Document-conditioned"],
    "Accuracy": [
        df["baseline_correct"].mean(),
        df["watermarked_correct"].mean(),
        df["doc_cond_correct"].mean()
    ]
})

plt.figure(figsize=(6, 5))
plt.bar(accuracy_df["Method"], accuracy_df["Accuracy"], color=["gray", "blue", "green"])
plt.ylabel("Detection Accuracy")
plt.title("Detection Accuracy Comparison")
plt.ylim(0, 1)
plt.savefig(ACC_FILE)
plt.close()
print(f"[INFO] Detection accuracy plot saved to {ACC_FILE}")

# ------------------------------
# Top-k recall plot
# ------------------------------
plt.figure(figsize=(6, 5))
plt.bar(["Top-3 Recall"], [df["topk_recall"].mean()], color="orange")
plt.ylim(0, 1)
plt.ylabel("Recall")
plt.title("Top-3 Watermark Document Recall")
plt.savefig(RECALL_FILE)
plt.close()
print(f"[INFO] Top-3 recall plot saved to {RECALL_FILE}")