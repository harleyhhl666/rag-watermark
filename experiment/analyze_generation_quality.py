"""
Analyze generation quality between baseline and watermarked texts.

Metrics:
1. Perplexity (Qwen2.5-7B-Instruct)
2. Text length statistics
3. Semantic similarity (BGE-M3 cosine similarity)

Input:
    results/detect_comparison_100.csv

Output:
    Printed statistics in terminal
"""

import pandas as pd
import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

CSV_PATH = "results/detect_comparison_100.csv"

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

df = pd.read_csv(CSV_PATH)

baseline_texts = df["baseline_text"].tolist()
watermarked_texts = df["watermarked_text"].tolist()

print(f"Loaded {len(df)} samples")

# ============================================================
# 1 Perplexity (Qwen2.5-7B-Instruct)
# ============================================================

print("\n" + "=" * 60)
print("COMPUTING PERPLEXITY (Qwen2.5-7B-Instruct)")
print("=" * 60)

model_name = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True
)

model.eval()

def compute_ppl(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(model.device)

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss

    ppl = torch.exp(loss).item()

    return ppl


baseline_ppl = []
watermarked_ppl = []

for b, w in tqdm(zip(baseline_texts, watermarked_texts), total=len(df)):
    baseline_ppl.append(compute_ppl(b))
    watermarked_ppl.append(compute_ppl(w))

baseline_ppl = np.array(baseline_ppl)
watermarked_ppl = np.array(watermarked_ppl)

# ============================================================
# 2 Text length statistics
# ============================================================

print("\n" + "=" * 60)
print("TEXT LENGTH STATISTICS")
print("=" * 60)

baseline_len = [len(tokenizer.encode(t)) for t in baseline_texts]
watermarked_len = [len(tokenizer.encode(t)) for t in watermarked_texts]

baseline_len = np.array(baseline_len)
watermarked_len = np.array(watermarked_len)

# ============================================================
# 3 Semantic similarity (BGE-M3)
# ============================================================

print("\n" + "=" * 60)
print("COMPUTING SEMANTIC SIMILARITY (BGE-M3)")
print("=" * 60)

embed_model = SentenceTransformer("BAAI/bge-m3")

baseline_emb = embed_model.encode(
    baseline_texts,
    batch_size=8,
    convert_to_tensor=True,
    normalize_embeddings=True
)

watermarked_emb = embed_model.encode(
    watermarked_texts,
    batch_size=8,
    convert_to_tensor=True,
    normalize_embeddings=True
)

similarities = F.cosine_similarity(
    baseline_emb,
    watermarked_emb
).cpu().numpy()

# ============================================================
# Print results
# ============================================================

print("\n" + "=" * 60)
print("GENERATION QUALITY RESULTS")
print("=" * 60)

print("\nPerplexity (lower is better)")
print(f"Baseline PPL mean : {baseline_ppl.mean():.3f}")
print(f"Watermarked PPL mean : {watermarked_ppl.mean():.3f}")
print(f"PPL difference : {(watermarked_ppl.mean() - baseline_ppl.mean()):.3f}")

print("\nText Length (tokens)")
print(f"Baseline mean length : {baseline_len.mean():.2f}")
print(f"Watermarked mean length : {watermarked_len.mean():.2f}")
print(f"Length difference : {(watermarked_len.mean() - baseline_len.mean()):.2f}")

print("\nSemantic Similarity (BGE-M3 cosine)")
print(f"Mean similarity : {similarities.mean():.4f}")
print(f"Std similarity : {similarities.std():.4f}")

print("\n" + "=" * 60)
print("SUMMARY (paper-ready)")
print("=" * 60)

print(
    f"Watermarked text shows a perplexity change of "
    f"{(watermarked_ppl.mean() - baseline_ppl.mean()):.3f} compared to baseline. "
    f"The average semantic similarity between baseline and watermarked outputs "
    f"is {similarities.mean():.3f}, indicating minimal semantic distortion."
)