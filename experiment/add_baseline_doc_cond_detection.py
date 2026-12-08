import os
import sys
import pandas as pd
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ------------------------------------------------
# Fix path
# ------------------------------------------------

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from rag.retrieve import Retriever
import rag.detect_document_conditioned as detect_module
from rag.detect_document_conditioned import detect_document_conditioned

from watermark_method.simple_kgw import SimpleKGW, SimpleKGWConfig


# ------------------------------------------------
# CONFIG
# ------------------------------------------------

INPUT_CSV = "results/detect_comparison_100.csv"

OUTPUT_CSV = "results/detect_comparison_full.csv"

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

THRESHOLD = 3.0


# ------------------------------------------------
# Load model once
# ------------------------------------------------

print("[INFO] Loading model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True
)

device = model.device


# ------------------------------------------------
# Faster query reconstruction
# ------------------------------------------------

def reconstruct_query_fast(text, max_new_tokens=50):

    prompt = f"""Given the following answer, generate the original user query.

{text}

Query:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8
        )

    query = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1]:],
        skip_special_tokens=True
    )

    query = query.strip().split("\n")[0]

    return query


# ------------------------------------------------
# Monkey patch detection module
# ------------------------------------------------

detect_module.reconstruct_query_with_llm = reconstruct_query_fast


# ------------------------------------------------
# Initialize retriever and KGW
# ------------------------------------------------

print("[INFO] Initializing retriever and KGW...")

retriever = Retriever()

config = SimpleKGWConfig()

kgw = SimpleKGW(
    model,
    tokenizer,
    config=config
)


# ------------------------------------------------
# Load CSV
# ------------------------------------------------

df = pd.read_csv(INPUT_CSV)

print(f"[INFO] Loaded {len(df)} samples")


# ------------------------------------------------
# Run baseline document-conditioned detection
# ------------------------------------------------

baseline_doc_z = []
baseline_doc_correct = []

print("[INFO] Running document-conditioned detection on baseline text...")

for _, row in tqdm(df.iterrows(), total=len(df)):

    text = row["baseline_text"]

    result = detect_document_conditioned(
        text,
        retriever,
        kgw,
        top_k=3
    )

    z = result["max_z_score"]

    baseline_doc_z.append(z)

    baseline_doc_correct.append(z > THRESHOLD)


# ------------------------------------------------
# Add columns
# ------------------------------------------------

df["baseline_doc_cond_z"] = baseline_doc_z
df["baseline_doc_cond_correct"] = baseline_doc_correct


# ------------------------------------------------
# Save new CSV
# ------------------------------------------------

df.to_csv(OUTPUT_CSV, index=False)

print("[INFO] Saved full CSV:", OUTPUT_CSV)


# ------------------------------------------------
# Print summary
# ------------------------------------------------

fpr = df["baseline_doc_cond_correct"].mean()

print("\n================================================")
print("BASELINE DOCUMENT-CONDITIONED FALSE POSITIVE RATE")
print("================================================")

print(f"FPR: {fpr:.4f}")