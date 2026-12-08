import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ------------------------------------------------
# Fix import path
# ------------------------------------------------

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from rag.retrieve import Retriever
import rag.detect_document_conditioned as detect_module
from rag.detect_document_conditioned import detect_document_conditioned
from watermark_method.simple_kgw import SimpleKGW, SimpleKGWConfig


# ------------------------------------------------
# CONFIG
# ------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

INPUT_CSV = "results/detect_comparison_100.csv"

OUTPUT_CSV = "results/paraphrase_attack.csv"
OUTPUT_METRIC = "results/paraphrase_attack_metrics.csv"
OUTPUT_FIG = "results/paraphrase_zscore_distribution.png"

THRESHOLD = 3.0


# ------------------------------------------------
# Load model ONCE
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
# Override query reconstruction
# ------------------------------------------------

def reconstruct_query_fast(text, max_new_tokens=50):

    prompt = f"""Given the following answer, generate the original query.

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
# Monkey patch
# ------------------------------------------------

detect_module.reconstruct_query_with_llm = reconstruct_query_fast


# ------------------------------------------------
# Initialize retriever + KGW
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
# Paraphrase functions
# ------------------------------------------------

def llm_paraphrase(text):

    prompt = f"""Rewrite the following text while preserving its meaning.

{text}

Rewritten text:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.8,
            top_p=0.9
        )

    result = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1]:],
        skip_special_tokens=True
    )

    return result.strip()


def back_translation(text):

    prompt = f"""Translate the following text to Chinese and then translate it back to English.

{text}

Final English text:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7
        )

    result = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1]:],
        skip_special_tokens=True
    )

    return result.strip()


# ------------------------------------------------
# Load CSV
# ------------------------------------------------

df = pd.read_csv(INPUT_CSV)

print(f"[INFO] Loaded {len(df)} samples")


# ------------------------------------------------
# Run attacks
# ------------------------------------------------

results = []

print("[INFO] Running paraphrase attacks...")

for _, row in tqdm(df.iterrows(), total=len(df)):

    text = row["watermarked_text"]

    original_z = row["doc_cond_z"]

    # --------------------------
    # LLM paraphrase
    # --------------------------

    llm_text = llm_paraphrase(text)

    llm_result = detect_document_conditioned(
        llm_text,
        retriever,
        kgw,
        top_k=3
    )

    llm_z = llm_result["max_z_score"]

    # --------------------------
    # Back translation
    # --------------------------

    bt_text = back_translation(text)

    bt_result = detect_document_conditioned(
        bt_text,
        retriever,
        kgw,
        top_k=3
    )

    bt_z = bt_result["max_z_score"]

    results.append({

        "id": row["id"],

        "original_z": original_z,

        "llm_paraphrase_z": llm_z,

        "back_translation_z": bt_z

    })


attack_df = pd.DataFrame(results)

attack_df.to_csv(OUTPUT_CSV, index=False)

print("[INFO] Saved:", OUTPUT_CSV)


# ------------------------------------------------
# Compute metrics
# ------------------------------------------------

orig_tpr = (attack_df["original_z"] > THRESHOLD).mean()

llm_tpr = (attack_df["llm_paraphrase_z"] > THRESHOLD).mean()

bt_tpr = (attack_df["back_translation_z"] > THRESHOLD).mean()

metrics = pd.DataFrame({

    "metric": [
        "Original TPR",
        "LLM Paraphrase TPR",
        "Back Translation TPR",
        "LLM Drop",
        "Back Translation Drop"
    ],

    "value": [
        orig_tpr,
        llm_tpr,
        bt_tpr,
        orig_tpr - llm_tpr,
        orig_tpr - bt_tpr
    ]

})

metrics.to_csv(OUTPUT_METRIC, index=False)

print(metrics)


# ------------------------------------------------
# Plot z-score distribution
# ------------------------------------------------

plt.figure()

plt.hist(
    attack_df["original_z"],
    bins=20,
    alpha=0.5,
    label="Original"
)

plt.hist(
    attack_df["llm_paraphrase_z"],
    bins=20,
    alpha=0.5,
    label="LLM Paraphrase"
)

plt.hist(
    attack_df["back_translation_z"],
    bins=20,
    alpha=0.5,
    label="Back Translation"
)

plt.xlabel("Z-score")
plt.ylabel("Frequency")

plt.legend()

plt.savefig(OUTPUT_FIG)

print("[INFO] Saved:", OUTPUT_FIG)