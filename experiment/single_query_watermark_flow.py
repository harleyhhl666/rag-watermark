# single_query_watermark_flow.py
"""
Single-query end-to-end test of KGW watermarking in RAG + LLM pipeline.

Steps:
1. Define a query
2. Retrieve documents
3. Generate baseline answer
4. Generate watermarked answer
5. Reconstruct query from watermarked text
6. Retrieve docs again and detect watermark
7. Compare z-scores: baseline vs watermarked
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList
from rag.retrieve import Retriever
from rag.prompt import build_prompt
from watermark_method.simple_kgw import SimpleKGW, SimpleKGWConfig, SimpleKGWLogitsProcessor
from rag.detect_document_conditioned import detect_document_conditioned, reconstruct_query_with_llm

# ----------------------------
# Step 0: Setup
# ----------------------------
model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype="auto", trust_remote_code=True)
device = model.device

config = SimpleKGWConfig()
kgw = SimpleKGW(model, tokenizer, config=config)

retriever = Retriever()

# ----------------------------
# Step 1: Define query
# ----------------------------
query = "What was the date of the Supreme Court's unanimous decision in the case related to the statutory interpretation of the Telephone Consumer Protection"
print("\n[INFO] Query:", query)

# ----------------------------
# Step 2: Retrieve top-k documents
# ----------------------------
docs, top1_key = retriever.retrieve(query, top_k=3)
print("[INFO] Retrieved top-1 key:", top1_key)

# ----------------------------
# Step 3: Build prompt
# ----------------------------
prompt = build_prompt(query, docs)

# ----------------------------
# Step 4: Baseline generation
# ----------------------------
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    baseline_outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
baseline_text = tokenizer.decode(baseline_outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
print("\n[BASELINE ANSWER]")
print(baseline_text)

# Compute baseline z-score using top1_key
baseline_z = kgw.detect(baseline_text, key=top1_key)
print("\n[INFO] Baseline z-score:", baseline_z)

# ----------------------------
# Step 5: Watermarked generation
# ----------------------------
processor = SimpleKGWLogitsProcessor(config, kgw.utils, key=top1_key)
logits_processor = LogitsProcessorList([processor])

with torch.no_grad():
    wm_outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        logits_processor=logits_processor
    )
watermarked_text = tokenizer.decode(wm_outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
print("\n[WATERMARKED ANSWER]")
print(watermarked_text)

# Compute watermarked z-score using same key
wm_z = kgw.detect(watermarked_text, key=top1_key)
print("\n[INFO] Watermarked z-score (same key):", wm_z)

# ----------------------------
# Step 6: Document-conditioned detection
# ----------------------------
print("\n[INFO] Running document-conditioned detection...")
dc_result = detect_document_conditioned(watermarked_text, retriever, kgw=kgw, top_k=3)
print("\n[RESULT] Document-conditioned detection max z-score:", dc_result["max_z_score"])
print("[RESULT] Is watermarked:", dc_result["is_watermarked"])
print("[RESULT] Key used:", dc_result["key"])