# detect_document_conditioned.py
"""
Document-conditioned watermark detection for RAG + KGW.

Features:
- LLM-based query reconstruction from generated text
- Retriever top_k document search
- SimpleKGW detection per document
- Returns highest z-score as final decision
- Simple test included for verification
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from watermark_method.simple_kgw import SimpleKGW
import re

# -------------------------------
# Query reconstruction
# -------------------------------

def reconstruct_query_with_llm(text: str, model_name="Qwen/Qwen2.5-7B-Instruct", max_new_tokens=50):
    """Use LLM to reconstruct a suitable query from generated text (keep only first line)."""
    print("[INFO] Loading query reconstruction model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True
    )
    device = model.device

    # -------------------------
    # Disable chat template if exists
    # -------------------------
    if hasattr(tokenizer, "apply_chat_template"):
        tokenizer.apply_chat_template = lambda messages, **kwargs: messages if isinstance(messages, str) else " ".join([m["content"] for m in messages])

    prompt = f"Given the following answer, DO ONLY generate the original query that would lead to this answer:\n\n{text}\n\nQuery:"

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20
        )

    reconstructed = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    reconstructed = reconstructed.strip()

    # -------------------------
    # Keep only first non-empty line
    # -------------------------
    lines = [line.strip() for line in reconstructed.splitlines() if line.strip()]
    if lines:
        reconstructed = lines[0]
    else:
        reconstructed = reconstructed

    # -------------------------
    # Optional cleanup: remove common system prompt artifacts
    # -------------------------
    reconstructed = re.sub(r'You are an AI assistant.*', '', reconstructed, flags=re.I|re.S)
    reconstructed = reconstructed.strip()

    print("[INFO] Reconstructed query:", reconstructed)
    return reconstructed

# -------------------------------
# Document-conditioned detection
# -------------------------------

def detect_document_conditioned(text: str, retriever, kgw: SimpleKGW, top_k=3):
    """
    Detect watermark using document-conditioned key.

    Args:
        text: generated text (str)
        retriever: retriever instance with retrieve(query, top_k) method
        kgw: SimpleKGW instance
        top_k: number of documents to consider

    Returns:
        dict: {"max_z_score": float, "is_watermarked": bool, "key": int}
    """
    # Step 1: reconstruct query from text
    query = reconstruct_query_with_llm(text)

    # Step 2: retrieve top_k docs
    docs, _ = retriever.retrieve(query, top_k=top_k)

    # Step 3: compute keys and z-score per doc using Retriever.doc_to_key (ensure consistency)
    scores = []
    keys = [retriever.doc_to_key(" ".join(doc) if isinstance(doc, list) else str(doc)) for doc in docs]

    for doc, key in zip(docs, keys):
        doc_text = " ".join(doc) if isinstance(doc, list) else str(doc)
        result = kgw.detect(text, key=key)  # use key consistent with generation
        scores.append((result["score"], key, result["is_watermarked"]))
        print(f"[INFO] Doc key={key}, z-score={result['score']:.3f}, watermarked={result['is_watermarked']}")

    # Step 4: take highest z-score
    max_score, max_key, is_wm = max(scores, key=lambda x: x[0])
    return {"max_z_score": max_score, "is_watermarked": is_wm, "key": max_key}

# -------------------------------
# Simple test
# -------------------------------

if __name__ == "__main__":
    from rag.retrieve import Retriever
    from watermark_method.simple_kgw import SimpleKGW, SimpleKGWConfig
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print("[INFO] Initializing retriever and LLM for watermark detection...")
    retriever = Retriever()
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype="auto", trust_remote_code=True)

    config = SimpleKGWConfig()
    kgw = SimpleKGW(model, tokenizer, config=config)

    # Example generated text
    generated_text = (
        "The term 'machine learning' was not mentioned or relevant to the provided context. "
        "Machine learning is a subset of AI that allows systems to learn from data and make predictions."
    )

    print("[INFO] Running document-conditioned detection (simple test)...")
    result = detect_document_conditioned(generated_text, retriever, kgw=kgw, top_k=3)

    print("[RESULT] Max z-score:", result["max_z_score"])
    print("[RESULT] Watermarked:", result["is_watermarked"])
    print("[RESULT] Key used:", result["key"])