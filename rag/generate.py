# generate.py
"""
LLM generation module for RAG pipeline.

Supports:
1. Normal generation (baseline)
2. Watermark generation (SimpleKGW) with document-conditioned key

LLM: Qwen2.5-7B-Instruct
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList

from rag.prompt import build_prompt
from rag.retrieve import Retriever
from watermark_method.simple_kgw import SimpleKGW, SimpleKGWConfig

# ==================================================
# Generator
# ==================================================

class Generator:

    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", kgw_config_file=None):
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        print("Loading model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        )

        self.device = self.model.device

        # Watermark object (SimpleKGW)
        self.watermark = None
        self.kgw_config_file = kgw_config_file

    # ------------------------------------------------
    # Build Qwen chat input
    # ------------------------------------------------
    def build_chat_input(self, prompt):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text

    # ------------------------------------------------
    # Baseline generation
    # ------------------------------------------------
    def generate(self, prompt, max_new_tokens=200):
        text = self.build_chat_input(prompt)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[-1]:],
            skip_special_tokens=True
        )
        return response

    # ------------------------------------------------
    # Watermark generation
    # ------------------------------------------------
    def generate_with_watermark(self, prompt, max_new_tokens=256, key: int = None):
        """
        Generate text with SimpleKGW watermark.
        key: document-conditioned key (top1 doc hash)
        """
        # 每次生成都初始化 SimpleKGW watermark
        self.watermark = SimpleKGW(self.model, self.tokenizer, config_file=self.kgw_config_file)

        text = self.build_chat_input(prompt)
        watermarked_text = self.watermark.generate_with_watermark(text, key=key)
        return watermarked_text

    # ------------------------------------------------
    # Watermark detection
    # ------------------------------------------------
    def detect_watermark(self, text, key: int):
        """
        Detect watermark in generated text using document key.
        """
        if self.watermark is None:
            raise RuntimeError("Watermark object is not initialized. Generate watermarked text first.")
        return self.watermark.detect(text, key=key)


# ==================================================
# Simple test
# ==================================================
if __name__ == "__main__":

    print("Initializing retriever...")
    retriever = Retriever()

    print("Initializing generator...")
    generator = Generator(kgw_config_file="config/simple_kgw.json")

    query = "What is machine learning?"
    print("\nQuery:")
    print(query)

    # RAG retrieve (返回 passages + top1 key)
    docs, top1_key = retriever.retrieve(query, top_k=3)

    # Build prompt
    prompt = build_prompt(query, docs)

    print("\nGenerating baseline answer...\n")
    baseline_answer = generator.generate(prompt)
    print("=" * 60)
    print(baseline_answer)
    print("=" * 60)

    print("\nGenerating watermark answer with document-conditioned key...\n")
    wm_answer = generator.generate_with_watermark(prompt, key=top1_key)
    print("=" * 60)
    print(wm_answer)
    print("=" * 60)

    print("\nRunning watermark detection with correct key...\n")
    z_score_correct = generator.detect_watermark(wm_answer, key=top1_key)
    print("Detected KGW z-score (correct key):", z_score_correct)

    # 测试错误 key
    wrong_key = top1_key + 1
    print("\nRunning watermark detection with wrong key...\n")
    z_score_wrong = generator.detect_watermark(wm_answer, key=wrong_key)
    print("Detected KGW z-score (wrong key):", z_score_wrong)