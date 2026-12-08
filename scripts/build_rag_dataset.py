import os
import json
import random
from tqdm import tqdm

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = DATA_DIR / "rag_dataset_1k.json"

TARGET_PASSAGES = 1000
CHUNK_SIZE = 150
MIN_WORDS = 30

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


def chunk_text(text):
    words = text.split()
    chunks = []

    for i in range(0, len(words), CHUNK_SIZE):

        chunk = words[i:i + CHUNK_SIZE]

        if len(chunk) >= MIN_WORDS:
            chunks.append(" ".join(chunk))

    return chunks


def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    return tokenizer, model


def generate_question(tokenizer, model, passage):

    prompt = f"""
Generate ONE question that can be answered using the following passage.

Passage:
{passage[:800]}

Question:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=24,
            temperature=0.7,
            do_sample=True
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "Question:" in text:
        question = text.split("Question:")[-1].strip()
    else:
        question = text.strip()

    question = question.split("\n")[0].strip()

    return question


def collect_passages():

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True
    )

    dataset = dataset.shuffle(
        buffer_size=10000,
        seed=42
    )

    passages = []

    for article in dataset:

        title = article["title"]
        text = article["text"]

        if not text:
            continue

        chunks = chunk_text(text)

        for chunk in chunks:

            passages.append({
                "title": title,
                "passage": chunk
            })

            if len(passages) >= TARGET_PASSAGES:
                return passages

    return passages


def main():

    os.makedirs("data", exist_ok=True)

    print("Loading model...")
    tokenizer, model = load_model()

    print("Collecting passages from Wikipedia...")
    passages = collect_passages()

    print("Collected:", len(passages))

    dataset = []

    print("Generating questions...")

    for i, item in enumerate(tqdm(passages)):

        question = generate_question(
            tokenizer,
            model,
            item["passage"]
        )

        dataset.append({
            "id": i,
            "title": item["title"],
            "passage": item["passage"],
            "question": question
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print("Dataset saved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()