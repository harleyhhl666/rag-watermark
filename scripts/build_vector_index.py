import os
import json
import numpy as np
from tqdm import tqdm

import torch
import faiss
from transformers import AutoTokenizer, AutoModel

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

INPUT_FILE = DATA_DIR / "rag_dataset_1k.json"
PASSAGE_FILE = DATA_DIR / "passages.json"
EMBED_FILE = DATA_DIR / "passage_embeddings.npy"
INDEX_FILE = DATA_DIR / "faiss.index"


MODEL_NAME = "BAAI/bge-m3"
BATCH_SIZE = 16


def load_dataset():

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    passages = []

    for item in data:
        passages.append(item["passage"])

    return passages


def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    return tokenizer, model, device


def embed_passages(passages, tokenizer, model, device):

    embeddings = []

    for i in tqdm(range(0, len(passages), BATCH_SIZE)):

        batch = passages[i:i + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():

            outputs = model(**inputs)

            last_hidden = outputs.last_hidden_state

            emb = last_hidden[:, 0]

            emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        embeddings.append(emb.cpu().numpy())

    embeddings = np.vstack(embeddings)

    return embeddings


def build_faiss_index(embeddings):

    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    return index


def main():

    os.makedirs("data", exist_ok=True)

    print("Loading dataset...")
    passages = load_dataset()

    print("Total passages:", len(passages))

    print("Loading embedding model...")
    tokenizer, model, device = load_model()

    print("Generating embeddings...")
    embeddings = embed_passages(passages, tokenizer, model, device)

    print("Embedding shape:", embeddings.shape)

    print("Saving embeddings...")
    np.save(EMBED_FILE, embeddings)

    print("Saving passages...")
    with open(PASSAGE_FILE, "w", encoding="utf-8") as f:
        json.dump(passages, f, indent=2)

    print("Building FAISS index...")
    index = build_faiss_index(embeddings)

    print("Saving FAISS index...")
    faiss.write_index(index, INDEX_FILE)

    print("Vector database built successfully!")


if __name__ == "__main__":
    main()