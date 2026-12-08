import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import hashlib  # 新增：计算文档 hash

from config import PASSAGE_FILE, INDEX_FILE


class Retriever:
    def __init__(self, embedding_model="BAAI/bge-m3"):
        """
        Initialize retriever:
        - load embedding model (bge-m3)
        - load FAISS index
        - load passages
        """

        print("Loading embedding model...")
        self.embedder = SentenceTransformer(embedding_model)

        print("Loading FAISS index...")
        self.index = faiss.read_index(str(INDEX_FILE))

        print("Loading passages...")
        with open(PASSAGE_FILE, "r", encoding="utf-8") as f:
            self.passages = json.load(f)

        print(f"Loaded {len(self.passages)} passages")

    @staticmethod
    def doc_to_key(doc_text: str) -> int:
        """
        Convert document text to a numeric key for KGW watermark
        """
        # 使用 SHA256
        h = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()
        # 取前16位 hex 转 int，保证整数 seed
        key = int(h[:16], 16)
        return key

    def retrieve(self, query, top_k=3):
        """
        Retrieve top-k passages for a query
        Returns:
            - results: list of passages
            - top1_key: integer key of top1 passage
        """

        # BGE 推荐 query 前缀
        query = "query: " + query

        # query → embedding
        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True
        )
        query_embedding = np.array(query_embedding).astype("float32")

        # FAISS search
        distances, indices = self.index.search(query_embedding, top_k)

        # collect passages
        results = []
        for idx in indices[0]:
            if idx < len(self.passages):
                results.append(self.passages[idx])

        # 生成 top1 文档 key
        if results:
            top1_doc = results[0]
            top1_key = self.doc_to_key(top1_doc)
        else:
            top1_key = None

        return results, top1_key


if __name__ == "__main__":

    retriever = Retriever()

    query = "What is the primary function that defines an autodialer according to the Supreme Court's ruling in Facebook, Inc. v"

    docs, top1_key = retriever.retrieve(query, top_k=3)

    print("\nQuery:", query)
    print("\nRetrieved passages:\n")

    for i, doc in enumerate(docs):
        print(f"[{i+1}] {doc}\n")

    print("Top1 document key (for KGW watermark):", top1_key)