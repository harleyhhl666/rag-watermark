"""
Prompt construction module for RAG pipeline.

This module builds the prompt for the LLM using:
- user query
- retrieved passages
"""

def build_prompt(query, passages):
    """
    Build a RAG prompt using the query and retrieved passages.

    Args:
        query (str): user question
        passages (list[str]): retrieved passages

    Returns:
        str: formatted prompt
    """

    # Combine retrieved passages into context
    context = "\n\n".join(passages)

    prompt = f"""You are a helpful assistant. Answer the question based on the provided context. You answer should be detailed and comprehensive. Use as many words as needed to fully answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

    return prompt


# ===============================
# test
# ===============================

if __name__ == "__main__":

    from rag.retrieve import Retriever

    print("Initializing retriever...")

    retriever = Retriever()

    query = "What is the primary function that defines an autodialer according to the Supreme Court's ruling in Facebook, Inc. v"

    # Retrieve passages and top1 document key
    docs, top1_key = retriever.retrieve(query, top_k=3)

    print("\nQuery:")
    print(query)

    print("\nRetrieved passages:\n")
    for i, doc in enumerate(docs):
        print(f"[{i+1}] {doc}\n")

    # Build prompt
    prompt = build_prompt(query, docs)

    print("\nConstructed Prompt:\n")
    print("=" * 60)
    print(prompt)
    print("=" * 60)

    # Print top1_key for later KGW usage
    print("\nTop1 document key (for KGW watermark):", top1_key)