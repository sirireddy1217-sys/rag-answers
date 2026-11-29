import math
import re
from collections import Counter

# 1. Sample Document
DOCUMENT = """
UpStartInterns Rules: Projects must be pushed to a public GitHub repository with a README file.
RAG Concept: Retrieval-Augmented Generation answers questions from your own documents instead of model memory.
Refund Policy: Registration fees are non-refundable once coursework starts.
"""

# 2. Chunking & Embedding (Bag-of-Words Vector)
def chunk_text(text):
    return [line.strip() for line in text.strip().split("\n") if line.strip()]

def embed(text):
    words = re.findall(r"\w+", text.lower())
    return Counter(words)

def cosine_similarity(vec1, vec2):
    common = set(vec1.keys()) & set(vec2.keys())
    dot = sum(vec1[w] * vec2[w] for w in common)
    norm1 = math.sqrt(sum(v * v for v in vec1.values()))
    norm2 = math.sqrt(sum(v * v for v in vec2.values()))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0

chunks = chunk_text(DOCUMENT)
chunk_embeddings = [embed(c) for c in chunks]

# 3. Retrieve & Answer with Citation
def ask(question):
    q_vec = embed(question)
    scored = [(cosine_similarity(q_vec, emb), idx, chunks[idx]) for idx, emb in enumerate(chunk_embeddings)]
    scored.sort(reverse=True)
    best_score, idx, best_passage = scored[0]

    print(f"\nQuestion: {question}")
    if best_score < 0.2:
        print("Answer: Not in the documents.")
        print("Retrieved Passages: None relevant found.")
    else:
        print(f"Answer: {best_passage}")
        print(f"Retrieved Passage: (Chunk {idx + 1}, score={best_score:.2f}) -> {best_passage}")

if __name__ == "__main__":
    ask("How do I submit my UpStartInterns project?")
    ask("What is the refund policy?")
    ask("What is the capital of France?")
