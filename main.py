
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

documents = [
    "Geek AI uses multiple LLMs collaboratively",
    "Embeddings help systems understand semantic meaning",
    "FAISS is used for vector similarity search",
    "Semantic memory retrieves related conversations",
    "Query classifiers route requests intelligently"
]

# ...existing code...
# ensure embeddings are a contiguous float32 numpy array
embeddings = model.encode(documents, convert_to_numpy=True)
embeddings = np.asarray(embeddings).astype("float32")

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

def search(query, k=2):
    # convert query to float32 numpy array, shape (1, d)
    query_embedding = model.encode([query], convert_to_numpy=True)
    query_embedding = np.asarray(query_embedding).astype("float32")
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    k = min(k, len(documents))
    distances, indices = index.search(query_embedding, k)

    # return list of (document, distance)
    results = []
    for pos, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        results.append((documents[idx], float(distances[0][pos])))

    return results
'''User Query
↓
Convert query into vector
↓
FAISS compares vectors
↓
Find closest meanings
↓
Convert matches back into text
↓
Return results

indices
👉 WHAT matched
distances
👉 HOW GOOD the match is

'''

if __name__ == "__main__":
    print("\n=== SEMANTIC SEARCH TEST ===\n")

    query = "How does AI remember information?"

    results = search(query, k=2)

    print("Query:", query)
    print("\nResults:\n")

    for r in results:
        print("-", r)