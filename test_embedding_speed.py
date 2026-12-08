import time
from app.embeddings.embedder import embed_query

query = "What should employees do if they are going to be late?"

for i in range(5):
    start = time.perf_counter()

    vector = embed_query(query)

    elapsed = time.perf_counter() - start

    print(f"Request {i+1}: {elapsed:.2f}s | Shape: {vector.shape}")