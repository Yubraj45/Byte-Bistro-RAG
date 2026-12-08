import time

from app.embeddings.embedder import embed_query
from app.core.vector_store import COLLECTION_NAME, client

query = "What should employees do if they are going to be late?"

print("Generating embedding...")
query_vector = embed_query(query)

print("\nTesting Qdrant queries...")

for i in range(5):
    start = time.perf_counter()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=10,
        with_payload=True
    )

    elapsed = time.perf_counter() - start

    print(
        f"Query {i+1}: {elapsed:.2f}s | "
        f"Retrieved: {len(results.points)}"
    )