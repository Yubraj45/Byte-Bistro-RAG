
import time
import statistics

from app.embeddings.embedder import embed_query
from app.core.vector_store import COLLECTION_NAME, client
from app.evaluation.evaluation_dataset import evaluation_dataset


RUNS = 10
TOP_K = 10
SCORE_THRESHOLD = 0.60
FINAL_LIMIT = 5


def benchmark():

    embedding_times = []
    qdrant_times = []
    total_times = []

    print("=" * 65)
    print("RAG RETRIEVAL LATENCY BENCHMARK (WITHOUT RERANKING)")
    print("=" * 65)

    # Warm-up
    print("\nWarming up...")

    warmup_query = evaluation_dataset[0]["query"]
    warmup_vector = embed_query(warmup_query)

    client.query_points(
        collection_name=COLLECTION_NAME,
        query=warmup_vector.tolist(),
        limit=TOP_K,
        with_payload=True
    )

    print("Warm-up completed.\n")

    for item in evaluation_dataset:

        query = item["query"]

        query_embedding_times = []
        query_qdrant_times = []
        query_total_times = []

        print("-" * 65)
        print(f"Query: {query}")

        for run in range(RUNS):

            total_start = time.perf_counter()

            # 1. Generate query embedding
            embedding_start = time.perf_counter()

            query_vector = embed_query(query)

            embedding_end = time.perf_counter()

            # 2. Retrieve candidates from Qdrant
            qdrant_start = time.perf_counter()

            results = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector.tolist(),
                limit=TOP_K,
                with_payload=True
            )

            candidates = [
                point for point in results.points
                if point.score >= SCORE_THRESHOLD
            ]

            final_chunks = candidates[:FINAL_LIMIT]

            qdrant_end = time.perf_counter()

            total_end = time.perf_counter()

            query_embedding_times.append(
                embedding_end - embedding_start
            )

            query_qdrant_times.append(
                qdrant_end - qdrant_start
            )

            query_total_times.append(
                total_end - total_start
            )

        avg_embedding = statistics.mean(query_embedding_times)
        avg_qdrant = statistics.mean(query_qdrant_times)
        avg_total = statistics.mean(query_total_times)

        embedding_times.extend(query_embedding_times)
        qdrant_times.extend(query_qdrant_times)
        total_times.extend(query_total_times)

        print("\nAverage latency:")
        print(f"  Embedding: {avg_embedding * 1000:.2f} ms")
        print(f"  Qdrant:    {avg_qdrant * 1000:.2f} ms")
        print(f"  Total:     {avg_total * 1000:.2f} ms")
        print(f"  Chunks:    {len(final_chunks)}")

    # Final summary
    print("\n" + "=" * 65)
    print("FINAL RETRIEVAL LATENCY SUMMARY")
    print("=" * 65)

    avg_embedding = statistics.mean(embedding_times)
    avg_qdrant = statistics.mean(qdrant_times)
    avg_total = statistics.mean(total_times)

    print(f"\nEmbedding: {avg_embedding * 1000:.2f} ms")
    print(f"Qdrant:    {avg_qdrant * 1000:.2f} ms")
    print(f"Total:     {avg_total * 1000:.2f} ms")

    print("\nPercentage of total latency:")

    for name, value in [
        ("Embedding", avg_embedding),
        ("Qdrant", avg_qdrant)
    ]:
        percentage = (value / avg_total) * 100 if avg_total else 0
        print(f"{name}: {percentage:.2f}%")

    print("\nBenchmark completed.")


if __name__ == "__main__":
    benchmark()
