
import time
import statistics

from app.retrieval.retrieval import retrieve_chunks
from app.generation.generator import generate_answer
from app.evaluation.rag_evaluation_dataset import rag_evaluation_dataset


RUNS = 3


def benchmark():

    generation_times = []
    selected_items = [
        item for item in rag_evaluation_dataset
        if item["answerable"] is True
    ]

    print("=" * 65)
    print("OLLAMA GENERATION LATENCY BENCHMARK")
    print("=" * 65)

    # Warm-up
    print("\nWarming up...")

    warmup_query = selected_items[0]["question"]
    warmup_chunks = retrieve_chunks(warmup_query)

    warmup_context = "\n\n".join(
        chunk.payload["text"] for chunk in warmup_chunks
    )

    generate_answer(warmup_query, warmup_context)

    print("Warm-up completed.\n")

    for item in selected_items:

        query = item["question"]

        # Retrieve context
        chunks = retrieve_chunks(query)

        context = "\n\n".join(
            chunk.payload["text"] for chunk in chunks
        )

        if not context:
            print(f"Skipping: {query} (no retrieved context)")
            continue

        query_times = []

        print("-" * 65)
        print(f"Question: {query}")

        for run in range(RUNS):

            start = time.perf_counter()

            answer = generate_answer(query, context , show_stats=True)

            end = time.perf_counter()

            elapsed = end - start
            query_times.append(elapsed)
            generation_times.append(elapsed)

            print(f"Run {run + 1}: {elapsed * 1000:.2f} ms")

        print(
            f"Average generation: "
            f"{statistics.mean(query_times) * 1000:.2f} ms"
        )

    # Summary
    print("\n" + "=" * 65)
    print("GENERATION LATENCY SUMMARY")
    print("=" * 65)

    if not generation_times:
        print("No generation measurements collected.")
        return

    print(
        f"\nAverage: "
        f"{statistics.mean(generation_times) * 1000:.2f} ms"
    )

    print(
        f"Fastest: "
        f"{min(generation_times) * 1000:.2f} ms"
    )

    print(
        f"Slowest: "
        f"{max(generation_times) * 1000:.2f} ms"
    )

    print("\nBenchmark completed.")


if __name__ == "__main__":
    benchmark()
