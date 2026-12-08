
import time
import statistics
from app.embeddings.embedder import embed_query

query = "What should employees do if they are going to be late?"

# Warm-up
print("Warming up...")
embed_query(query)

times = []

for i in range(5):
    start = time.perf_counter()
    vector = embed_query(query)
    elapsed = time.perf_counter() - start

    times.append(elapsed)

    print(
        f"Run {i + 1}: {elapsed * 1000:.2f} ms | "
        f"Dimensions: {len(vector)}"
    )

print("\nAverage:", f"{statistics.mean(times) * 1000:.2f} ms")
print("Minimum:", f"{min(times) * 1000:.2f} ms")
print("Maximum:", f"{max(times) * 1000:.2f} ms")
