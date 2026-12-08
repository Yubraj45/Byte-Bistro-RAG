
import time
import statistics
import requests

URL = "http://localhost:11434/api/embed"
MODEL = "nomic-embed-text"

query = "What should employees do if they are going to be late?"

payload = {
    "model": MODEL,
    "input": f"Search_query: {query}"
}

session = requests.Session()

print("Warming up...")
response = session.post(URL, json=payload, timeout=120)
response.raise_for_status()

times = []

for i in range(5):
    start = time.perf_counter()

    response = session.post(URL, json=payload, timeout=120)
    response.raise_for_status()

    elapsed = time.perf_counter() - start
    times.append(elapsed)

    data = response.json()

    print(
        f"Run {i + 1}: {elapsed * 1000:.2f} ms | "
        f"Dimensions: {len(data['embeddings'][0])}"
    )

print("\nAverage:", f"{statistics.mean(times) * 1000:.2f} ms")
print("Minimum:", f"{min(times) * 1000:.2f} ms")
print("Maximum:", f"{max(times) * 1000:.2f} ms")

session.close()
