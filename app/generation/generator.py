
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b-instruct"

# Reuse the HTTP connection
session = requests.Session()


def generate_answer(query: str, context: str, show_stats: bool = False):

    prompt = f"""
You are a helpful assistant for Byte Bistro.

Answer the user's question using ONLY the information
provided in the context.

If the answer is not present in the context,
say that you don't have enough information.

Answer directly and concisely.

Include all important information needed to answer the question,
but avoid unrelated details, repetition, and unnecessary explanations.

For simple questions, answer in one sentence.
For questions requiring multiple points, use a short list or
a concise paragraph.

Preserve the exact meaning and obligation strength of the handbook.
For example, do not change "must" into "should".

Context:
{context}

Question:
{query}

Answer:
"""

    response = session.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "think": False
        },
        timeout=180
    )

    response.raise_for_status()

    data = response.json()

    if show_stats:
        print("\n--- Ollama Generation Statistics ---")

        for key in [
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration"
        ]:
            value = data.get(key)

            if value is not None:
                if "duration" in key:
                    print(f"{key}: {value / 1_000_000:.2f} ms")
                else:
                    print(f"{key}: {value}")

        eval_count = data.get("eval_count", 0)
        eval_duration = data.get("eval_duration", 0)

        if eval_duration > 0:
            tokens_per_second = eval_count / (eval_duration / 1_000_000_000)
            print(f"Generation speed: {tokens_per_second:.2f} tokens/sec")

    return data["message"]["content"].strip()
