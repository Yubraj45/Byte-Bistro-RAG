
import json
from pathlib import Path

from app.evaluation.answer_evaluation import evaluate_correctness

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

for item in dataset:

    result = evaluate_correctness(
        item["expected_answer"],
        item["retrieved_context"],
        item["generated_answer"],
        item["answerable"]
    )

    item["correctness_evaluation"] = result

    print("Question:", item["question"])
    print("Correctness:", result["correctness"])
    print("Reason:", result["reason"])
    print("-" * 60)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=4, ensure_ascii=False)

print("Correctness evaluation completed!")
