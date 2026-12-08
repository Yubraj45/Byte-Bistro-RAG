
import json

from pathlib import Path
from app.evaluation.answer_evaluation import evaluate_relevance

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

for item in dataset:

    result = evaluate_relevance(
        item["question"],
        item["generated_answer"],
        item["answerable"]
    )

    item["relevance_evaluation"] = result

    print("Question:", item["question"])
    print("Relevance:", result["relevance"])
    print("Reason:", result["reason"])
    print("-" * 60)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=4, ensure_ascii=False)

print("Relevance evaluation completed!")
