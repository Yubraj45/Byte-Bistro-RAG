
import json
from pathlib import Path

from app.evaluation.answer_evaluation import evaluate_faithfulness

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

for item in dataset:
    result = evaluate_faithfulness(
        item["retrieved_context"],
        item["question"],
        item["generated_answer"]
    )

    item["faithfulness_evaluation"] = result

    print("Question:", item["question"])
    print("Faithfulness:", result["faithfulness"])
    print("Reason:", result.get("reason", ""))
    print("-" * 60)

    # Save after each question so completed evaluations aren't lost.
    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=4, ensure_ascii=False)

print("Faithfulness evaluation completed!")
