
import json
from pathlib import Path

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

for item in dataset:
    evaluation = item.get("faithfulness_evaluation", {})
    score = evaluation.get("faithfulness")

    if score != "fully_faithful":
        print("=" * 70)
        print("Question:", item["question"])
        print("Category:", item["category"])
        print("Faithfulness:", score)

        print("\nGenerated answer:")
        print(item["generated_answer"])

        print("\nSupported claims:")
        for claim in evaluation.get("supported_claims", []):
            print("-", claim)

        print("\nUnsupported claims:")
        for claim in evaluation.get("unsupported_claims", []):
            print("-", claim)

        print("\nReason:")
        print(evaluation.get("reason", "No reason provided"))

        print()
