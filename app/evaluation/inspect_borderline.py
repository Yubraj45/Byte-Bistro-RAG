
import json
from pathlib import Path

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

for item in dataset:
    evaluation = item["correctness_evaluation"]

    if evaluation["correctness"] == "partially_correct":
        print("\nQUESTION:", item["question"])

        print("\nGENERATED ANSWER:")
        print(item["generated_answer"])

        print("\nRETRIEVED CONTEXT:")
        print(item["retrieved_context"])

        print("\nCORRECT CLAIMS:")
        print(evaluation["correct_claims"])

        print("\nINCORRECT CLAIMS:")
        print(evaluation["incorrect_claims"])

        print("\nREASON:")
        print(evaluation["reason"])

        print("\n" + "=" * 90)
