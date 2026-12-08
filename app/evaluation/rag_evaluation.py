
import json
from pathlib import Path

from app.main import ask_question
from app.evaluation.rag_evaluation_dataset import rag_evaluation_dataset
from app.evaluation.answer_evaluation import (
    evaluate_faithfulness,
    evaluate_relevance,
    evaluate_correctness
)

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")


# Load previous results if they exist
if RESULTS_FILE.exists():
    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        rag_evaluation_dataset = json.load(file)


# Evaluate questions
for item in rag_evaluation_dataset:

    # Skip questions that are already completed
    if item.get("evaluation_completed", False):
        print("Skipping already completed:", item["question"])
        continue

    question = item["question"]

    answer, context = ask_question(question)

    item["generated_answer"] = answer
    item["retrieved_context"] = context

    # Faithfulness evaluation
    faithfulness = evaluate_faithfulness(
        context,
        question,
        answer
    )
    item["faithfulness_evaluation"] = faithfulness

    # Relevance evaluation
    relevance = evaluate_relevance(
        question,
        answer,
        item["answerable"]
    )
    item["relevance_evaluation"] = relevance

    # Correctness evaluation
    correctness = evaluate_correctness(
        item["expected_answer"],
        context,
        answer,
        item["answerable"]
    )
    item["correctness_evaluation"] = correctness

    # Mark question as completed
    item["evaluation_completed"] = True

    # Save results after every completed question
    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            rag_evaluation_dataset,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Question:", question)
    print("Answer:", answer)
    print("-" * 60)
    print("Faithfulness:", faithfulness["faithfulness"])
    print("Relevance:", relevance["relevance"])
    print("Correctness:", correctness["correctness"])
    print("Results saved successfully!")
