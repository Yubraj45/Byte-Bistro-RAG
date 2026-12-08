
import json
from pathlib import Path
from collections import Counter

RESULTS_FILE = Path("app/evaluation/rag_evaluation_results.json")


def print_distribution(title, results, total):
    """Print counts and percentages for an evaluation metric."""

    print(f"\n{title}")
    print("-" * 55)

    counts = Counter(results)

    for label, count in sorted(counts.items()):
        percentage = (count / total * 100) if total else 0
        print(f"{label:<25} {count:>3} ({percentage:>6.2f}%)")


def main():
    if not RESULTS_FILE.exists():
        print(f"Results file not found: {RESULTS_FILE}")
        return

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    # Only include records whose evaluations are completed.
    completed = [
        item for item in dataset
        if item.get("evaluation_completed", False)
    ]

    total = len(completed)

    if total == 0:
        print("No completed evaluations found.")
        return

    print("=" * 60)
    print("             RAG EVALUATION SUMMARY")
    print("=" * 60)

    print(f"\nTotal questions:       {len(dataset)}")
    print(f"Completed evaluations: {total}")
    print(f"Pending evaluations:   {len(dataset) - total}")

    # Question distribution
    print("\nQUESTION DISTRIBUTION")
    print("-" * 55)

    category_counts = Counter(
        item.get("category", "unknown")
        for item in completed
    )

    for category, count in sorted(category_counts.items()):
        percentage = count / total * 100
        print(f"{category:<25} {count:>3} ({percentage:>6.2f}%)")

    # Collect evaluation results
    faithfulness_results = [
        item.get("faithfulness_evaluation", {}).get(
            "faithfulness", "missing"
        )
        for item in completed
    ]

    relevance_results = [
        item.get("relevance_evaluation", {}).get(
            "relevance", "missing"
        )
        for item in completed
    ]

    correctness_results = [
        item.get("correctness_evaluation", {}).get(
            "correctness", "missing"
        )
        for item in completed
    ]

    # Print metric distributions
    print_distribution(
        "FAITHFULNESS",
        faithfulness_results,
        total
    )

    print_distribution(
        "RELEVANCE",
        relevance_results,
        total
    )

    print_distribution(
        "CORRECTNESS",
        correctness_results,
        total
    )

    print("\n" + "=" * 60)
    print("Evaluation summary completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
