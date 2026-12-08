
from app.retrieval.retrieval import retrieve_chunks
from app.generation.generator import generate_answer


def ask_question(query: str):
    context = ""
    chunks = retrieve_chunks(query, limit=5)

    if not chunks:
        answer = (
            "I don't have enough information in the employee "
            "handbook to answer that question."
        )
        return answer, context

    context = "\n\n".join(
        chunk.payload["text"] for chunk in chunks
    )

    answer = generate_answer(query, context)

    return answer, context


def main():
    question = input("Ask Byte Bistro: ")

    answer, context = ask_question(question)

    print("\nAnswer:", answer)


if __name__ == "__main__":
    main()
