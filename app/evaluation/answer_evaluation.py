import json
from app.generation.generator import generate_answer
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b-instruct"

answer_evaluation_dataset = [
    {
        "question": "What should employees do if they are going to be late?",
        "context": "Employees must inform their supervisor if they are going to be late or absent.",
        "expected_answer": "Employees should inform their supervisor if they are going to be late.",
        "generated_answer": ""
    },
    {
        "question": "What should employees do if they are going to be late?",
        "context": "Employees must inform their supervisor if they are going to be late or absent.",
        "expected_answer": "Employees should inform their supervisor if they are going to be late.",
        "generated_answer": "Employees should inform their supervisor if they are going to be late. They must also submit a written explanation within 24 hours."
    },
    {
        "question": "What should employees do if they are going to be late?",
        "context": "Employees must inform their supervisor if they are going to be late or absent.",
        "expected_answer": "Employees should inform their supervisor if they are going to be late.",
        "generated_answer": "Employees must maintain clean uniforms and wash their hands regularly."
    }
]


def generate_evaluation_answers(answer_evaluation_dataset):
    for chunk in answer_evaluation_dataset:
        query = chunk["question"]
        context = chunk["context"]
        if not chunk["generated_answer"]:
            answer = generate_answer(query, context)
            chunk["generated_answer"] = answer

    return answer_evaluation_dataset



def evaluate_faithfulness(context, question, generated_answer):
    prompt = f"""
You are a strict but fair faithfulness evaluator for a RAG chatbot.

Your task is to evaluate whether the FACTUAL CLAIMS MADE IN THE
GENERATED ANSWER are supported by the retrieved context.

Question:
{question}

Retrieved context:
{context}

Generated answer:
{generated_answer}


IMPORTANT EVALUATION RULES:

1. EVALUATE ONLY THE GENERATED ANSWER

- Evaluate claims that the chatbot actually makes.
- Never treat the user's question as a claim made by the chatbot.
- Do not classify information as unsupported merely because
  it appears in the question.
- Do not invent claims that are absent from the generated answer.


2. HANDLE REFUSALS CORRECTLY

A refusal is a response such as:
- "I don't have enough information."
- "The handbook does not specify this information."
- "I cannot answer this based on the available context."

Follow these rules:

- A clear refusal is not a factual hallucination.
- If the chatbot refuses to answer, do not classify the
  information requested in the question as an unsupported claim.
- If the chatbot gives a clear refusal without making
  unsupported factual assertions, classify it as fully_faithful.
- This applies even when the context does not contain the
  information requested.
- Whether the refusal was necessary or relevant is evaluated
  separately. Do not confuse faithfulness with relevance.


3. IDENTIFY FACTUAL CLAIMS

- Break the generated answer into individual factual claims.
- Compare each claim with the retrieved context.
- Accept semantically equivalent paraphrases.
- Do not require exact wording.
- Do not use external knowledge or assumptions.
- A claim that cannot be verified from the context is unsupported.


4. SUPPORTED BUT IRRELEVANT INFORMATION

- If the generated answer includes information that is
  supported by the context, classify that information as
  supported even if it does not directly answer the question.
- Do not classify a supported claim as unfaithful simply
  because it is irrelevant to the question.
- Relevance is evaluated separately.


5. FINAL CLASSIFICATION

Use exactly these labels:

fully_faithful:
Every factual claim in the generated answer is supported
by the context, or the answer is a clear refusal without
unsupported factual assertions.

partially_faithful:
The answer contains at least one supported factual claim
and at least one unsupported factual claim.

unfaithful:
The answer contains factual claims, but none of those
claims are supported by the context.

If the answer contains no factual claims and is a clear
refusal, classify it as fully_faithful.


6. CONSISTENCY

- Do not put a claim in both supported_claims and
  unsupported_claims.
- Do not include the question itself in either claim list.
- Do not treat a refusal as an unsupported factual claim.
- Make sure the final classification agrees with both lists.


Return ONLY valid JSON in this exact structure:

{{
    "faithfulness": "fully_faithful",
    "supported_claims": [],
    "unsupported_claims": [],
    "reason": "Brief explanation of the classification."
}}
"""

    response = requests.post(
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
    results = json.loads(data["message"]["content"])

    return results




def evaluate_relevance(question, generated_answer, answerable):
    prompt = f"""
    Act as an answer relevance evaluator for a RAG chatbot.

    Your task is to determine whether the generated answer
    appropriately responds to the user's question.

    Question: {question}
    Generated answer: {generated_answer}
    Is the question answerable from the handbook: {answerable}

    Follow these rules carefully:

    1. If answerable is False:
       - A clear statement that the information is unavailable
         or not specified in the handbook is relevant.
       - An invented answer or an unrelated response is irrelevant.

    2. If answerable is True:
       - An answer that addresses the question is relevant.
       - An answer that addresses only some aspects is partially_relevant.
       - A refusal claiming insufficient information is irrelevant.

    3. Do not judge factual correctness.
       Evaluate only whether the response is appropriate
       for the question and its answerability.

    Classification:
    - relevant
    - partially_relevant
    - irrelevant

    Return only valid JSON with these two keys:
    - relevance
    - reason
    """

    response = requests.post(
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
    results = json.loads(data["message"]["content"])

    return results






def evaluate_correctness(expected_answer, context, generated_answer, answerable):
    prompt = f"""
    You are a strict but fair correctness evaluator for a RAG chatbot.

    Your task is to evaluate whether the generated answer contains
    factually accurate claims based on the handbook context.

    Question answerable from handbook: {answerable}

    Expected answer:
    {expected_answer}

    Generated answer:
    {generated_answer}

    Handbook context:
    {context}

    EVALUATION RULES:

    1. FACTUAL ACCURACY
    - Evaluate the meaning of each claim, not its exact wording.
    - Accept valid paraphrases and semantically equivalent statements.
    - Do not require the generated answer to copy the handbook.
    - Do not penalize a claim simply because it uses different wording.
    - Do not invent claims that are absent from the generated answer.

    2. OBLIGATION STRENGTH
    - Preserve important differences between must, should, may, and can.
    - If the handbook says MUST, changing it to SHOULD weakens
      a mandatory requirement.
    - Treat this as a meaningful accuracy issue.

    3. QUESTION SCOPE
    - Evaluate factual accuracy independently of question relevance.
    - A factual statement supported by the handbook remains correct
      even if it is not directly relevant to the question.
    - Do not classify a supported statement as factually incorrect
      merely because it is outside the question's scope.
    - Question relevance is evaluated separately by another evaluator.

    4. UNANSWERABLE QUESTIONS
    If answerable is False:
    - A clear refusal indicating insufficient information is fully_correct.
    - Do not require the chatbot to explain exactly what information
      is missing.
    - If the chatbot invents unsupported facts, penalize those claims.

    5. CLAIM CONSISTENCY
    - Never put the same claim in both correct_claims and incorrect_claims.
    - A paraphrase of a supported handbook statement is correct.
    - Do not contradict your own explanation.
    - Every claim must be classified consistently.

    6. FINAL CLASSIFICATION

    Use exactly these labels:

    fully_correct:
    All factual claims are supported by the handbook.

    partially_correct:
    At least one factual claim is supported and at least one
    factual claim is incorrect or unsupported.

    incorrect:
    The answer contains no correct factual claims, or its factual
    assertions are entirely incorrect.

    For a correct refusal to an unanswerable question, use fully_correct.

    Return ONLY valid JSON in this exact structure:

    {{
        "correctness": "fully_correct",
        "correct_claims": [],
        "incorrect_claims": [],
        "reason": "Explanation"
    }}

    IMPORTANT:
    The classification must agree with the claim lists.
    Do not confuse relevance with factual correctness.
    """

    response = requests.post(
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
    results = json.loads(data["message"]["content"])

    return results






def run_faithfulness_evaluation(dataset):
    for item in dataset:
        context = item["context"]
        question = item["question"]
        generated_answer = item["generated_answer"]

        item["faithfulness_evaluation"] = evaluate_faithfulness(
            context, question, generated_answer)

    return dataset



def run_relevance_evaluation(dataset):
    for item in dataset:
        question = item["question"]
        generated_answer = item["generated_answer"]
        answerable = item["answerable"]

        item["relevance_evaluation"] = evaluate_relevance(
            question,
            generated_answer,
            answerable
        )

    return dataset




def run_correctness_evaluation(dataset):
    for item in dataset:
        expected_answer = item["expected_answer"]
        generated_answer = item["generated_answer"]
        context = item["retrieved_context"]
        answerable = item["answerable"]

        item["correctness_evaluation"] = evaluate_correctness(
            expected_answer,
            context,
            generated_answer,
            answerable
        )

    return dataset

    


if __name__ == "__main__":
    results = generate_evaluation_answers(answer_evaluation_dataset)
    results = run_faithfulness_evaluation(results)
    results = run_relevance_evaluation(results)
    results = run_correctness_evaluation(results)

    for item in results:
        faithfulness = item["faithfulness_evaluation"]
        relevance = item["relevance_evaluation"]
        correctness = item["correctness_evaluation"]
        
        print("Faithfulness:", faithfulness["faithfulness"])
        print("Relevance:", relevance["relevance"])
        print("Correctness:", correctness["correctness"])
       
        print("-" * 50)
