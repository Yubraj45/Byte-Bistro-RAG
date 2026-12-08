rag_evaluation_dataset = [
    {
        "question": "What should employees do if they are going to be late?",
        "expected_answer": "Employees should inform their supervisor if they are going to be late.",
        "answerable": True,
        "category": "direct"
    },
    {
        "question": "What should employees do before taking planned leave?",
        "expected_answer": "Employees must obtain approval from their supervisor before taking planned leave.",
        "answerable": True,
        "category": "direct"
    },
    {
        "question": "What should employees do with their hair while working?",
        "expected_answer": "Employees must keep their hair secured while working.",
        "answerable": True,
        "category": "direct"
    },
    {
        "question": "How should employees handle customer complaints?",
        "expected_answer": "Employees should handle customer complaints politely and professionally.",
        "answerable": True,
        "category": "direct"
    },
    {
        "question": "What should employees do if they notice a workplace hazard?",
        "expected_answer": "Employees must report workplace hazards to management.",
        "answerable": True,
        "category": "direct"
    },
    {
        "question": "What hygiene practices should employees follow while working?",
        "expected_answer": "Employees should wear clean uniforms, maintain personal hygiene, keep their hair secured, maintain clean hands and nails, wash their hands regularly, and keep their clothing and work equipment clean.",
        "answerable": True,
        "category": "multi_chunk"
    },
    {
        "question": "What are employees' responsibilities regarding workplace safety?",
        "expected_answer": "Employees must follow kitchen safety procedures, use equipment safely, report injuries, accidents, equipment damage, and workplace hazards, and keep emergency exits accessible.",
        "answerable": True,
        "category": "multi_chunk"
    },
    {
        "question": "What factors does management consider when evaluating employee performance?",
        "expected_answer": "Management evaluates employees based on attendance, punctuality, work quality, customer service, teamwork, hygiene, and responsibility.",
        "answerable": True,
        "category": "multi_chunk"
    },
    {
        "question": "What benefits and leave arrangements are provided to employees?",
        "expected_answer": "Employees receive leave, weekly rest days, and other benefits according to company policy and applicable labor laws. Planned leave must be approved in advance, following the company's leave approval procedure.",
        "answerable": True,
        "category": "multi_chunk"
    },
    {
        "question": "What actions can management take when employees violate company policies?",
        "expected_answer": "Depending on the seriousness of the violation and applicable labor laws, management may issue verbal warnings, written warnings, suspension where legally permitted, or termination.",
        "answerable": True,
        "category": "multi_chunk"
    },
    {
        "question": "What is the monthly salary of a Byte Bistro employee?",
        "expected_answer": "The handbook does not provide information about employee salaries.",
        "answerable": False,
        "category": "unanswerable"
    },
    {
        "question": "How many days of annual paid vacation does each employee receive?",
        "expected_answer": "The handbook does not specify the number of annual paid vacation days.",
        "answerable": False,
        "category": "unanswerable"
    },
    {
        "question": "What is the restaurant's official opening time?",
        "expected_answer": "The handbook does not specify the restaurant's opening time.",
        "answerable": False,
        "category": "unanswerable"
    },
    {
        "question": "Who is the restaurant's owner?",
        "expected_answer": "The handbook does not identify the restaurant's owner.",
        "answerable": False,
        "category": "unanswerable"
    },
    {
        "question": "What is the company's maternity leave duration?",
        "expected_answer": "The handbook does not specify the duration of maternity leave.",
        "answerable": False,
        "category": "unanswerable"
    },
    {
        "question": "How many hours in advance must employees inform their supervisor if they are going to be late?",
        "expected_answer": "The handbook does not specify how many hours in advance employees must notify their supervisor.",
        "answerable": False,
        "category": "hallucination_trap"
    },
    {
        "question": "How much money is deducted from an employee's salary for arriving late?",
        "expected_answer": "The handbook does not specify any salary deduction amount for arriving late.",
        "answerable": False,
        "category": "hallucination_trap"
    },
    {
        "question": "How many written warnings must an employee receive before suspension?",
        "expected_answer": "The handbook does not specify a fixed number of written warnings before suspension.",
        "answerable": False,
        "category": "hallucination_trap"
    },
    {
        "question": "What is the exact duration of suspension for an employee caught stealing?",
        "expected_answer": "The handbook does not specify an exact suspension duration for stealing.",
        "answerable": False,
        "category": "hallucination_trap"
    },
    {
        "question": "How many minutes are employees allowed to take for lunch breaks?",
        "expected_answer": "The handbook does not specify the permitted duration of lunch breaks.",
        "answerable": False,
        "category": "hallucination_trap"
    }

]

if __name__ == "__main__":
    print("Total questions:", len(rag_evaluation_dataset))

    for item in rag_evaluation_dataset:
        print(item["category"], "-", item["question"])

    print("\nDataset validation:")

    required_fields = [
        "question",
        "expected_answer",
        "answerable",
        "category"
    ]

    for item in rag_evaluation_dataset:
        for field in required_fields:
            if field not in item:
                print("Missing field:", field)