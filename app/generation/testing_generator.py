from app.generation.generator import generate_answer

context = """
Employees must wear clean uniforms and maintain proper
personal hygiene throughout their shifts.

Hair must be properly secured when handling food.
Appropriate footwear must be worn at all times.
"""

query = "what should employees wear during their shifts?"

answer = generate_answer(query , context)

print("Question:" , query)
print("Answer:" , answer)