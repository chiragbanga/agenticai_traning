from Day9.llm_client import ask
 
documents = [
    "The company's return policy allows returns within 30 days with a receipt.",
    "Our office is located at 221 Baker Street and opens at 9am.",
    "The premium plan cost $49/month and includes priority support.",
]
 
question = "How much does the premium plan cost?"
question = "Where is office located?"
question = "What is cost of the product?"
question = "Which country is office located?"
question = "Which is return policy for india?"
 
def simple_retrieve(question, documents):
    question_words = set(question.lower().split())
    scored = []
    for doc in documents:
        overlap = len(question_words & set(doc.lower().split()))
        scored.append((overlap, doc))
    scored.sort(reverse=True)
    return scored[0][1]
 
retrived_doc = simple_retrieve(question, documents)
print("retrieved")
print(retrived_doc)
 
system = "Answer the question using ONLY the provided context. If the context doesn't contain the answer, say so."
prompt = f"Context: {retrived_doc}\n\nQuestion:{question}"
 
print("the generated answer")
print(ask(system, prompt))