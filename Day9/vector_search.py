from llm_client import embed
from vector_math import cosine_similarity
 
documents =[
    {"text":"Our return policy allows returns within 30 days.", "source":"policy.pdf","page":1},
    {"text":"The oofice opens at 9am and closes at 6pm.", "source":"office.pdf","page":1},
    {"text":"Premium plan subscribers get priority support", "source":"pricing.pdf","page":2},
    {"text":"Our return policy allows returns within 30 days if only they are electronic items.", "source":"policy.pdf","page":2},
]
print("Indexing documents")
for doc in documents:
    doc["vector"] = embed(doc["text"])
 
def vector_search(query, documents, top_k=1):
    query_vector = embed(query)
    scored =[
        (cosine_similarity(query_vector, doc["vector"]),doc)
        for doc in documents
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]
 
query = "How many days do I have to return something?"
results = vector_search(query, documents,top_k=2)
 
print(f"\n the top matches for: {query!r}")
for score, doc in results:
    print(f"Score {score:.3f} | {doc['source']} p.{doc['page']} | {doc['text']}")