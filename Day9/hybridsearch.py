from llm_client import embed
from vector_math import cosine_similarity
 
documents = [
    "The SKU-4471 widget is out of stock until next month.",
    "Our best-selling gadget is temporarily unavailable.",
    "Contact support for hellp with your order."
]
 
query = "When will SKU-4471 be back in stock?"
 
def keyword_score(query, doc):
    query_words = set(query.lower().split())
    doc_words = set(doc.lower().split())
    return len(query_words & doc_words)
 
query_vector = embed(query)
doc_vectors = [embed(doc) for doc in documents]
 
print(f"{'Document':<55} {'Keyword':<10} {'Semantic':<10}")
 
for doc, doc_vec in zip(documents, doc_vectors):
    k_score = keyword_score(query, doc)
    s_score = cosine_similarity(query_vector, doc_vec)
    print(f"{doc:<55} {k_score:<10} {s_score:<10.3f}")