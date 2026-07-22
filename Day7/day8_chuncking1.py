text =(
    "Our return policy allows returns within 30 days. Items must be unused "
    "and in original packaging. Refunds are issued to the original payment "
    "method. Sale items are final sale and cannot be returned. Shipping "
    "costs are non-refundable unless the item was defective."
)
 
#stra -1 - fixed size chunking
def fixed_Size_chunks(text, size=60):
    return[text[i:i+size] for i in range(0, len(text), size)]
 
print("\nfixed chunking - 60 characters - no overlap")
for i, chunk in  enumerate(fixed_Size_chunks(text)):
    print(f"Chunk {i}: {chunk!r}")
 
#star -2 sentence aware chuking
def sentence_aware_chunks(text):
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    return [s + "." for s in sentences]
 
print("\nsentence aware chunking ")
for i, chunk in  enumerate(sentence_aware_chunks(text)):
    print(f"Chunk {i}: {chunk!r}")

import numpy as np
 
 
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Return a score from -1 to 1 measuring how similar two vectors point
    in the same direction. 1.0 = identical direction (very similar meaning),
    0 = unrelated, -1 = opposite meaning."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))