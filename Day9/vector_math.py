
import numpy as np
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Return a score from -1 to 1 measuring how similar two vectors point
    in the same direction. 1.0 = identical direction (very similar meaning),
    0 = unrelated, -1 = opposite meaning."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))