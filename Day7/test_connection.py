from llm_client import ask, embed
 
if __name__ == "__main__":
    print("Testing chat model...")
    print(ask("", "Say hello in one sentence."))
 
    print("\nTesting embedding model...")
    vector = embed("hello world")
    print(f"Got a vector with {len(vector)} numbers. First 5: {vector[:5]}")