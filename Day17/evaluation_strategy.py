from llm_client import ask

#offline evaluation - 

test_set = [
    {"question": "What is the capital of France?", "expected_answer": "Paris"},
    {"question": " What is 12 * 12?", "expected_answer": "144"},
    {"question": "Whats is 5/2?", "expected_answer": "2"},

]

offline_result = []

for case in test_set:
    actual_answer = ask("Answer concisely", case["question"])
    passed = case["expected_answer"].lower() in actual_answer.lower()
    offline_result.append(passed)
    print(f"Q: {case['question']} | Expected: {case['expected_answer']} | Got:{actual_answer.strip()} | {'PASS' if passed else 'FAIL'}")

print(f"Offline Pass Rate: {sum(offline_result)}/{len(offline_result)}")

