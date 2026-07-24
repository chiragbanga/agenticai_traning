from llm_client import ask, embed
from vector_math import cosine_similarity

#short-memory - simple in-context scratchpad

print("short-memory")

scratchpad =[]

def remember(note):
    scratchpad.append(note)

remember("User's name is Priya.")
remember("User is asking about the premium plan.")

context = "\n".join(scratchpad)
answer = ask("Use this scratchpad as context.", f"{context}\n\nQuestion: What's my name?")
print(answer)

 #converstional -memory 

print("converstional -memory")

full_history =[
    "User: I'm looking for a lptop for video editing.",
    "Assistant: Great, What's your budget?",
    "User: Around $1500.",
    "Assistant: I'd recommend something with 16GB+ RAM and dedicated GPU.",
    "User: Does that come in a lighter model too?",
]

summary=ask(
    "Summrize this conversation so far in 1 sentence, keeping only what's need to continue helping the user.",
    "\n".join(full_history[:-1])
)

print(summary)

latest_message = full_history[-1]
reply = ask("Continue the conversation using this summary as context.", f"{summary}\n\n{latest_message}")
print(reply)

#vector - memory

print("vector - memory")

past_memories =[
    "User previously said they prefer aisle seats when booking flights.",
    "User previously mentioned they're vegetarian.",
    "User previously asked about refund policies for hotel bookings.",
]

memory_vectors =[embed(m) for m in past_memories]

new_question = "Can you help me book a flight?"

question_vector = embed(new_question)

best_memory = max(
    zip(past_memories, memory_vectors),
    key = lambda pair: cosine_similarity(question_vector, pair[1])
)[0]
print(best_memory)
answer = ask ("Use this remembered fact if relevant,", f"Memory {best_memory}\n\nQuestion {new_question}")
print(answer)

