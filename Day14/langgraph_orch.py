from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver 
from llm_client import ask

#step 1: Define the state #typeddict

class AgentState(TypedDict):
    question: str
    draft_answer: str
    is_good_enough: bool
    attempts: Annotated[int, operator.add]

#Step 2: Nodes

def generate_node(state: AgentState) -> dict:
    draft = ask("Answer concisely.", state["question"])
    print(f"[generate] Draft: {draft}")
    return {"draft_answer": {draft}, "attempts": 1}

def critique_node(state: AgentState) -> dict:
    verdict = ask(
        "Reply ONLY with 'yes' or 'no': is this complete, correct, wel-defined answer to the question?",
        f"Question: {state['question']}\nAnswer: {state['draft_answer']}"
    )
    is_good = "yes" in verdict.lower()
    print(f"[critique] Good enough? {is_good}")
    return {"is_good_enough": is_good}

#Step 3: 

def route_after_critique(state: AgentState) -> str:
    if state["is_good_enough"] or state["attempts"] >= 3:
        return "end"
    return "retry"

#Step 4: Build the graph 

graph_builder = StateGraph(AgentState)
graph_builder.add_node("generate", generate_node)
graph_builder.add_node("critique", critique_node)

graph_builder.set_entry_point("generate")
graph_builder.add_edge("generate", "critique")

graph_builder.add_conditional_edges("critique", route_after_critique, {"retry": "generate", "end": END})

#Step 5: 

checkpointer1 = MemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer1)

#Step 6: Run it 

config = {"configurable": {"thread_id": "demo-session-1"}}
result = graph.invoke(
    {"question": "What year did the first IPhone release, and who announced it?", "attempts": 0},
    config = config
)

print(f"Answer: {result['draft_answer']}")
print(f"Attemps taken: {result['attempts']}")

config2 = {"configurable": {"thread_id": "demo-session-2"}}
result2 = graph.invoke(
    {"question": "can you provide me the battles won by Rana Sangha?", "attempts": 0},
    config = config2
)

print(f"Answer: {result2['draft_answer']}")
print(f"Attemps taken: {result2['attempts']}")
