#employee - expense reimbursment = request - policy - budget

from agent_core import run_agent
from llm_client import ask

POLICY_LIMITS = {"travel": 1000, "meals": 100, "equipment": 500}
DEPARTMENT_BUDGETS = {"engineering": 2500, "sales": 800}

decision_log={}

def check_policy_limit(category: str, amount:float) -> str:
    limit = POLICY_LIMITS.get(category)
    if limit is None:
        return f"No policy found for category '{category}'."
    if amount <=limit:
        return f"Within policy: ${amount} is under the ${limit} limit for {category}."
    return f"EXCEEDS policy: ${amount} is over the ${limit} limit for {category}."

def check_budget_remaining(department: str) -> str:
    remaining = DEPARTMENT_BUDGETS.get(department)
    if remaining is None:
        return f"No budget record found for department '{department}'."
    return f"{department} has ${remaining} remaining this quarter."

def log_decision(request_id: str, decision: str) -> str:
    if request_id in decision_log:
        return f"Request {request_id} already logged as {decision_log[request_id]} (skipping duplicate.)"
    decision_log[request_id] =decision
    return f"Logged decision for {request_id}: {decision}"

POLICY_TOOL = {
    "type":"function","name":"check_policy_limit",
    "description":"Check if an expense amount is within company policu for its category.",
    "parameters":{"type":"object", "properties":{
        "category":{"type":"string", "description":"travel, meals, or equipment"},
        "amount":{"type":"number"},
    }, "required":["category","amount"]},
}

BUDGET_TOOL = {
    "type":"function","name":"check_budget_remaining",
    "description":"Check how much budget a department has left this quarter.",
    "parameters":{"type":"object", "properties":{
        "department":{"type":"string", "description":" e.g. 'engineering' "},
    }, "required":["department"]},
}

LOG_TOOL = {
    "type":"function","name":"log_decision",
    "description":"Log the final decision for a reimbursement request.",
    "parameters":{"type":"object", "properties":{
        "request_id":{"type":"string"},
        "decision":{"type":"string", "description":" e.g. 'approved' or 'rejected'"},
    }, "required":["request_id","decision"]},
}

request = "Request EXP-201: $650 equipment purchase for the engineering department."

#Single Agent

print("A single agent (has every tool)")

single_agent_answer = run_agent(
    system_prompt="You process expense reimbursement. Check policy AND budget, then log you decision.",
    user_request= request,
    tools=[POLICY_TOOL, BUDGET_TOOL, LOG_TOOL],
    tool_functions={
        "check_policy_limit": check_policy_limit,
        "check_budget_remaining": check_budget_remaining,
        "log_decision": log_decision,
    },
)

print("Result: ", single_agent_answer)


#multi-agent architecture

print("Multi-agent (each with one tool)")

policy_agent_finding = run_agent(
    system_prompt="You ONLY check policy compliance for expense requests. Report your finding.",
    user_request= request,
    tools=[POLICY_TOOL],
    tool_functions={
        "check_policy_limit": check_policy_limit,
    },
)


budget_agent_finding = run_agent(
    system_prompt="You ONLY check deparment budget for expense request. Report your finding.",
    user_request= request,
    tools=[BUDGET_TOOL],
    tool_functions={
        "check_budget_remaining": check_budget_remaining
    },
)

print("policy agent finding:", policy_agent_finding)
print("budget agent finding:", budget_agent_finding)

combined_decision = ask(
    "Given these two indepent findings, decide APPROVE or REJECT, with a one-sentence reason.",
    f"Policy finding: {policy_agent_finding}\nBudget finding:{budget_agent_finding}"
)
print("Combined decision:", combined_decision)

#planner-executor architecture

print("planner -executor")

plan = ask(
    "Break down how to process this expense request into a short numbered"
    "list of checks that need to happen before a decision can be made.",
    request
)
print("plan:\n" ,plan)

executor_answer = run_agent(
    system_prompt=f"Follow this plab using your tools, then give a final APPROVE/REJECT decision:\n{plan}",
    user_request= request,
    tools=[POLICY_TOOL, BUDGET_TOOL, LOG_TOOL],
    tool_functions={
        "check_policy_limit": check_policy_limit,
        "check_budget_remaining": check_budget_remaining,
        "log_decision": log_decision,
    },
)
print("\nExecutor result:", executor_answer)


#Supervisor-worker architecture 

print("supervisor-worker")

worker_a_result = run_agent(
    "You are Worker A: policy complinace specialist.", request,
    [POLICY_TOOL],{"check_policy_limit": check_policy_limit}
)

worker_b_result = run_agent(
    "You are Worker B: budget specialist.", request,
    [BUDGET_TOOL], {"check_budget_remaining":check_budget_remaining},
)

supervisor_review = run_agent(
    system_prompt=(
        "You are the supervisor. Review both workers' findings below,"
        "make a final APPROVE/REJECT call, anf log it.\n"
        f"Worker A(policy): {worker_a_result}"
        f"Worker B(budget): {worker_b_result}"
    ),
    user_request=request,
    tools=[LOG_TOOL],
    tool_functions={"log_decision": log_decision},
)

print(supervisor_review)

