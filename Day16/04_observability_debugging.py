import time
from datetime import date

import pandas as pd

from llm_client import ask


TOKEN_BUDGET_ALERT_THRESHOLD = 50
KNOWLEDGE_BASE_PATH = "data/product_knowledge_base.csv"


class TraceLogger:
    def __init__(self):
        self.steps = []
        self.total_tokens = 0

    def log_tool_call(self, tool_name, args, result=None, error=None, latency_ms=None):
        entry = {
            "step": len(self.steps) + 1,
            "type": "tool_call",
            "tool_name": tool_name,
            "args": args,
            "result": result,
            "error": error,
            "latency_ms": latency_ms,
            "success": error is None,
        }

        self.steps.append(entry)
        return entry

    def log_llm_call(self, prompt_tokens, completion_tokens, latency_ms=None):
        total_tokens = prompt_tokens + completion_tokens
        self.total_tokens += total_tokens

        entry = {
            "step": len(self.steps) + 1,
            "type": "llm_call",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cumulative_tokens": self.total_tokens,
            "latency_ms": latency_ms,
            "success": True,
        }

        self.steps.append(entry)
        return entry

    def find_first_failure(self):
        for entry in self.steps:
            if entry["type"] == "tool_call" and not entry["success"]:
                return entry
        return None

    def total_latency_ms(self):
        total = 0.0

        for entry in self.steps:
            latency = entry.get("latency_ms")
            if latency is not None:
                total += latency

        return total

    def print_trace(self):
        print("--- FULL TRACE ---")

        for entry in self.steps:
            if entry["type"] == "tool_call":
                status = "Success" if entry["success"] else "Failed"

                latency = entry.get("latency_ms")
                latency_text = "unknown" if latency is None else f"{latency:.1f}ms"

                print(
                    f"  [{entry['step']}] TOOL_CALL {status} "
                    f"{entry['tool_name']}({entry['args']}) [{latency_text}]"
                )

                if entry["success"]:
                    print(f"        -> {entry['result']}")
                else:
                    print(f"        -> ERROR: {entry['error']}")

            elif entry["type"] == "llm_call":
                latency = entry.get("latency_ms")
                latency_text = "unknown" if latency is None else f"{latency:.1f}ms"

                print(
                    f"  [{entry['step']}] LLM_CALL Success"
                    f"prompt_tokens={entry['prompt_tokens']}, "
                    f"completion_tokens={entry['completion_tokens']}, "
                    f"total_tokens={entry['total_tokens']}, "
                    f"cumulative_tokens={entry['cumulative_tokens']} "
                    f"[{latency_text}]"
                )


def load_knowledge_base():
    return pd.read_csv(KNOWLEDGE_BASE_PATH)


def search_knowledge_base(args, kb_df):
    query = args["query"]

    query_lower = query.lower()

    for _, row in kb_df.iterrows():
        row_text = " ".join(str(value) for value in row.values)
        row_text_lower = row_text.lower()

        if query_lower in row_text_lower:
            doc_id = row.get("doc_id", row.get("id", "UNKNOWN"))
            text = row.get("text", row_text)

            return {
                "doc_id": doc_id,
                "text": text,
            }

    return {
        "doc_id": None,
        "text": "No matching knowledge-base article found.",
    }


def calculate_emi(args):
    principal = args["principal"]
    annual_rate = args["annual_rate"]
    tenure_months = args["tenure_months"]

    monthly_rate = annual_rate / 12 / 100

    emi = (
        principal
        * monthly_rate
        * ((1 + monthly_rate) ** tenure_months)
        / (((1 + monthly_rate) ** tenure_months) - 1)
    )

    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return {
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
    }


def get_current_date(args):
    today = date.today()

    if today.month in [1, 2, 3]:
        quarter = "Q1"
    elif today.month in [4, 5, 6]:
        quarter = "Q2"
    elif today.month in [7, 8, 9]:
        quarter = "Q3"
    else:
        quarter = "Q4"

    return {
        "current_date": today.isoformat(),
        "quarter": quarter,
        "year": today.year,
    }


def execute_tool_traced(tool_name, args, kb_df, tracer):
    start_time = time.perf_counter()

    try:
        if tool_name == "search_knowledge_base":
            result = search_knowledge_base(args, kb_df)

        elif tool_name == "calculate_emi":
            result = calculate_emi(args)

        elif tool_name == "get_current_date":
            result = get_current_date(args)

        else:
            raise ValueError(f"Unknown tool: {tool_name}")

        latency_ms = (time.perf_counter() - start_time) * 1000

        tracer.log_tool_call(
            tool_name=tool_name,
            args=args,
            result=result,
            error=None,
            latency_ms=latency_ms,
        )

        return result

    except Exception as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000

        tracer.log_tool_call(
            tool_name=tool_name,
            args=args,
            result=None,
            error=str(exc),
            latency_ms=latency_ms,
        )

        return None


def estimate_tokens(text):
    if not text:
        return 0

    return max(1, len(text.split()))


def ask_traced(system_prompt, user_prompt, tracer):
    start_time = time.perf_counter()

    response_text = ask(system_prompt, user_prompt)

    latency_ms = (time.perf_counter() - start_time) * 1000

    prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
    completion_tokens = estimate_tokens(response_text)

    tracer.log_llm_call(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )

    if tracer.total_tokens > TOKEN_BUDGET_ALERT_THRESHOLD:
        print(
            f"TOKEN BUDGET ALERT: current run used "
            f"{tracer.total_tokens} tokens, threshold is "
            f"{TOKEN_BUDGET_ALERT_THRESHOLD}"
        )

    return response_text


def run_deliberate_failure_demo():
    print("\n=== Stage 1: Deliberate failure demo ===\n")

    kb_df = load_knowledge_base()
    tracer = TraceLogger()

    execute_tool_traced(
        "search_knowledge_base",
        {"query": "Flexi Personal Loan rate"},
        kb_df,
        tracer,
    )

    execute_tool_traced(
        "calculate_emi",
        {
            "principal": 40000,
            "annual_rate": "nine point five",
            "tenure_months": 36,
        },
        kb_df,
        tracer,
    )

    execute_tool_traced(
        "get_current_date",
        {},
        kb_df,
        tracer,
    )

    tracer.print_trace()

    print("\n-- Pinpointing the failure using the trace --")

    failure = tracer.find_first_failure()

    if failure:
        print(
            f"First failure found at step {failure['step']}: "
            f"{failure['tool_name']}({failure['args']})"
        )
        print(f"Error was: {failure['error']}")

        if failure["tool_name"] == "calculate_emi":
            annual_rate = failure["args"].get("annual_rate")

            if isinstance(annual_rate, str):
                print(
                    "Root cause: 'annual_rate' was passed as a string, "
                    "but calculate_emi expects a number."
                )
    else:
        print("No failures found.")

    print(f"\nTotal tool latency: {tracer.total_latency_ms():.1f}ms")

    return tracer


def run_clean_fix_verification():
    print("\n=== Stage 2: Fixing and re-running cleanly ===\n")

    kb_df = load_knowledge_base()
    tracer2 = TraceLogger()

    execute_tool_traced(
        "search_knowledge_base",
        {"query": "Flexi Personal Loan rate"},
        kb_df,
        tracer2,
    )

    execute_tool_traced(
        "calculate_emi",
        {
            "principal": 40000,
            "annual_rate": 9.5,
            "tenure_months": 36,
        },
        kb_df,
        tracer2,
    )

    execute_tool_traced(
        "get_current_date",
        {},
        kb_df,
        tracer2,
    )

    tracer2.print_trace()

    clean_failure = tracer2.find_first_failure()

    print("\nClean re-run failure check:")

    if clean_failure:
        print("It is still broken")
        print(clean_failure)
    else:
        print("Sucess no failures — fix verified")

    print(f"\nTotal tool latency: {tracer2.total_latency_ms():.1f}ms")

    return tracer2


def run_homework_missing_query_failure():
    print("\n=== Homework 1: Missing query failure ===\n")

    kb_df = load_knowledge_base()
    tracer = TraceLogger()

    execute_tool_traced(
        "search_knowledge_base",
        {},
        kb_df,
        tracer,
    )

    tracer.print_trace()

    print("\n-- Pinpointing the failure using the trace --")

    failure = tracer.find_first_failure()

    if failure:
        print(
            f"First failure found at step {failure['step']}: "
            f"{failure['tool_name']}({failure['args']})"
        )
        print(f"Error was: {failure['error']}")

        if failure["tool_name"] == "search_knowledge_base":
            print(
                "Root cause: search_knowledge_base expected args['query'], "
                "but the tool was called with an empty dictionary."
            )
    else:
        print("No failures found.")

    print(f"\nTotal tool latency: {tracer.total_latency_ms():.1f}ms")

    return tracer


def run_live_azure_traced_demo():
    print("\n=== Stage 3: Live Azure OpenAI traced run ===\n")

    tracer = TraceLogger()

    system_prompt = """
You are a helpful banking assistant.
Answer clearly and concisely.
"""

    user_prompt = """
A customer is asking about a Flexi Personal Loan.
Explain why observability is useful when a loan agent fails while calculating EMI.
"""

    response_text = ask_traced(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tracer=tracer,
    )

    print("\nLLM response:")
    print(response_text)

    print("\nTrace:")
    tracer.print_trace()

    print(f"\nTotal traced latency: {tracer.total_latency_ms():.1f}ms")

    return tracer


def main():
    run_deliberate_failure_demo()
    run_clean_fix_verification()
    run_homework_missing_query_failure()

    # Uncomment this only when Azure OpenAI environment variables are configured.
    # run_live_azure_traced_demo()

    print("\n=== Production token-budget alert note ===")
    print(
        "In production, a token-budget alert should not only print a warning. "
        "It should usually halt the current run, notify an on-call engineer, "
        "or route the request for human approval depending on the workflow risk."
    )


if __name__ == "__main__":
    main()