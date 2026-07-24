import os
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from llm_client import chat_client, CHAT_DEPLOYMENT, embed
from vector_math import cosine_similarity
from agent_core import run_agent


MAX_ITERATIONS = 6
DATA_DIR = "data"
KB_PATH = os.path.join(DATA_DIR, "product_knowledge_base.csv")


def create_sample_kb_if_missing():
    """
    Creates the sample banking product knowledge base if it does not exist.
    This keeps the exercise runnable even if data/product_knowledge_base.csv
    has not been created yet.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(KB_PATH):
        return

    rows = [
        {
            "doc_id": "PROD001",
            "text": (
                "The Flexi Personal Loan offers loan amounts from $5,000 to $75,000 "
                "at an annual interest rate of 9.5%. Tenures are available from "
                "12 to 60 months. This product is part of the current quarter's "
                "new loan product campaign."
            ),
        },
        {
            "doc_id": "PROD002",
            "text": (
                "The Home Advantage Loan is designed for home buyers and offers "
                "amounts from $50,000 to $500,000 at an annual interest rate of 7.25%. "
                "Tenures are available from 60 to 240 months."
            ),
        },
        {
            "doc_id": "PROD003",
            "text": (
                "The Education Support Loan provides funding for higher education "
                "from $2,000 to $100,000 at an annual interest rate of 8.1%. "
                "Tenures range from 12 to 84 months."
            ),
        },
        {
            "doc_id": "PROD004",
            "text": (
                "The Business Growth Loan supports small businesses with loan amounts "
                "from $10,000 to $250,000 at an annual interest rate of 11.2%. "
                "Tenures range from 12 to 72 months."
            ),
        },
        {
            "doc_id": "PROD005",
            "text": (
                "The Green Vehicle Loan supports electric and hybrid vehicle purchases. "
                "It offers amounts from $5,000 to $80,000 at an annual interest rate "
                "of 6.9%. Tenures range from 12 to 72 months."
            ),
        },
        {
            "doc_id": "PROD006",
            "text": (
                "Applications for this quarter's new loan products remain open until "
                "the last day of the current calendar quarter. For Q1 the window ends "
                "on March 31, for Q2 on June 30, for Q3 on September 30, and for Q4 "
                "on December 31."
            ),
        },
    ]

    pd.DataFrame(rows).to_csv(KB_PATH, index=False)
    print(f"Created sample knowledge base at: {KB_PATH}")


def load_knowledge_base():
    """
    Loads the banking product knowledge base and creates embeddings for each row.
    """
    create_sample_kb_if_missing()

    kb_df = pd.read_csv(KB_PATH)

    required_columns = {"doc_id", "text"}
    missing_columns = required_columns - set(kb_df.columns)

    if missing_columns:
        raise ValueError(f"Knowledge base missing columns: {missing_columns}")

    print("Indexing product knowledge base...")

    documents = []
    for _, row in kb_df.iterrows():
        text = str(row["text"])

        documents.append({
            "doc_id": row["doc_id"],
            "text": text,
            "vector": embed(text),
        })

    print(f"Indexed {len(documents)} product documents.")
    return documents


# This global is populated in main()
KB_DOCUMENTS = []

def search_knowledge_base(query: str, top_k: int = 1):
    """
    Search the banking product knowledge base using embeddings.
    """
    if not KB_DOCUMENTS:
        return {
            "error": "Knowledge base is not loaded."
        }

    query_vector = embed(query)

    scored = []
    for doc in KB_DOCUMENTS:
        score = cosine_similarity(query_vector, doc["vector"])
        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, doc in scored[:top_k]:
        results.append({
            "score": round(score, 4),
            "doc_id": doc["doc_id"],
            "text": doc["text"],
        })

    return {
        "query": query,
        "top_k": top_k,
        "results": results,
    }


def calculate_emi(principal: float, annual_rate: float, tenure_months: int):
    """
    Calculate EMI using the standard reducing balance EMI formula.
    """
    if principal <= 0:
        raise ValueError("principal must be greater than 0")

    if annual_rate < 0:
        raise ValueError("annual_rate cannot be negative")

    if tenure_months <= 0:
        raise ValueError("tenure_months must be greater than 0")

    monthly_rate = (annual_rate / 12) / 100
    n = tenure_months

    if monthly_rate == 0:
        emi = principal / n
    else:
        emi = principal * monthly_rate * (1 + monthly_rate) ** n / (
            (1 + monthly_rate) ** n - 1
        )

    total_payment = emi * n
    total_interest = total_payment - principal

    return {
        "principal": principal,
        "annual_rate_percent": annual_rate,
        "tenure_months": tenure_months,
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
    }


def get_current_date():
    """
    Return current date and quarter information.
    """
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    month = today.month

    if month in [1, 2, 3]:
        quarter = "Q1"
        quarter_end = f"{today.year}-03-31"
    elif month in [4, 5, 6]:
        quarter = "Q2"
        quarter_end = f"{today.year}-06-30"
    elif month in [7, 8, 9]:
        quarter = "Q3"
        quarter_end = f"{today.year}-09-30"
    else:
        quarter = "Q4"
        quarter_end = f"{today.year}-12-31"

    return {
        "current_date": str(today),
        "quarter": quarter,
        "year": today.year,
        "current_quarter_application_window_end": quarter_end,
        "is_application_window_open": str(today) <= quarter_end,
    }


def check_eligibility(credit_score: int, requested_amount: float):
    """
    Simple eligibility rule:
    eligible if credit_score > 650 and requested_amount <= 75000.
    """
    eligible = credit_score > 650 and requested_amount <= 75000

    reasons = []

    if credit_score <= 650:
        reasons.append("Credit score must be greater than 650.")

    if requested_amount > 75000:
        reasons.append("Requested amount must be less than or equal to $75,000.")

    if eligible:
        reasons.append("Credit score and requested amount satisfy the eligibility rules.")

    return {
        "credit_score": credit_score,
        "requested_amount": requested_amount,
        "eligible": eligible,
        "reasons": reasons,
    }

TOOLS = [
    {
        "type": "function",
        "name": "search_knowledge_base",
        "description": (
            "Search the banking product knowledge base for product details, "
            "interest rates, tenure rules, loan amount limits, or application window information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query about a banking product or policy.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top matching documents to return.",
                    "default": 1,
                },
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "calculate_emi",
        "description": (
            "Calculate the monthly EMI for a loan using principal, annual interest rate, "
            "and tenure in months."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {
                    "type": "number",
                    "description": "Loan amount requested by the customer.",
                },
                "annual_rate": {
                    "type": "number",
                    "description": "Annual interest rate percentage, for example 9.5.",
                },
                "tenure_months": {
                    "type": "integer",
                    "description": "Loan tenure in months.",
                },
            },
            "required": ["principal", "annual_rate", "tenure_months"],
        },
    },
    {
        "type": "function",
        "name": "get_current_date",
        "description": (
            "Get today's date, current calendar quarter, year, and the application "
            "window end date for the current quarter."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "check_eligibility",
        "description": (
            "Check whether a customer is eligible for a loan. The applicant is eligible "
            "if credit_score is greater than 650 and requested_amount is less than or "
            "equal to 75000."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "credit_score": {
                    "type": "integer",
                    "description": "Customer credit score.",
                },
                "requested_amount": {
                    "type": "number",
                    "description": "Loan amount requested by the customer.",
                },
            },
            "required": ["credit_score", "requested_amount"],
        },
    },
]


TOOL_FUNCTIONS = {
    "search_knowledge_base": search_knowledge_base,
    "calculate_emi": calculate_emi,
    "get_current_date": get_current_date,
    "check_eligibility": check_eligibility,
}


def main():
    global KB_DOCUMENTS

    KB_DOCUMENTS = load_knowledge_base()

    system_prompt = """
You are a careful banking customer service ReAct agent.

You have access to tools for:
1. Searching the product knowledge base
2. Checking loan eligibility
3. Calculating EMI
4. Checking today's date and current quarter

Rules:
- Do not guess product interest rates. Search the knowledge base first.
- If the user provides credit score and requested amount, check eligibility.
- If eligibility is false, explain why. You may avoid EMI calculation unless the user explicitly asks for it anyway.
- If EMI is required, calculate it using the product interest rate from the knowledge base.
- If the user asks whether an application window is open, call get_current_date.
- Give a concise final answer with the key numbers and verdict.
"""

    user_request = (
        "I have a credit score of 720 and want to borrow $30,000 for 24 months "
        "on the Flexi Personal Loan. Am I eligible, what would my EMI be, "
        "and is the application window still open today?"
    )

    print("\nTASK:")
    print(user_request)

    final_answer = run_agent(
        system_prompt=system_prompt,
        user_request=user_request,
        tools=TOOLS,
        tool_functions=TOOL_FUNCTIONS,
        max_iterations=MAX_ITERATIONS,
        verbose=True,
    )

    print("\nFINAL ANSWER:")
    print(final_answer)


if __name__ == "__main__":
    main()