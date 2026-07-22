import pandas as pd
from llm_client import ask


# ==========================================================
# DOCUMENT VERIFICATION WORKER (DETERMINISTIC)
# ==========================================================

def get_required_documents(requested_amount):
    required = [
        "income_proof.pdf",
        "id_proof.pdf"
    ]

    if requested_amount > 20000:
        required.append("bank_statements_3months.pdf")

    if requested_amount > 40000:
        required.append("property_deed.pdf")

    return required


def document_verification_worker(application_row):
    submitted = set(
        doc.strip()
        for doc in application_row["submitted_documents"].split(",")
    )

    required = set(
        get_required_documents(application_row["requested_amount"])
    )

    missing = required - submitted

    return {
        "required_documents": sorted(required),
        "missing_documents": sorted(missing),
        "complete": len(missing) == 0,
    }


# ==========================================================
# CREDIT ASSESSMENT WORKER (LLM)
# ==========================================================

CREDIT_WORKER_SYSTEM_PROMPT = """
You are a Credit Assessment Worker.

Your ONLY job is to assess credit risk based on:

1. Credit score
2. Repayment history

You MUST NOT consider:
- Document completeness
- Missing documents
- Approval decisions

Return your answer exactly in the following format:

Risk Level: Low/Medium/High
Reasoning: <brief explanation>
"""


def credit_assessment_worker(application_row):
    user_prompt = f"""
Assess this loan applicant.

Credit Score:
{application_row["credit_score"]}

Repayment History:
{application_row["repayment_history_summary"]}

Only assess credit risk.
Do not make an approval recommendation.
"""

    return ask(
        CREDIT_WORKER_SYSTEM_PROMPT,
        user_prompt
    )


# ==========================================================
# SUPERVISOR
# ==========================================================

SUPERVISOR_SYSTEM_PROMPT = """
You are a Loan Pre-Screening Supervisor.

You receive findings from two workers.

Worker 1:
Credit Assessment Worker

Worker 2:
Document Verification Worker

Your job is to synthesize both findings into ONE final recommendation.

Business Rules:

1. If credit risk is High:
   Recommendation = Decline

2. If credit risk is Low or Medium
   AND documents are complete:
   Recommendation = Approve

3. If credit risk is Low or Medium
   AND documents are missing:
   Recommendation = Conditional Approval

Return exactly:

Recommendation: <Approve / Conditional Approval / Decline>

Reasoning:
<short explanation>
"""


def supervisor_synthesize(
    credit_result,
    doc_result,
    application_row
):
    user_prompt = f"""
Application ID:
{application_row["application_id"]}

Applicant:
{application_row["applicant_name"]}

Requested Amount:
{application_row["requested_amount"]}

Credit Assessment Worker Report:
{credit_result}

Document Verification Worker Report:

Complete:
{doc_result["complete"]}

Required Documents:
{doc_result["required_documents"]}

Missing Documents:
{doc_result["missing_documents"]}

Provide the final recommendation.
"""

    return ask(
        SUPERVISOR_SYSTEM_PROMPT,
        user_prompt
    )


# ==========================================================
# PROCESS ONE APPLICATION
# ==========================================================

def process_application(application_row):

    print("\n" + "=" * 80)
    print(
        f"APPLICATION {application_row['application_id']}: "
        f"{application_row['applicant_name']} "
        f"(requesting ${application_row['requested_amount']})"
    )
    print("=" * 80)

    print(
        "\n-- Supervisor delegates to "
        "Document Verification Worker (deterministic) --"
    )

    doc_result = document_verification_worker(
        application_row
    )

    print(f"Required: {doc_result['required_documents']}")
    print(f"Missing : {doc_result['missing_documents']}")
    print(f"Complete: {doc_result['complete']}")

    print(
        "\n-- Supervisor delegates to "
        "Credit Assessment Worker (LLM) --"
    )

    credit_result = credit_assessment_worker(
        application_row
    )

    print(credit_result)

    print(
        "\n-- Supervisor synthesises "
        "final recommendation --"
    )

    final_result = supervisor_synthesize(
        credit_result,
        doc_result,
        application_row
    )

    print(final_result)


# ==========================================================
# MAIN
# ==========================================================

def main():

    applications = pd.read_csv(
        "data/loan_applications.csv"
    )

    for _, application_row in applications.iterrows():
        process_application(application_row)


if __name__ == "__main__":
    main()