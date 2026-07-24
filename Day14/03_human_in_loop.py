import pandas as pd

from llm_client import ask


APPROVAL_THRESHOLD = 10_000

SUSPICIOUS_MEMO_PHRASES = [
    "urgent",
    "per phone instructions",
    "immediately",
    "confidential",
]


def flag_risk_signals(row):
    signals = []

    if row["amount"] > 100000:
        signals.append(f"very large amount (${row['amount']:,})")

    memo_lower = str(row["memo"]).lower()

    for phrase in SUSPICIOUS_MEMO_PHRASES:
        if phrase in memo_lower:
            signals.append(
                f"memo contains suspicious phrase: '{phrase}'"
            )

    if "unknown" in str(row["recipient_name"]).lower():
        signals.append(
            "recipient name suggests an unverified/unfamiliar party"
        )

    return signals


def execute_transfer(row):
    print(
        f"EXECUTED: Transfer {row['transfer_id']} "
        f"for ${row['amount']:,} to {row['recipient_name']}"
    )


def request_human_approval(summary_text):
    print("\n>>> APPROVAL NEEDED <<<")
    print(summary_text)

    response = input(
        "\nApprove, Reject or Modify? [a/r/m]: "
    )

    return response.strip().lower()


def process_decision(decision, row):
    decision = decision.strip().lower()

    if decision == "a":
        execute_transfer(row)

    elif decision == "r":
        print(
            f"REJECTED - Transfer {row['transfer_id']} cancelled."
        )

        alternative = ask(
            "You are a banking operations assistant. "
            "A transfer was rejected by a human reviewer. "
            "Suggest the safest next step in one sentence.",
            f"""
            Transfer ID: {row['transfer_id']}
            Amount: {row['amount']}
            Recipient: {row['recipient_name']}
            Memo: {row['memo']}
            """
        )

        print("\nAgent Alternative:")
        print(alternative)

    elif decision == "m":
        print(
            f"MODIFICATION REQUESTED - "
            f"Transfer {row['transfer_id']} sent back for review."
        )

    else:
        print(
            f"INVALID INPUT ('{decision}') "
            f"- Defaulting to REJECTED (Fail Closed)."
        )


def build_transfer_summary(row, risk_signals):
    risk_text = (
        "No automatic risk signals flagged."
        if not risk_signals
        else "RISK SIGNALS:\n- " + "\n- ".join(risk_signals)
    )

    return f"""
Transfer ID : {row['transfer_id']}
From        : {row['sender_name']}
To          : {row['recipient_name']}
Amount      : ${row['amount']:,}
Currency    : {row['currency']}
Memo        : {row['memo']}

{risk_text}
"""


def review_transfer(row):
    risk_signals = flag_risk_signals(row)

    if row["amount"] <= APPROVAL_THRESHOLD:
        print(
            f"\nTransfer {row['transfer_id']} "
            f"(${row['amount']:,}) is below threshold."
        )
        execute_transfer(row)
        return

    print(
        f"\nTransfer {row['transfer_id']} exceeds the "
        f"${APPROVAL_THRESHOLD:,} approval threshold."
    )

    summary = build_transfer_summary(row, risk_signals)

    agent_recommendation = ask(
        """
        You are a banking risk review agent.

        Review the transfer and provide:
        1. Risk Assessment
        2. Recommendation (Approve or Review Carefully)

        Keep response under 5 lines.
        """,
        summary,
    )

    approval_package = f"""
==============================
TRANSFER REVIEW PACKAGE
==============================

{summary}

Agent Recommendation:
{agent_recommendation}
"""

    decision = request_human_approval(
        approval_package
    )

    process_decision(decision, row)


def main():
    df = pd.read_csv("data/transfer_requests.csv")

    print("\n=== Human-in-the-Loop Approval Gate ===")

    for _, row in df.iterrows():
        review_transfer(row)

    print("\nProcessing completed.")


if __name__ == "__main__":
    main()