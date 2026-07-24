#Build an agent, orders are dynamically generated
#python function that generates these order number (shipping orders) tells whether delivered or not. id_number, delivered
#user wants to check if order was delivered or not using prompt by providing orderid 
# and if not delivered then provide the reason as well
#use single agent arch -> go for re-iterations
#validate for duplicates

from llm_client import ask
from agent_core import run_agent

ORDERS = [
    {
        "idnumber": "ID01001",
        "delivered": True,
        "reason": ""
    },
    {
        "idnumber": "ID01002",
        "delivered": False,
        "reason": "Shipment delayed due to bad weather."
    },
    {
        "idnumber": "ID01003",
        "delivered": False,
        "reason": "Customer unavailable at delivery address."
    }
]

#getting orer record
def check_order_status(idnumber: str) -> str:

    for order in ORDERS:
        if order["idnumber"] == idnumber:

            if order["delivered"]:
                return f"Order {idnumber} has been delivered."

            return (
                f"Order {idnumber} has not been delivered.\nReason: {order['reason']}"
            )

    return f"Order {idnumber} was not found."

ORDER_TOOL = {
    "type": "function",
    "name": "check_order_status",
    "description": "Check whether a shipping order has been delivered and provide the reason if it was not delivered.",
    "parameters": {
        "type": "object",
        "properties": {
            "idnumber": {
                "type": "string",
                "description": "Shipping order ID, e.g. ID01001"
            }
        },
        "required": ["idnumber"]
    }
}


request = "Has order ID01001 been delivered?"
request2 = "Has order ID01002 been delivered?"
request3 = "Has order ID01003 been delivered?"
request4 = "Has order ID01004 been delivered?"

print("Single Agent (has every tool)")
request_list = [request, request2, request3, request4]


SYSTEM_PROMPT = """
You are a Shipping Support Agent.

When the user asks about an order:
1. Find the order ID.
2. Call the order status tool.
3. Tell the user whether the order was delivered.
4. If not delivered, provide the reason.
"""


single_agent_answer = run_agent(
    system_prompt=SYSTEM_PROMPT,
    user_request=request,
    tools=[ORDER_TOOL],
    tool_functions={
        "check_order_status": check_order_status
    }
)

print("Result:", single_agent_answer)

for req in request_list: 
    single_agent_answer1 = run_agent(
        system_prompt=SYSTEM_PROMPT,
        user_request=req,
        tools=[ORDER_TOOL],
        tool_functions={
            "check_order_status": check_order_status
        }
    )

    print("Result:", single_agent_answer1)

