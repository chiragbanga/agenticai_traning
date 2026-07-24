from llm_client import ask
from agent_core import run_agent
import random

NON_DELIVERY_REASONS = [
    "Shipment delayed due to bad weather.",
    "Customer unavailable at delivery address.",
    "Package held at distribution center.",
    "Address verification pending.",
    "Delivery vehicle breakdown.",
]

#Generate randon orders
def generate_shipping_orders(total_orders: int = 10) -> list:
    orders = []
    for i in range(1, total_orders + 1):
        order_id = f"ID010{i:02d}"
        delivered = random.choice([True, False])

        if delivered:
            reason = ""
        else:
            reason = random.choice(NON_DELIVERY_REASONS)

        order = {
            "idnumber": order_id,
            "delivered": delivered,
            "reason": reason
        }

        orders.append(order)
    return orders


ORDERS = generate_shipping_orders(total_orders=10)

print("updating orders")
ORDERS = [
{'idnumber': 'ID01001', 'delivered': True, 'reason': ''},
{'idnumber': 'ID01002', 'delivered': False, 'reason': 'Customer unavailable at delivery address.'},
{'idnumber': 'ID01003', 'delivered': True, 'reason': ''},
{'idnumber': 'ID01004', 'delivered': True, 'reason': ''},
{'idnumber': 'ID01005', 'delivered': False, 'reason': 'Address verification pending.'},
{'idnumber': 'ID01006', 'delivered': "True", 'reason': ''},
{'idnumber': 'ID01007', 'delivered': False, 'reason': 'Address verification pending.'},
{'idnumber': 'ID01008', 'delivered': False, 'reason': 'Address verification pending.'},
{'idnumber': 'ID01009', 'delivered': False, 'reason': 'Shipment delayed due to bad weather.'},
{'idnumber': 'ID01010', 'delivered': False, 'reason': ''},
]

#for storing the checked idnumbers
checked_order_log = {}

#Checks if idnumber was checked perviously
def check_previous_request(idnumber: str) -> str:
    idnumber = idnumber.upper().strip()
    if idnumber in checked_order_log:
        return (
            f"PREVIOUS_REQUEST_FOUND\n"
            f"Order {idnumber} was already checked earlier.\n"
            f"Previous Status:\n{checked_order_log[idnumber]}"
        )

    return "NEW_REQUEST"


#checks if json is correct or not
def validate_order_record(idnumber: str) -> str:
    idnumber = idnumber.upper().strip()
    required_fields = ["idnumber", "delivered", "reason"]
    matching_orders = [
        order for order in ORDERS
        if order.get("idnumber") == idnumber
    ]
    if len(matching_orders) == 0:
        return f"ORDER_NOT_FOUND: Order {idnumber} does not exist."
    if len(matching_orders) > 1:
        return f"DUPLICATE_ORDER_RECORD: Multiple records found for order {idnumber}."

    order = matching_orders[0]
    missing_fields = [
        field for field in required_fields
        if field not in order
    ]
    if missing_fields:
        return (
            f"Order {idnumber} has issues, please escalate to customer support."
        )
    if not isinstance(order["delivered"], bool):
        return (
            f"Order {idnumber}  has issues, please escalate to customer support."
        )
    if order["delivered"] is False and not order["reason"]:
        return (
            f"Order {idnumber} is not delivered, "
            f"but no reason is provided. Please escalate to customer support."
        )
    return f"VALID_ORDER_RECORD: Order {idnumber} is valid."


#checks elivery status of order
def check_order_status(idnumber: str) -> str:
    idnumber = idnumber.upper().strip()

    for order in ORDERS:
        if order["idnumber"] == idnumber:

            if order["delivered"]:
                result = f"Order {idnumber} has been delivered."
            else:
                result = (
                    f"Order {idnumber} has not been delivered.\n"
                    f"Reason: {order['reason']}"
                )

            checked_order_log[idnumber] = result

            return result

    result = f"Order {idnumber} was not found."
    checked_order_log[idnumber] = result

    return result


PREVIOUS_REQUEST_TOOL = {
    "type": "function",
    "name": "check_previous_request",
    "description": (
        "Check whether this order was already checked earlier. "
        "If yes, return the previous status."
    ),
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


VALIDATE_ORDER_TOOL = {
    "type": "function",
    "name": "validate_order_record",
    "description": (
        "Validate whether an order exists, has correct JSON structure, "
        "has no duplicate record, and has valid delivered/reason fields."
    ),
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


ORDER_STATUS_TOOL = {
    "type": "function",
    "name": "check_order_status",
    "description": (
        "Check whether a shipping order has been delivered. "
        "If not delivered, provide the reason."
    ),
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


SYSTEM_PROMPT = """
You are a Shipping Support Agent.

The user will ask whether a shipping order was delivered.

You must follow this workflow:

1. Extract the order id from the user request.
2. First call check_previous_request.
3. If check_previous_request returns PREVIOUS_REQUEST_FOUND,
   return the previous status to the user.
4. If it returns NEW_REQUEST, call validate_order_record.
5. If validation returns ORDER_NOT_FOUND, INVALID_ORDER_RECORD,
   or DUPLICATE_ORDER_RECORD, explain that issue to the user.
6. If validation returns VALID_ORDER_RECORD, call check_order_status.
7. Return the delivery status.
8. If the order is not delivered, include the reason.

Always use the tools in this order:
check_previous_request then validate_order_record then check_order_status

Do not assume delivery status without calling tools.
Keep the final response concise and clear.
"""

if __name__ == "__main__":

    print("Generated Shipping Orders:")
    for order in ORDERS:
        print(order)

    print("\nSingle Agent Architecture - Shipping Order Support\n")

    request1 = "Has order ID01001 been delivered?"
    request2 = "Has order ID01002 been delivered?"
    request3 = "Has order ID01013 been delivered?"
    request4 = "Has order ID01004 been delivered?"
    request5 = "Has order ID01002 been delivered again?"
    request6 = "Has order ID01010 been delivered?"
    request7 = "Has order ID01006 been delivered?"

    request_list = [
        request1,
        request2,
        request3,
        request4,
        request5,
        request6,
        request7
    ]

    for req in request_list:

        print("-" * 70)
        print("User Request:", req)

        single_agent_answer = run_agent(
            system_prompt=SYSTEM_PROMPT,
            user_request=req,
            tools=[
                PREVIOUS_REQUEST_TOOL,
                VALIDATE_ORDER_TOOL,
                ORDER_STATUS_TOOL
            ],
            tool_functions={
                "check_previous_request": check_previous_request,
                "validate_order_record": validate_order_record,
                "check_order_status": check_order_status
            }
        )

        print("Agent Result:", single_agent_answer)