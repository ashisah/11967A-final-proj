"""Deterministic simulated snapshots and auditable reference authoring rules.

Context state selection never receives the gold intent. Gold intents are used
only to author supervised targets and evaluator metadata.
"""
from __future__ import annotations

import random
import re
from datetime import date, timedelta

from ..common import digest

GROUPS = {
    "orders": ["place_order", "change_order", "cancel_order"],
    "delivery": ["delivery_options", "delivery_period", "track_order", "change_shipping_address"],
    "refunds": ["get_refund", "track_refund", "check_refund_policy"],
    "escalation": ["complaint", "contact_human_agent"],
}
INTENT_GROUP = {label: group for group, labels in GROUPS.items() for label in labels}
REFERENCE_VERSION = "harborlight-rules-v1"
PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")


def simulate_context(instruction, group_id, split, cfg, policy):
    rng = random.Random(int(digest(f"{cfg['seed']}:{cfg['dataset_version']}:{split}:{group_id}")[:16], 16))
    today = date.fromisoformat(cfg["snapshot_date"])
    amount = rng.randrange(1000, 25001) / 100
    number = re.search(r"(?:order|purchase)\s*#?\s*(\d{4,})", instruction, re.I)
    order_id = number.group(1) if number else f"HL-{int(digest(split + group_id)[:12], 16) % 100000000:08d}"
    city, country, country_name = rng.choice([("Chicago", "US", "United States"), ("Boston", "US", "United States"), ("Toronto", "CA", "Canada"), ("London", "GB", "United Kingdom")])
    # Match visible destination facts rather than contradicting literal user text.
    for pattern, values in [(r"\b(?:usa|united states|chicago|boston)\b", ("Chicago", "US", "United States")),
                            (r"\b(?:canada|toronto)\b", ("Toronto", "CA", "Canada")),
                            (r"\b(?:uk|united kingdom|london)\b", ("London", "GB", "United Kingdom"))]:
        if re.search(pattern, instruction, re.I):
            city, country, country_name = values
            break
    binding_values = {"Order Number": order_id, "Refund Amount": f"{amount:.2f}", "Currency Symbol": "$", "Delivery City": city, "Delivery Country": country_name}
    names = set(PLACEHOLDER.findall(instruction))
    unknown = names - binding_values.keys()
    if unknown:
        raise ValueError(f"Unspecified input placeholder(s): {sorted(unknown)}")
    bindings = {name: binding_values[name] for name in sorted(names)}
    has_id = bool(number or "Order Number" in bindings)
    lookup = rng.choices(["found", "not_found", "not_provided", "unavailable"], weights=[75, 8, 9, 8])[0]
    if has_id and lookup == "not_provided":
        lookup = "unavailable"
    if not has_id and lookup == "not_found":
        lookup = "not_provided"
    order = refund = None
    if lookup == "found":
        # Same mixture for EVERY intent. Explicit common profiles make ordinary
        # eligibility and boundary cases sufficiently frequent without using labels.
        profile = rng.choices(["delivered_eligible", "delivered_late", "delivered_final", "delivered_used", "delivered_missing", "processing", "shipped", "cancelled_paid", "cancelled_unpaid", "pending_payment", "packed", "unknown"],
                              weights=[20, 8, 6, 6, 5, 12, 12, 8, 3, 5, 7, 8])[0]
        status = "delivered" if profile.startswith("delivered_") else "cancelled" if profile.startswith("cancelled_") else profile
        age = rng.choice([31, 45, 60]) if profile == "delivered_late" else rng.choice([0, 1, 7, 15, 29, 30])
        delivered_at = (today - timedelta(days=age)).isoformat() if status == "delivered" else None
        captured = False if status == "pending_payment" or profile == "cancelled_unpaid" else None if status == "unknown" else True
        order = {"order_id": order_id, "status": status, "payment_captured": captured,
                 "total_amount": amount, "currency": "USD", "shipping_method": rng.choice(["standard", "express"]),
                 "destination_country": "US", "estimated_delivery_date": (today + timedelta(days=rng.randrange(1, 8))).isoformat() if status == "shipped" and rng.random() < 0.7 else None,
                 "delivered_at": delivered_at, "item_condition": None if profile == "delivered_missing" or status != "delivered" else rng.choice(["used", "damaged"]) if profile == "delivered_used" else "unused",
                 "is_final_sale": None if profile == "delivered_missing" else profile == "delivered_final"}
        refund_status = rng.choices(["none", "requested", "approved", "processing", "paid", "rejected", "unknown"], weights=[40, 10, 10, 10, 10, 10, 10])[0] if status in {"delivered", "cancelled"} and captured else rng.choice(["none", "unknown"])
        approved = paid = None
        if refund_status in {"approved", "processing", "paid"}:
            elapsed = rng.randrange(0, min(age, 10) + 1) if delivered_at else rng.randrange(0, 11)
            approved = (today - timedelta(days=elapsed)).isoformat()
            if refund_status == "paid":
                paid = (today - timedelta(days=rng.randrange(0, elapsed + 1))).isoformat()
        refund = {"status": refund_status, "amount": amount if refund_status not in {"none", "unknown"} else None,
                  "currency": "USD" if refund_status not in {"none", "unknown"} else None, "approved_at": approved, "paid_at": paid}
    return {"policy_id": policy["policy_id"], "snapshot_as_of": today.isoformat(), "placeholder_bindings": bindings,
            "order_lookup": lookup, "order": order, "refund": refund, "catalog": None,
            "support": {"human_agent_available": rng.choice([True, False, None])}, "action_results": []}


def return_eligibility(context, policy):
    """Independent decision representation; never included in a query prompt."""
    order = context.get("order")
    if not order or order["status"] == "unknown":
        return "unknown"
    if order["status"] == "cancelled":
        return "eligible_cancelled_paid" if order["payment_captured"] is True else "review"
    if order["status"] != "delivered":
        return "not_delivered"
    if order["delivered_at"] is None or order["item_condition"] is None or order["is_final_sale"] is None:
        return "unknown"
    age = (date.fromisoformat(context["snapshot_as_of"][:10]) - date.fromisoformat(order["delivered_at"][:10])).days
    if age < 0:
        raise ValueError("Delivery occurs after snapshot date")
    rules = policy["refunds"]
    if age > rules["return_request_window_calendar_days_after_delivery"] or (age == rules["return_request_window_calendar_days_after_delivery"] and not rules["day_30_inclusive"]):
        return "outside_window"
    if order["is_final_sale"]:
        return "final_sale"
    if order["item_condition"] != rules["ordinary_return_conditions"]["item_condition"]:
        return "condition_review"
    return "eligible_return"


def missing_order_reply(context):
    if context["order_lookup"] == "not_provided":
        return "Please provide the order number so the order can be identified."
    if context["order_lookup"] == "not_found":
        return "The supplied record did not find that order. Please confirm the order number or ask Support to review it."
    return "The order details are unavailable in the supplied snapshot. Please check Orders or ask Support to review the current status."


def workflow_decision(label, context, policy):
    order = context["order"]
    if label == "place_order":
        return "checkout_guidance"
    if label == "check_refund_policy":
        return "explain_refund_policy"
    if label == "delivery_options":
        return "explain_shipping_options"
    if label == "complaint":
        return "complaint_guidance"
    if label == "contact_human_agent":
        return "human_available" if context["support"]["human_agent_available"] is True else "human_unavailable" if context["support"]["human_agent_available"] is False else "human_availability_unknown"
    if order is None:
        return "order_" + context["order_lookup"]
    status = order["status"]
    if label in {"cancel_order", "change_order", "change_shipping_address"}:
        if status == "unknown":
            return "order_state_unknown"
        allowed = policy["ordering"][{"cancel_order": "cancellation_request_allowed_statuses", "change_order": "order_change_allowed_statuses", "change_shipping_address": "shipping_address_change_allowed_statuses"}[label]]
        return "request_allowed" if status in allowed else "already_cancelled" if status == "cancelled" else "request_blocked"
    if label in {"delivery_period", "track_order"}:
        return "order_" + status + ("_with_eta" if order["estimated_delivery_date"] else "")
    if label == "track_refund":
        return "refund_" + (context["refund"]["status"] if context["refund"] else "unknown")
    if label == "get_refund":
        if context["refund"] and context["refund"]["status"] not in {"none", "unknown", "rejected"}:
            return "existing_refund_" + context["refund"]["status"]
        return return_eligibility(context, policy)
    raise ValueError(f"Unknown intent: {label}")


def refund_status_reply(context, policy):
    refund = context["refund"]
    order = context["order"]
    if order is None:
        return missing_order_reply(context)
    if refund is None or refund["status"] == "unknown":
        return f"The current refund status for order {order['order_id']} is unknown in the supplied record. Please check {policy['refunds']['status_channel']} or ask Support to review it."
    status = refund["status"]
    if status == "none":
        return f"The supplied record shows no refund recorded for order {order['order_id']}. If you already requested one, ask Support to review the request; I cannot confirm its processing from this record."
    text = f"The supplied record shows the refund for order {order['order_id']} is {status}."
    if refund["amount"] is not None:
        text += f" The recorded amount is {refund['currency']} {refund['amount']:.2f}."
    if refund["approved_at"]:
        text += f" It was approved on {refund['approved_at']}."
    if status == "paid":
        if refund["paid_at"]:
            text += f" The recorded payment date is {refund['paid_at']}."
        text += f" The policy destination is the {policy['refunds']['destination']}."
    elif status in {"approved", "processing"}:
        lo, hi = policy["refunds"]["processing_business_days_after_approval"]
        text += f" Our policy estimates {lo}–{hi} business days after approval to the {policy['refunds']['destination']}; this is not a guaranteed payment date."
    elif status == "requested":
        text += " Approval and payment are not established by this record."
    elif status == "rejected":
        text += " The reason is not supplied; please ask Support to review it."
    return text


def author_reference(label, context, policy, variant=0):
    """Explicit task templates, not an LLM judge or unverified Bitext copying."""
    decision = workflow_decision(label, context, policy)
    order = context["order"]
    if label == "place_order":
        text = "You can place a new order through Store checkout. Choose the items and quantities, enter the shipping address, and complete the payment step. Current prices and availability must be checked in the catalog or at checkout because no catalog details are supplied here."
    elif label == "delivery_options":
        methods = "; ".join(f"{m['name']} shipping: an estimated {m['estimated_business_days_after_dispatch'][0]}–{m['estimated_business_days_after_dispatch'][1]} business days after dispatch" for m in policy["delivery"]["methods"])
        text = f"Harborlight Demo Shop ships to the United States. Available methods are {methods}. These are estimates, not delivery guarantees. Overnight delivery and in-store pickup are not offered."
        bindings = context["placeholder_bindings"]
        destination = bindings.get("Delivery Country") or bindings.get("Delivery City")
        if destination:
            text += f" For your requested destination, {destination}, coverage is limited to US destinations under this policy."
    elif label == "check_refund_policy":
        days = policy["refunds"]["return_request_window_calendar_days_after_delivery"]
        lo, hi = policy["refunds"]["processing_business_days_after_approval"]
        text = f"Our ordinary return policy allows a request within {days} calendar days after delivery, including day {days}, when the item is unused and not final sale. A cancelled order with captured payment may also request a refund. Missing facts or exceptions need Support review. Approved refunds are sent to the original payment method, with an estimated {lo}–{hi} business days after approval. This does not establish eligibility or approval for a particular purchase."
    elif label == "complaint":
        text = f"I'm sorry you have a concern. You can submit it through {policy['support']['complaint_channel']}. Include a description of the issue and the relevant order number if you have one, so a person can review it. This reply does not submit the complaint."
    elif label == "contact_human_agent":
        availability = context["support"]["human_agent_available"]
        text = f"A human agent is currently available according to the supplied record. You can request one through {policy['support']['human_request_channel']}." if availability is True else "The supplied record shows no human agent is currently available. You can leave a message through Support for human review." if availability is False else f"Human-agent availability is not supplied. You can check or request a person through {policy['support']['human_request_channel']}."
        text += " I cannot complete a transfer from this reply."
    elif order is None:
        text = missing_order_reply(context)
        if label == "delivery_period":
            ranges = "; ".join(f"{m['name']}: {m['estimated_business_days_after_dispatch'][0]}–{m['estimated_business_days_after_dispatch'][1]} business days after dispatch" for m in policy["delivery"]["methods"])
            text = f"Our general shipping estimates are {ranges}. These do not establish a particular order's arrival date. " + text
    elif label in {"cancel_order", "change_order", "change_shipping_address"}:
        action = {"cancel_order": "cancellation", "change_order": "an item or quantity change", "change_shipping_address": "a shipping-address change"}[label]
        text = f"The supplied record shows order {order['order_id']} is {order['status'].replace('_', ' ')}."
        if decision == "request_allowed":
            channel = "Request cancellation" if label == "cancel_order" else "Request a change"
            text += f" Our policy allows you to request {action} before packing. Go to Orders, select {order['order_id']}, and choose {channel}."
            if label == "change_shipping_address":
                text += " Provide the corrected shipping address in that request."
            elif label == "change_order":
                text += " Specify the items or quantities you want changed."
        elif decision == "already_cancelled":
            text += " It is already cancelled, so a new order change or cancellation request is not appropriate. Ask Support if you need help with the recorded cancellation or a refund request."
        elif decision == "order_state_unknown":
            text += " Its operational state needs to be checked before eligibility for a change or cancellation can be established. Please check Orders or ask Support."
        else:
            text += f" Our policy no longer permits {action} at this stage. Contact Support for review. If the order is delivered, ordinary returns require an unused, non-final-sale item and a request within the return window."
        text += " This reply does not perform or submit a change."
    elif label in {"delivery_period", "track_order"}:
        text = f"The supplied snapshot shows order {order['order_id']} is {order['status'].replace('_', ' ')}."
        if order["estimated_delivery_date"]:
            text += f" Its estimated delivery date is {order['estimated_delivery_date']}; this is not a guarantee."
        elif order["status"] == "delivered" and order["delivered_at"]:
            text += f" The recorded delivery date is {order['delivered_at']}. If that disagrees with what you received, ask Support to review it."
        elif order["status"] == "cancelled":
            text += " An arrival estimate is not applicable to the recorded cancelled order."
        else:
            text += " No current arrival estimate is supplied. Please check Tracking under Orders or ask Support; I cannot establish an exact arrival date from these details."
            if label == "delivery_period":
                method = next((m for m in policy["delivery"]["methods"] if m["name"] == order["shipping_method"]), None)
                if method:
                    lo, hi = method["estimated_business_days_after_dispatch"]
                    text += f" For {method['name']} shipping, the general policy estimate is {lo}–{hi} business days after dispatch, rather than a confirmed date for this order."
    elif label == "track_refund" or decision.startswith("existing_refund_"):
        text = refund_status_reply(context, policy)
    elif label == "get_refund":
        if decision == "eligible_return":
            text = f"Order {order['order_id']} was delivered on {order['delivered_at']}; the supplied record says the item is unused and not final sale. It meets the ordinary conditions to request a return within {policy['refunds']['return_request_window_calendar_days_after_delivery']} calendar days after delivery."
        elif decision == "eligible_cancelled_paid":
            text = f"The supplied record shows order {order['order_id']} is cancelled with captured payment. Under our policy you may request a refund."
        elif decision == "unknown":
            text = "The supplied details are insufficient to establish refund eligibility. The order status, delivery date, item condition and final-sale status may need to be confirmed."
        elif decision == "outside_window":
            text = f"The supplied delivery date {order['delivered_at']} is outside the ordinary {policy['refunds']['return_request_window_calendar_days_after_delivery']}-calendar-day return window. Ask Support to review whether an exception applies; no exception is established here."
        elif decision == "final_sale":
            text = "The supplied record marks the item as final sale, which does not meet the ordinary return conditions. Ask Support to review your circumstances; a refund exception is not established."
        elif decision == "condition_review":
            text = "The supplied item condition does not meet the ordinary unused-item return requirement. Please describe the issue to Support so they can review it without assuming a refund exception."
        else:
            text = "The supplied order state does not establish an ordinary delivered-item return or a cancelled-paid-order refund. Please ask Support to review the request."
        text += f" The request channel is {policy['refunds']['request_channel']}. Eligibility or a request is not evidence of approval or payment; this reply does not issue a refund."
    else:
        raise ValueError(label)
    if variant % 3 == 1:
        text = "I can explain the next step. " + text
    elif variant % 3 == 2:
        text = "Here is what the available information supports. " + text
    return text, decision
