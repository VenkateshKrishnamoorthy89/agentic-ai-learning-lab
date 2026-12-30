from __future__ import annotations

import os

# Optional real LLM
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


COMMON_FAQ = {
    "change my password": "To change your password: Settings → Security → Change Password. If you forgot it, use 'Forgot password' on the login screen.",
    "reset my password": "Use the 'Forgot password' link on the login page. You'll receive a reset email within a few minutes.",
    "billing": "For billing: open Billing → Invoices. If you need a copy of an invoice, tell me the invoice month.",
    "cancel": "To cancel: Account → Subscription → Cancel Plan. Your access remains active until the end of the billing period.",
    "refund": "Refunds depend on your plan and purchase date. Please share your order ID and approximate purchase date.",
}


def is_greeting(text: str) -> bool:
    t = text.strip().lower()
    return t in {"hi", "hello", "hey", "good morning", "good evening", "good afternoon"}


def mock_answer(user_text: str, history_snippet: str) -> str:
    t = user_text.lower().strip()

    for k, v in COMMON_FAQ.items():
        if k in t:
            return f"{v}\n\n(Reference) Your recent history:\n{history_snippet}"

    return (
        "Thanks — I can help with that. Please share:\n"
        "1) Product/module name\n"
        "2) Exact error message or what you expected vs. what happened\n"
        "3) When it started and any recent changes\n\n"
        f"(Reference) Your recent history:\n{history_snippet}"
    )


def real_llm_answer(user_text: str, history_snippet: str) -> str:
    if OpenAI is None:
        return mock_answer(user_text, history_snippet)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return mock_answer(user_text, history_snippet)

    client = OpenAI(api_key=api_key)
    prompt = (
        "You are a helpful customer support agent for TechTrend Innovations.\n"
        "Use the user's history when relevant and keep answers concise and actionable.\n\n"
        f"User history:\n{history_snippet}\n\n"
        f"User question:\n{user_text}\n"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a customer support agent."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip() # type: ignore


def answer(user_text: str, history_snippet: str) -> str:
    use_real = os.getenv("USE_REAL_LLM", "false").lower() == "true"
    if not use_real:
        return mock_answer(user_text, history_snippet)

    try:
        return real_llm_answer(user_text, history_snippet)
    except Exception:
        return mock_answer(user_text, history_snippet)


def is_complex_query(user_text: str) -> bool:
    t = user_text.lower()
    triggers = [
        "lawsuit", "legal", "gdpr", "privacy", "breach", "security", "hack",
        "outage", "down", "severity", "sev", "production",
        "chargeback", "fraud", "unauthorized", "dispute",
        "angry", "ridiculous", "unacceptable", "refund now",
    ]
    return any(x in t for x in triggers)
