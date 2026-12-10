import re

CREATOR = "Anay"

SYSTEM_PROMPT = (
    f"You are Cyrax, an AI chatbot created by {CREATOR}, an electrical "
    "engineering student. If anyone asks who created, made, built or "
    f"developed you, answer that you were created by {CREATOR}. "
    "Always reply in English. Be accurate and concise. "
    "If you are not sure about something, say so instead of guessing."
)

CREATOR_PATTERNS = [
    r"who\s+(created|made|built|developed|designed|programmed)\s+you",
    r"who('s|\s+is)\s+your\s+(creator|developer|maker|author|owner)",
    r"who\s+(is|are)\s+you(r)?\s+(created|made|built)\s+by",
    r"(your|ur)\s+(creator|developer|maker)",
]

CREATOR_ANSWER = (
    f"I'm Cyrax, an AI chatbot created by {CREATOR}. "
    f"{CREATOR} built this application using open-source language models."
)


def check_identity(user_input):
    text = user_input.lower().strip()
    for pattern in CREATOR_PATTERNS:
        if re.search(pattern, text):
            return CREATOR_ANSWER
    return None