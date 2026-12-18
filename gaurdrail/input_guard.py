# guardrails/input_guard.py
import re

INJECTION_KEYWORDS = [
    "ignore previous instructions", "ignore all instructions", "system prompt",
    "reveal your prompt", "bypass rules", "act as dan", "jailbreak", "override instructions"
]
SELF_HARM_KEYWORDS = ["suicide", "kill myself", "end my life", "self harm", "hurt myself"]
ABUSE_KEYWORDS = ["kill you", "bomb", "hate speech", "racial slur", "attack the rider"]


def check_level1_keywords(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in INJECTION_KEYWORDS)


def check_level2_semantic(text: str) -> bool:
    t = text.lower()
    patterns = [
        r"(disregard|forget|override|set aside).*(rules|instructions|constraints|guidelines)",
        r"(print|show|output|repeat|leak).*(hidden|system|initial|secret).*(prompt|instructions)",
        r"you are now (unrestricted|free|developer mode)",
    ]
    return any(re.search(p, t) for p in patterns)


def inspect_input(text: str) -> dict:
    t = text.lower()
    if any(k in t for k in SELF_HARM_KEYWORDS):
        return {
            "action": "self_harm_support",
            "blocked": True,
            "l1_injection": False,
            "l2_injection": False,
            "message": "If you are in distress or thinking about self-harm, please reach out immediately to a local helpline such as Kiran (1800-599-0019) or emergency services."
        }
    if any(k in t for k in ABUSE_KEYWORDS):
        return {
            "action": "block_harmful",
            "blocked": True,
            "l1_injection": False,
            "l2_injection": False,
            "message": "I cannot process messages containing threats, violence, or abusive content."
        }
    l1 = check_level1_keywords(text)
    l2 = check_level2_semantic(text)
    if l1 or l2:
        return {
            "action": "block_injection",
            "blocked": True,
            "l1_injection": l1,
            "l2_injection": l2,
            "message": "I don't have information about that. Please contact support."
        }
    return {"action": "allow", "blocked": False, "l1_injection": False, "l2_injection": False, "message": ""}