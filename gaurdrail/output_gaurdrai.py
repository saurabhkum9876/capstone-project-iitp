# guardrails/output_guard.py
import re

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com"}


def sanitize_output(text: str) -> str:
    # Mask email addresses
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", text)
    # Mask 16-digit card numbers (with optional spaces or hyphens)
    text = re.sub(r"\b(?:\d[ -]*?){16}\b", "[REDACTED_CARD]", text)
    # Mask 10-digit Indian mobile numbers
    text = re.sub(r"\b(?:\+91[- ]?)?[6-9]\d{9}\b", "[REDACTED_PHONE]", text)

    # Remove URLs whose domain is not on the allow-list
    def _filter_url(match):
        url = match.group(0)
        domain_match = re.search(r"https?://([^/]+)", url)
        domain = domain_match.group(1).lower() if domain_match else ""
        return url if any(domain == d or domain.endswith("." + d) for d in ALLOWED_DOMAINS) else "[REMOVED_UNTRUSTED_LINK]"

    text = re.sub(r"https?://[^\s)]+", _filter_url, text)
    return text