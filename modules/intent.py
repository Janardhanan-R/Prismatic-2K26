"""Intent detection module for extracting structured project intent."""

import re
from collections import Counter

DOMAIN_MAP = {
    "food": "Food Delivery",
    "delivery": "Food Delivery",
    "restaurant": "Food Delivery",
    "camera": "Surveillance System",
    "cctv": "Surveillance System",
    "security": "Surveillance System",
    "monitoring": "Surveillance System",
    "chat": "Communication App",
    "message": "Communication App",
    "ecommerce": "E-Commerce",
}

FEATURE_MAP = {
    "login": "authentication",
    "signup": "authentication",
    "auth": "authentication",
    "payment": "payment integration",
    "billing": "payment integration",
    "tracking": "real-time tracking",
    "dashboard": "admin dashboard",
}

GOAL_VERBS = ["build", "create", "develop", "design"]
DEFAULT_DOMAIN = "General System"


def _normalize_keywords(keywords):
    """Normalize incoming keyword list into lowercase string tokens."""
    if not keywords:
        return []
    return [str(keyword).strip().lower() for keyword in keywords if str(keyword).strip()]


def detect_domain(keywords):
    """Detect project domain using keyword-to-domain frequency scoring."""
    normalized_keywords = _normalize_keywords(keywords)
    if not normalized_keywords:
        return DEFAULT_DOMAIN

    domain_counts = Counter()
    for keyword in normalized_keywords:
        mapped_domain = DOMAIN_MAP.get(keyword)
        if mapped_domain:
            domain_counts[mapped_domain] += 1

    if not domain_counts:
        return DEFAULT_DOMAIN
    return domain_counts.most_common(1)[0][0]


def extract_features(keywords):
    """Extract normalized feature list from keywords with deduplication."""
    normalized_keywords = _normalize_keywords(keywords)
    if not normalized_keywords:
        return []

    features = []
    seen = set()
    for keyword in normalized_keywords:
        mapped_feature = FEATURE_MAP.get(keyword)
        if mapped_feature and mapped_feature not in seen:
            features.append(mapped_feature)
            seen.add(mapped_feature)
    return features


def extract_goal(text, domain):
    """Generate a clean goal sentence from text and detected domain."""
    clean_domain = str(domain).strip() if domain else DEFAULT_DOMAIN
    if not clean_domain:
        clean_domain = DEFAULT_DOMAIN

    normalized_text = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    selected_verb = "Develop"
    for verb in GOAL_VERBS:
        if re.search(rf"\b{verb}\b", normalized_text):
            selected_verb = verb.capitalize()
            break

    return f"{selected_verb} a {clean_domain} system"


def process_intent(text, keywords, debug=False):
    """Process text and keywords into structured intent output."""
    domain = detect_domain(keywords)
    features = extract_features(keywords)
    goal = extract_goal(text, domain)

    if debug:
        print("Detected Domain:", domain)
        print("Extracted Features:", features)
        print("Generated Goal:", goal)

    return {
        "domain": domain,
        "goal": goal,
        "features": features,
    }


def detect_intent(tokens, text=""):
    """Backward-compatible wrapper that returns structured intent output."""
    return process_intent(text=text, keywords=tokens, debug=False)
