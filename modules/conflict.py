"""Conflict detection module for incompatible workflow requirements."""

import re

from modules.preprocessing import preprocess_text
from modules.intent import process_intent

DEFAULT_DOMAIN = "General System"

CONTRADICTION_MAP = {
    "authentication": ["no authentication", "without login", "no login required"],
    "login": ["no login", "without login", "no login required"],
    "payment": ["no payment", "free only"],
    "tracking": ["no tracking"],
}

NEGATION_WORDS = [
    "no",
    "not",
    "without",
    "exclude",
    "remove",
    "do not",
    "don't",
]

FEATURE_SYNONYMS = {
    "authentication": {"authentication", "login", "auth", "signup"},
    "payment": {"payment", "payment integration", "billing"},
    "tracking": {"tracking", "real-time tracking"},
}


def _normalize_prompts(prompts):
    """Normalize prompt input into a cleaned list of prompt strings."""
    if prompts is None:
        return []

    if isinstance(prompts, str):
        candidate_prompts = [prompts]
    elif isinstance(prompts, list):
        candidate_prompts = prompts
    else:
        return []

    normalized = []
    for prompt in candidate_prompts:
        clean_prompt = str(prompt).strip()
        if clean_prompt:
            normalized.append(clean_prompt)
    return normalized


def process_prompt_for_conflict(prompt):
    """Process a single prompt and return conflict-friendly structured data."""
    preprocessed = preprocess_text(prompt)
    intent_data = process_intent(prompt, preprocessed["keywords"])
    return {
        "prompt": prompt,
        "domain": intent_data.get("domain", DEFAULT_DOMAIN) or DEFAULT_DOMAIN,
        "goal": intent_data.get("goal", ""),
        "features": intent_data.get("features", []),
        "keywords": preprocessed.get("keywords", []),
    }


def detect_domain_conflict(prompt_data_list):
    """Detect domain-level conflicts when multiple specific domains are present."""
    if len(prompt_data_list) <= 1:
        return {"has_conflict": False, "details": []}

    domains = [
        item.get("domain", DEFAULT_DOMAIN)
        for item in prompt_data_list
        if item.get("domain", DEFAULT_DOMAIN) != DEFAULT_DOMAIN
    ]
    unique_domains = sorted(set(domains))

    if len(unique_domains) > 1:
        detail = " vs ".join(unique_domains)
        return {"has_conflict": True, "details": [detail]}

    return {"has_conflict": False, "details": []}


def detect_logical_conflict(prompt_data_list):
    """Detect logical contradictions between required features and negations."""
    if len(prompt_data_list) <= 1:
        return []

    positive_features = set()
    negative_features = set()

    def to_canonical_feature(feature_name):
        """Normalize feature labels into canonical feature keys."""
        normalized = str(feature_name).lower().strip()
        for canonical, aliases in FEATURE_SYNONYMS.items():
            if normalized in aliases:
                return canonical
        return normalized

    for item in prompt_data_list:
        for feature in item.get("features", []):
            positive_features.add(to_canonical_feature(feature))
        for keyword in item.get("keywords", []):
            positive_features.add(to_canonical_feature(keyword))
        for negative_feature in extract_negative_features(item.get("prompt", "")):
            negative_features.add(to_canonical_feature(negative_feature))

    contradictions = []
    for feature in sorted(positive_features.intersection(negative_features)):
        contradictions.append(f"{feature} conflict")

    return contradictions


def extract_negative_features(text):
    """Extract negatively stated feature mentions from prompt text."""
    normalized_text = str(text or "").lower().replace("don't", "do not")
    if not normalized_text:
        return []

    if not any(negation in normalized_text for negation in NEGATION_WORDS):
        return []

    negative_features = set()
    for canonical_feature, aliases in FEATURE_SYNONYMS.items():
        for alias in aliases:
            escaped_alias = re.escape(alias)
            for negation in NEGATION_WORDS:
                escaped_negation = re.escape(negation.replace("don't", "do not"))
                pattern = (
                    rf"\b{escaped_negation}\b(?:\s+\w+){{0,3}}\s+\b{escaped_alias}\b"
                )
                if re.search(pattern, normalized_text):
                    negative_features.add(canonical_feature)
                    break
            else:
                continue
            break
    return sorted(negative_features)


def detect_conflict(prompts, debug=False):
    """Detect domain and logical conflicts across multiple prompts."""
    normalized_prompts = _normalize_prompts(prompts)
    if len(normalized_prompts) <= 1:
        return {
            "has_conflict": False,
            "conflict_type": "none",
            "details": [],
        }

    prompt_data_list = [
        process_prompt_for_conflict(prompt) for prompt in normalized_prompts
    ]

    domain_result = detect_domain_conflict(prompt_data_list)
    logical_details = detect_logical_conflict(prompt_data_list)

    domains = [item.get("domain", DEFAULT_DOMAIN) for item in prompt_data_list]
    features = [
        feature
        for item in prompt_data_list
        for feature in item.get("features", [])
    ]

    if domain_result["has_conflict"]:
        result = {
            "has_conflict": True,
            "conflict_type": "domain",
            "details": domain_result["details"],
        }
    elif logical_details:
        result = {
            "has_conflict": True,
            "conflict_type": "logical",
            "details": logical_details,
        }
    else:
        result = {
            "has_conflict": False,
            "conflict_type": "none",
            "details": [],
        }

    if debug:
        print("Domains:", domains)
        positive_features = sorted(
            {
                str(feature).lower()
                for item in prompt_data_list
                for feature in item.get("features", [])
            }
        )
        negative_features = sorted(
            {
                feature
                for item in prompt_data_list
                for feature in extract_negative_features(item.get("prompt", ""))
            }
        )
        print("Features:", features)
        print("Positive Features:", positive_features)
        print("Negative Features:", negative_features)
        print("Conflict detected:", result["conflict_type"])

    return result


def detect_conflicts(prompts):
    """Backward-compatible wrapper for legacy plural function name."""
    return detect_conflict(prompts, debug=False)
