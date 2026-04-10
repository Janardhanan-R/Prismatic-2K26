"""Multi-prompt processing for merge-or-separate workflow decisions."""

from collections import Counter, defaultdict

from modules.preprocessing import preprocess_text
from modules.intent import process_intent

DEFAULT_DOMAIN = "General System"


def normalize_input(input_data):
    """Normalize input into a clean list of unique prompt strings."""
    if input_data is None:
        return []

    if isinstance(input_data, list):
        raw_prompts = input_data
    elif isinstance(input_data, str):
        normalized = input_data.replace("\n", ",")
        raw_prompts = normalized.split(",")
    else:
        return []

    cleaned_prompts = []
    for item in raw_prompts:
        prompt = str(item).strip()
        if prompt:
            cleaned_prompts.append(prompt)

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(cleaned_prompts))


def process_single_prompt(prompt):
    """Process one prompt with preprocessing and intent extraction."""
    preprocessed = preprocess_text(prompt)
    intent_data = process_intent(prompt, preprocessed["keywords"])
    return {
        "prompt": prompt,
        "domain": intent_data.get("domain", DEFAULT_DOMAIN) or DEFAULT_DOMAIN,
        "goal": intent_data.get("goal", f"Develop a {DEFAULT_DOMAIN} system"),
        "features": intent_data.get("features", []),
    }


def compare_domains(prompt_data_list):
    """Compare prompt domains and decide if they should be merged."""
    if not prompt_data_list:
        return {"dominant_domain": DEFAULT_DOMAIN, "is_same_domain": True}

    domains = [item.get("domain", DEFAULT_DOMAIN) or DEFAULT_DOMAIN for item in prompt_data_list]

    non_general_domains = [domain for domain in domains if domain != DEFAULT_DOMAIN]
    if non_general_domains:
        domain_counts = Counter(non_general_domains)
        dominant_domain = domain_counts.most_common(1)[0][0]
        unique_non_general = set(non_general_domains)
        is_same_domain = len(unique_non_general) == 1
    else:
        domain_counts = Counter(domains)
        dominant_domain = domain_counts.most_common(1)[0][0]
        is_same_domain = len(set(domains)) == 1

    return {
        "dominant_domain": dominant_domain,
        "is_same_domain": is_same_domain,
    }


def merge_workflows(prompt_data_list, dominant_domain):
    """Merge prompt workflows into a single dominant-domain workflow."""
    if not prompt_data_list:
        return {
            "domain": dominant_domain or DEFAULT_DOMAIN,
            "goal": f"Develop a {(dominant_domain or DEFAULT_DOMAIN)} system",
            "features": [],
        }

    merged_features = []
    seen = set()
    for item in prompt_data_list:
        for feature in item.get("features", []):
            if feature not in seen:
                merged_features.append(feature)
                seen.add(feature)

    candidate_goals = [item.get("goal", "") for item in prompt_data_list if item.get("goal")]
    preferred_goals = [
        goal for goal in candidate_goals if (dominant_domain or "").lower() in goal.lower()
    ]
    if preferred_goals:
        final_goal = max(preferred_goals, key=len)
    elif candidate_goals:
        final_goal = max(candidate_goals, key=len)
    else:
        final_goal = f"Develop a {(dominant_domain or DEFAULT_DOMAIN)} system"

    return {
        "domain": dominant_domain or DEFAULT_DOMAIN,
        "goal": final_goal,
        "features": merged_features,
    }


def separate_workflows(prompt_data_list):
    """Group prompt workflows by domain and return independent workflows."""
    if not prompt_data_list:
        return []

    grouped = defaultdict(list)
    for item in prompt_data_list:
        domain = item.get("domain", DEFAULT_DOMAIN) or DEFAULT_DOMAIN
        grouped[domain].append(item)

    separated = []
    for domain, items in grouped.items():
        separated.append(merge_workflows(items, domain))
    return separated


def process_multiple_prompts(input_data, debug=False):
    """Main pipeline for normalizing, processing, and resolving multi-prompts."""
    prompts = normalize_input(input_data)
    if debug:
        print("Normalized Prompts:", prompts)

    if not prompts:
        return {"type": "merged", "workflows": []}

    prompt_data_list = [process_single_prompt(prompt) for prompt in prompts]
    if debug:
        print("Processed Data:", prompt_data_list)

    domain_info = compare_domains(prompt_data_list)
    domains = [item["domain"] for item in prompt_data_list]
    if debug:
        print("Detected Domains:", domains)

    if len(prompts) == 1 or domain_info["is_same_domain"]:
        result_type = "merged"
        workflows = [merge_workflows(prompt_data_list, domain_info["dominant_domain"])]
    else:
        result_type = "separate"
        workflows = separate_workflows(prompt_data_list)

    if debug:
        print("Merge Decision:", result_type)

    return {
        "type": result_type,
        "workflows": workflows,
    }


def handle_multi_prompt(input_data):
    """Backward-compatible wrapper for multi-prompt processing."""
    return process_multiple_prompts(input_data, debug=False)
