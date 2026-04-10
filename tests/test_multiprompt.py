"""Tests for multi-prompt processing module."""

from modules.multiprompt import normalize_input, process_multiple_prompts


def test_merge_when_one_prompt_is_domain_and_other_is_feature():
    """Validate merge when one prompt provides dominant domain context."""
    result = process_multiple_prompts(["Build food delivery app", "Add login"])

    assert result["type"] == "merged"
    assert result["workflows"][0]["domain"] == "Food Delivery"


def test_separate_when_domains_are_clearly_different():
    """Validate separation for unrelated project domains."""
    result = process_multiple_prompts(["Build food delivery app", "Build CCTV system"])

    assert result["type"] == "separate"
    domains = {item["domain"] for item in result["workflows"]}
    assert "Food Delivery" in domains
    assert "Surveillance System" in domains


def test_string_input_is_normalized_and_merged():
    """Validate comma-separated string input handling."""
    result = process_multiple_prompts("Build chat app, Add messaging feature")

    assert result["type"] == "merged"
    assert result["workflows"][0]["domain"] == "Communication App"


def test_duplicate_prompts_removed_in_normalization():
    """Validate duplicates are removed before processing."""
    prompts = normalize_input(["Build app", "Build app"])
    result = process_multiple_prompts(["Build app", "Build app"])

    assert prompts == ["Build app"]
    assert len(result["workflows"]) == 1
