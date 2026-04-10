"""Tests for intent detection module."""

from modules.intent import detect_domain, process_intent


def test_food_delivery_intent_output():
    """Validate domain, feature, and goal extraction for food-delivery intent."""
    keywords = ["food", "delivery", "login"]
    result = process_intent("Build a food delivery app with login", keywords)

    assert result["domain"] == "Food Delivery"
    assert result["features"] == ["authentication"]
    assert result["goal"] == "Build a Food Delivery system"


def test_surveillance_domain_detection():
    """Validate domain detection for surveillance-related keywords."""
    keywords = ["camera", "monitoring"]
    assert detect_domain(keywords) == "Surveillance System"


def test_unknown_domain_fallback():
    """Validate fallback domain when keywords are unknown."""
    keywords = ["random", "text"]
    assert detect_domain(keywords) == "General System"
