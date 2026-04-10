"""Tests for preprocessing module."""

from modules.preprocessing import preprocess_text


def test_preprocess_food_delivery_input():
    """Validate token, clean token, and keyword extraction for full sentence."""
    text = "Build a food delivery app with login and payment system"
    result = preprocess_text(text)

    assert result["tokens"] == [
        "build",
        "a",
        "food",
        "delivery",
        "app",
        "with",
        "login",
        "and",
        "payment",
        "system",
    ]
    assert result["clean_tokens"] == [
        "build",
        "food",
        "delivery",
        "app",
        "login",
        "payment",
        "system",
    ]
    assert result["keywords"] == [
        "build",
        "food",
        "delivery",
        "app",
        "login",
        "payment",
        "system",
    ]


def test_preprocess_special_chars_and_spaces():
    """Validate normalization for repeated spaces and punctuation."""
    text = "   create!!! chat app   "
    result = preprocess_text(text)

    assert result["tokens"] == ["create", "chat", "app"]
    assert result["clean_tokens"] == ["create", "chat", "app"]
    assert result["keywords"] == ["create", "chat", "app"]


def test_preprocess_very_short_input():
    """Validate module handles very short input safely."""
    result = preprocess_text("app")

    assert result["tokens"] == ["app"]
    assert result["clean_tokens"] == ["app"]
    assert result["keywords"] == ["app"]
