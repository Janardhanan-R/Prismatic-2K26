"""Tests for conflict detection module."""

from modules.conflict import detect_conflict


def test_domain_conflict_detection():
    """Detect conflict when prompts point to different domains."""
    result = detect_conflict(["Build food delivery app", "Build CCTV system"])

    assert result["has_conflict"] is True
    assert result["conflict_type"] == "domain"


def test_logical_conflict_detection():
    """Detect logical conflict for opposing login requirements."""
    result = detect_conflict(["Add login system", "No login required"])

    assert result["has_conflict"] is True
    assert result["conflict_type"] == "logical"


def test_no_conflict_for_compatible_prompts():
    """Return no conflict for aligned communication prompts."""
    result = detect_conflict(["Build chat app", "Add messaging"])

    assert result["has_conflict"] is False
    assert result["conflict_type"] == "none"


def test_no_conflict_for_single_prompt():
    """Return no conflict for single-prompt input."""
    result = detect_conflict(["Build app"])

    assert result["has_conflict"] is False
    assert result["conflict_type"] == "none"
