"""LLM integration module using Google Gemini for structured extraction."""

import json
import os
import re

import google.generativeai as genai


INTENT_FALLBACK = {
    "domain": "Unknown",
    "goal": "Unknown",
    "features": [],
}

CONFLICT_FALLBACK = {
    "has_conflict": False,
    "conflict_type": "none",
    "details": [],
}


genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel("gemini-1.5-flash")


def call_llm(prompt):
    """Call Gemini model and return text output safely."""
    try:
        response = model.generate_content(prompt)
        return getattr(response, "text", None)
    except Exception as error:  # pragma: no cover - runtime/network safety path
        print(f"LLM call failed: {error}")
        return None


def parse_json_response(text, fallback=None):
    """Parse JSON safely from LLM text, with regex extraction fallback."""
    selected_fallback = fallback or dict(INTENT_FALLBACK)

    if not text:
        return dict(selected_fallback)

    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        pass

    try:
        json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
    except (TypeError, json.JSONDecodeError):
        pass

    return dict(selected_fallback)


def extract_intent_llm(text):
    """Extract domain, goal, and features from raw text using LLM."""
    prompt = f"""You are an AI system that extracts structured project details.

Input: {text}

Extract:
- domain (short label)
- goal (1 sentence)
- features (list)

Return ONLY JSON:
{{
  "domain": "",
  "goal": "",
  "features": []
}}"""

    response = call_llm(prompt)
    if response is None:
        return dict(INTENT_FALLBACK)

    print("LLM Raw Response:", response)
    parsed_output = parse_json_response(response, fallback=INTENT_FALLBACK)
    print("Parsed JSON:", parsed_output)
    return parsed_output


def detect_conflict_llm(prompts):
    """Detect domain/logical conflicts across prompts using LLM."""
    prompt_list = prompts if isinstance(prompts, list) else [str(prompts)]
    prompt_text = "\n".join([str(item) for item in prompt_list if str(item).strip()])

    llm_prompt = f"""Analyze the following prompts and detect conflicts.

Prompts:
{prompt_text}

Detect:
- domain conflict
- logical conflict

Return ONLY JSON:
{{
  "has_conflict": true/false,
  "conflict_type": "domain/logical/none",
  "details": []
}}"""

    response = call_llm(llm_prompt)
    if response is None:
        return dict(CONFLICT_FALLBACK)

    print("LLM Raw Response:", response)
    parsed_output = parse_json_response(response, fallback=CONFLICT_FALLBACK)
    print("Parsed JSON:", parsed_output)
    return parsed_output
