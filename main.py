"""Application entry point for the workflow generator system."""

from modules.preprocessing import preprocess_text
from modules.intent import detect_intent
from modules.multiprompt import handle_multi_prompt
from modules.conflict import detect_conflicts
from modules.htn import generate_htn_plan
from modules.dag import build_dag
from modules.cpm import compute_critical_path
from utils.logger import log

from modules.conflict import detect_conflict
from modules.llm import extract_intent_llm






def main():
    """Run the high-level pipeline without business logic."""
    raw_input = "placeholder input"

    cleaned_tokens = preprocess_text(raw_input)
    intent = detect_intent(cleaned_tokens)
    prompt_blocks = handle_multi_prompt(raw_input)
    conflicts = detect_conflicts(prompt_blocks)
    htn_plan = generate_htn_plan(intent)
    dag_graph = build_dag(htn_plan, conflicts)
    critical_path = compute_critical_path(dag_graph)

    #log(f"Pipeline executed. Critical path: {critical_path}")

    print(extract_intent_llm("Build a food delivery app with login and payment"))
    



if __name__ == "__main__":
    main()
