import os
import json
from typing import Dict
from summarizer import generate_summary, format_flags_for_prompt

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

JUDGE_PROMPT = """You are evaluating an AI-drafted radiology summary against the raw model flags.
Score each criterion from 1 (Poor) to 5 (Excellent) and return ONLY valid JSON:

{
  "accurate": <1-5>,
  "complete": <1-5>,
  "no_invented_findings": <1-5>,
  "clear": <1-5>,
  "cautious_wording": <1-5>,
  "rationale": "<one brief sentence explaining the scores>"
}

Criteria:
- accurate: Matches the exact slice IDs, classes, and counts in the input.
- complete: Mentions flagged vs total slices and includes limitations.
- no_invented_findings: Does NOT invent measurements (mm/cm), locations, edema, or clinical history.
- clear: Easy for a radiologist to scan quickly.
- cautious_wording: Uses non-diagnostic phrasing and states a human must decide.
"""


def judge_summary(input_data_text: str, summary_text: str, api_key: str = None) -> Dict:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI or not key:
        return {
            "accurate": None,
            "complete": None,
            "no_invented_findings": None,
            "clear": None,
            "cautious_wording": None,
            "rationale": "Set GEMINI_API_KEY to run automated LLM-as-a-Judge scoring.",
        }

    client = genai.Client(api_key=key)
    prompt = f"{JUDGE_PROMPT}\n\nRAW INPUT FLAGS:\n{input_data_text}\n\nGENERATED SUMMARY:\n{summary_text}"
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    raw = response.text.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_response": raw}


def run_evaluation_sample():
    sample_cases = [
        {
            "case_id": "EVAL-001",
            "slices": [
                {"slice_id": 10, "predicted_class": "notumor", "confidence": 0.97},
                {"slice_id": 11, "predicted_class": "meningioma", "confidence": 0.88},
                {"slice_id": 12, "predicted_class": "meningioma", "confidence": 0.93},
            ],
        },
        {
            "case_id": "EVAL-002",
            "slices": [
                {"slice_id": 1, "predicted_class": "notumor", "confidence": 0.95},
                {"slice_id": 2, "predicted_class": "notumor", "confidence": 0.98},
            ],
        },
    ]

    results = []
    for case in sample_cases:
        raw_input = format_flags_for_prompt(case["case_id"], case["slices"])
        summary = generate_summary(case["case_id"], case["slices"])
        scores = judge_summary(raw_input, summary)
        results.append({
            "case_id": case["case_id"],
            "summary": summary,
            "llm_judge_scores": scores,
        })
        print(f"\n=== {case['case_id']} ===")
        print(summary)
        print("LLM Judge Scores:", json.dumps(scores, indent=2))

    os.makedirs("models", exist_ok=True)
    with open("models/llm_eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved evaluation results to models/llm_eval_results.json")


if __name__ == "__main__":
    run_evaluation_sample()