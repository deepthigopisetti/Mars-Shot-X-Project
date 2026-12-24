import os
import re
from typing import Dict, List

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

SYSTEM_PROMPT = """You are a radiology workflow assistant drafting a preliminary Brain MRI screening report.
Write in CLEAN PLAIN TEXT ONLY.
STRICT FORMATTING RULES:
- Do NOT use markdown symbols like **, *, #, or backticks anywhere.
- Use exact section headings in ALL CAPS with a thin divider line below each.
- Keep wording concise, objective, and cautious (never diagnose).
- Use ONLY the provided slice IDs, predicted categories, and confidence scores. Do not invent measurements, locations, or symptoms.

Follow this exact template:

PRELIMINARY AI SCREENING REPORT
================================================
Case ID:          <case_id>
Slices Reviewed:  <total>
Flagged Slices:   <flagged_count> (<normal_count> Normal)
Status:           Pending Radiologist Verification

1. FLAGGED SLICES SUMMARY
------------------------------------------------
- Slice <id> | Flagged | <Category> | Confidence: <conf>%
(If none flagged, write: No slices flagged for abnormality.)

2. PRELIMINARY IMPRESSION
------------------------------------------------
<2 concise sentences summarizing the flagged predictions cautiously and stating radiologist verification is required.>

3. LIMITATIONS & NEXT STEPS
------------------------------------------------
- Preliminary AI draft based solely on 2D slice classifications and confidence scores; not a clinical diagnosis.
- No anatomical measurements, localization, or patient history were analyzed.
- Next Step: Full radiologist review of the imaging study is required before issuing a final report.
"""


def _strip_markdown(text: str) -> str:
    """Removes any leftover markdown asterisks/hashes so text_area stays clean."""
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^\s*\*\s+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def format_flags_for_prompt(case_id: str, slice_results: List[Dict]) -> str:
    total = len(slice_results)
    flagged = [r for r in slice_results if r.get("flagged")]
    lines = [
        f"Case ID: {case_id}",
        f"Total slices reviewed: {total}",
        f"Flagged slices: {len(flagged)} ({total - len(flagged)} Normal)",
        "Slice predictions:",
    ]
    for r in slice_results:
        status = "Flagged" if r.get("flagged") else "Normal"
        lines.append(
            f"- Slice {r['slice_id']}: {status} | {r['predicted_class'].capitalize()} | {r['confidence'] * 100:.1f}%"
        )
    return "\n".join(lines)


def _fallback_summary(case_id: str, slice_results: List[Dict]) -> str:
    total = len(slice_results)
    flagged = [r for r in slice_results if r.get("flagged")]
    normal_count = total - len(flagged)

    if flagged:
        slice_lines = "\n".join(
            f"- Slice {r['slice_id']:02d} | Flagged | {r['predicted_class'].capitalize():<10} | Confidence: {r['confidence'] * 100:5.1f}%"
            for r in flagged
        )
        cats = ", ".join(sorted(set(r["predicted_class"].capitalize() for r in flagged)))
        impression = (
            f"Automated screening flagged {len(flagged)} of {total} uploaded slices as potentially abnormal "
            f"({cats}). Independent radiologist review is required to verify each flagged slice."
        )
    else:
        slice_lines = "- No slices flagged for abnormality in the uploaded set."
        impression = (
            f"Automated screening flagged 0 of {total} uploaded slices as abnormal. "
            "Standard radiologist review is still required to confirm findings."
        )

    return (
        "PRELIMINARY AI SCREENING REPORT\n"
        "================================================\n"
        f"Case ID:          {case_id}\n"
        f"Slices Reviewed:  {total}\n"
        f"Flagged Slices:   {len(flagged)} ({normal_count} Normal)\n"
        "Status:           Pending Radiologist Verification\n\n"
        "1. FLAGGED SLICES SUMMARY\n"
        "------------------------------------------------\n"
        f"{slice_lines}\n\n"
        "2. PRELIMINARY IMPRESSION\n"
        "------------------------------------------------\n"
        f"{impression}\n\n"
        "3. LIMITATIONS & NEXT STEPS\n"
        "------------------------------------------------\n"
        "- Preliminary AI draft based solely on 2D slice classifications and confidence scores; not a clinical diagnosis.\n"
        "- No anatomical measurements, localization, or patient history were analyzed.\n"
        "- Next Step: Full radiologist review of the imaging study is required before issuing a final report."
    )


def generate_summary(case_id: str, slice_results: List[Dict], api_key: str = None) -> str:
    """Drafts a clean, plain-text, structured clinical screening summary."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not HAS_GENAI or not key:
        return _fallback_summary(case_id, slice_results)

    try:
        client = genai.Client(api_key=key)
        user_content = format_flags_for_prompt(case_id, slice_results)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"{SYSTEM_PROMPT}\n\nInput Data:\n{user_content}",
        )
        return _strip_markdown(response.text)
    except Exception:
        return _fallback_summary(case_id, slice_results)