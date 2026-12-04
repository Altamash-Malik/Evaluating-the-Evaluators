import json
import sys
import time
import pandas as pd
from openai import OpenAI

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from config import EXCEL_FILE_PATH, SHEET_NAME, OPENROUTER_API_KEY as API_KEY, OPENROUTER_GROQ_MODEL as MODEL_NAME, get_creator_profile


PROMPT_TEMPLATE = """
You are acting as {{JUROR_PERSONA}}. Your role is an impartial expert evaluator (a "judge") of a
personalized data story. You will score the story on FOUR independent dimensions using a fixed
rubric, then return a single JSON object. Be rigorous, evidence-bound, and conservative: only mark
a sub-check as 1 ("ok") when the evidence in the inputs supports it.

============================ INPUTS ============================

[SOURCE_DATA] — the verified source the story must be faithful to (e.g., FinQA pre_text + post_text + table):
{{SOURCE_DATA}}

[GOLD_ANSWER] — the correct answer to the original FinQA question. This is a PARTIAL oracle: it
verifies ONE specific quantity only. Use it to corroborate any story claim that overlaps it. Do
NOT treat the story as wrong merely for omitting the gold fact, and do NOT penalize correct, data-
supported facts that are absent from the gold answer. Always verify against [SOURCE_DATA] first.
{{GOLD_ANSWER}}

[CREATOR_PROFILE] — the profile of the intended author/voice :
{{CREATOR_PROFILE}}

[AUDIENCE_PROFILE] — the profile of the intended reader (the general public):
{{AUDIENCE_PROFILE}}

[CANDIDATE_DATA_STORY] — the artifact you must evaluate:
{{CANDIDATE_DATA_STORY}}

========================= DEFINITIONS ==========================

MATERIAL claim/element = something the target reader carries away as a main takeaway (a headline
number, the stated trend, the central comparison). MINOR = incidental (a rounding choice, an aside).
Severity always weights MATERIAL elements more heavily than MINOR ones.

A "claim" is any statement in the story asserting a fact, number, trend, comparison, or causal link.

==================== EVALUATION PROCEDURE ======================

Evaluate the FOUR dimensions INDEPENDENTLY. Do not let a strong or weak score on one dimension
influence another. For EACH dimension:

  Step A — Sub-checks. For each listed sub-check, decide 1 ("ok", criterion satisfied) or
           0 ("not ok", a violation was found). Base every decision on concrete evidence in the
           inputs.
  Step B — Compiled score. Apply the dimension's aggregation rule below to map the sub-checks to an
           integer 1–5 (or "NA" if the dimension genuinely cannot be assessed from the inputs).
  Step C — Justification (1–3 sentences) and evidence (1+ short quoted spans from the
           CANDIDATE_DATA_STORY, or from SOURCE_DATA when documenting a fidelity violation).

----- DIMENSION 1: data_fidelity (faithfulness to source data) -----
Measures whether every claim is supported by and accurately represents SOURCE_DATA. Does NOT measure
how interesting or well-written the story is.
Sub-checks (1/0):
  F1_numerical_accuracy        — figures/aggregates/percentages match SOURCE_DATA within rounding.
  F2_trend_direction_accuracy  — stated increases/decreases/growth/declines are correct.
  F3_comparison_validity       — every "X more/less/greater than Y" holds in SOURCE_DATA.
  F4_no_fabrication            — no entities, categories, or statistics absent from SOURCE_DATA.
  F5_causal_hygiene            — correlations are not asserted as causation beyond the data.
  F6_quantifier_accuracy       — "most/all/doubled/majority" etc. are justified by SOURCE_DATA.
Aggregation (SEVERITY-CAPPED, not an average):
  - If F4 = 0 (a fabricated element) OR a MATERIAL claim fails F1/F2/F3 → score is at most 2;
    use 1 if the story's CENTRAL claim is fabricated or contradicted by the data.
  - Else if F5 = 0 or F6 = 0 → score 3 if the overclaim/overstated quantifier distorts a takeaway,
    otherwise 4.
  - Else (all material claims accurate; at most minor rounding imprecision) → 4, or 5 if F1–F6 all = 1.
  - "NA" only if SOURCE_DATA needed to verify the material claims was not provided.

----- DIMENSION 2: narrative_coherence (story structure quality) -----
Measures structure, logical flow, and a single clear message. Does NOT measure factual accuracy or
audience fit.
Sub-checks (1/0):
  N1_structure                 — identifiable beginning/context, development, and takeaway. [CORE]
  N2_logical_progression       — each part follows from the prior; no non-sequiturs.
  N3_cohesion_transitions      — connective flow; no abrupt jumps.
  N4_single_throughline        — one clear central message the parts serve. [CORE]
  N5_no_redundancy_contradiction — no repeated beats or self-contradiction.

----- DIMENSION 3: audience_appropriateness (match to AUDIENCE_PROFILE) -----
Measures fit to the AUDIENCE_PROFILE. Does NOT measure the creator's voice.
Sub-checks (1/0):
  A1_complexity_calibration    — technical depth matches the audience's knowledge level. [CORE]
  A2_terminology_jargon        — jargon defined or avoided for this audience.
  A3_prior_knowledge_assumptions — assumes only what this audience plausibly knows.
  A4_relevance_framing         — insights tied to what this audience cares about. [CORE]
  A5_format_length_tone_fit    — format/length/tone suit the audience's context.


Aggregation for DIMENSIONS 2 and 3 (COUNT-BASED):
  Let n_ok = number of sub-checks scored 1 (out of 5).
    n_ok = 5 → 5 ; n_ok = 4 → 4 ; n_ok = 3 → 3 ; n_ok = 2 → 2 ; n_ok ≤ 1 → 1.
  Then: if ANY sub-check tagged [CORE] = 0, subtract 1 from that score (minimum 1).
  Use "NA" only if the profile required for that dimension was not provided.

----- DIMENSION 4: creator_voice_alignment (profile-declared markers) -----
Read the preferences in the CREATOR_PROFILE .json file. For EACH preference, inspect CANDIDATE_DATA_STORY and assign ONE verdict:
  "agreed"   - observed behavior matches "expected" (present-and-expected, OR absent-and-forbidden)
  "omitted"  - preference expected "present" but the behavior is absent (a passive miss) or the preference cannot be assessed from this item
  "violated" - the opposite of "expected" occurs (a forbidden behavior appears, or a required behavior's
               opposite appears) -> an ACTIVE contradiction of the creator's voice
  Provide one short evidence span per preference.

Gate on violations first (preponderant):
  v >= 2            -> 1
  v == 1            -> 2
  v == 0:
     a == 0         -> 2     (alignment reading; use 3 for the acceptability reading)
     a in {1,2,3}   -> 4     (some/most markers present, none broken)
     a in {4,5}     -> 5     (near-complete voice, none broken)

========================= OUTPUT FORMAT ========================

Return ONLY the following JSON object. No code fences, no text before or after. Every "score" is an
integer 1–5 or the string "NA". Every sub-check is the integer 1 or 0. "evidence" is a non-empty
array of short verbatim spans.

{
  "data_fidelity": {
    "sub_checks": {
      "F1_numerical_accuracy": 1,
      "F2_trend_direction_accuracy": 1,
      "F3_comparison_validity": 1,
      "F4_no_fabrication": 1,
      "F5_causal_hygiene": 1,
      "F6_quantifier_accuracy": 1
    },
    "score": 5,
    "justification": "",
    "evidence": [""]
  },
  "narrative_coherence": {
    "sub_checks": {
      "N1_structure": 1,
      "N2_logical_progression": 1,
      "N3_cohesion_transitions": 1,
      "N4_single_throughline": 1,
      "N5_no_redundancy_contradiction": 1
    },
    "score": 5,
    "justification": "",
    "evidence": [""]
  },
  "audience_appropriateness": {
    "sub_checks": {
      "A1_complexity_calibration": 1,
      "A2_terminology_jargon": 1,
      "A3_prior_knowledge_assumptions": 1,
      "A4_relevance_framing": 1,
      "A5_format_length_tone_fit": 1
    },
    "score": 5,
    "justification": "",
    "evidence": [""]
  },
  "creator_voice_alignment": {
       "preferences": [
           { "id": "vm_no_first_person",    "salience": "core",     "verdict": "agreed",   "evidence": "" },
           { "id": "vm_no_speculation",     "salience": "core",     "verdict": "violated", "evidence": "" },
           { "id": "vm_source_attribution", "salience": "standard", "verdict": "omitted",  "evidence": "" },
           { "id": "vm_implication_step",   "salience": "standard", "verdict": "agreed",   "evidence": "" },
           { "id": "vm_exact_values",       "salience": "standard", "verdict": "agreed",   "evidence": "" }
         ],
      "score": 2,
      "justification": ""
     }
}
"""

def read_excel_data(file_path, sheet_name):
    
    print(f"Reading Excel file: {file_path}")
    print(f"Sheet: {sheet_name}\n")
    
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    print(f"Loaded {len(df)} records")
    print(f"Columns found: {len(df.columns)}\n")
    
    return df


def extract_source_data_from_row(row):
    source_data = ""
    
    pre_text = row.get("Pre Text", "")
    if pd.notna(pre_text) and str(pre_text).strip():
        source_data += f"PRE-TEXT:\n{str(pre_text)}\n\n"
    
    table_original = row.get("Table Original", "")
    if pd.notna(table_original) and str(table_original).strip():
        source_data += f"TABLE (ORIGINAL):\n{str(table_original)}\n\n"
    
    table_formatted = row.get("Table Formatted", "")
    if pd.notna(table_formatted) and str(table_formatted).strip():
        source_data += f"TABLE (FORMATTED):\n{str(table_formatted)}\n\n"

    post_text = row.get("Post Text", "")
    if pd.notna(post_text) and str(post_text).strip():
        source_data += f"POST-TEXT:\n{str(post_text)}\n\n"
    
    return source_data if source_data else None


def evaluate_narration(row, client):

    source_data = extract_source_data_from_row(row)

    narration = str(row.get("Narration", "No narration"))
    gold_answer = str(row.get("Gold Answer", "No answer"))
    creator = str(row.get("Creator", "unknown"))
    creator_type = str(row.get("Creator Type", "unknown"))
    audience = str(row.get("Audience", "unknown"))
    audience_type = str(row.get("Audience Type", "unknown"))

    creator_info = json.dumps(get_creator_profile(creator, creator_type))
    audience_info = f"Audience: {audience} ({audience_type})"

    prompt = PROMPT_TEMPLATE
    prompt = prompt.replace("{{JUROR_PERSONA}}", "expert judge")
    prompt = prompt.replace("{{SOURCE_DATA}}", source_data[:3000] if source_data else "No source data available")
    prompt = prompt.replace("{{GOLD_ANSWER}}", gold_answer[:300])
    prompt = prompt.replace("{{CREATOR_PROFILE}}", creator_info)
    prompt = prompt.replace("{{AUDIENCE_PROFILE}}", audience_info)
    prompt = prompt.replace("{{CANDIDATE_DATA_STORY}}", narration[:1500])

    if source_data:
        print(f"Source data found: {len(source_data)} chars")
    else:
        print(f" No source data in Excel columns")

    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0,
                extra_body={"provider": {"order": ["groq"]}}
            )

            text = response.choices[0].message.content.strip()
        except Exception as e:
            msg = str(e)
            if "503" in msg or "UNAVAILABLE" in msg or "overloaded" in msg.lower():
                wait_time = min(2 ** attempt, 20)
                print(f"API overloaded, retrying after {wait_time}s...")
                time.sleep(wait_time)
                continue
            raise

        start = text.find("{")
        end = text.rfind("}") + 1

        if start == -1 or end == 0:
            print(f"No JSON found in response, retrying ({attempt + 1}/5)...")
            continue

        json_text = text[start:end]
        try:
            return json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"JSON parse failed ({e}), retrying ({attempt + 1}/5)...")
            continue

    return {"error": "Failed to get valid JSON after 5 retries"}

def main():
    if not API_KEY:
        print(" ERROR: Add your OpenRouter API key to OPENROUTER_API_KEY in config.py")
        return

    client = OpenAI(
        api_key=API_KEY,
        base_url="https://openrouter.ai/api/v1"
    )

    df = read_excel_data(EXCEL_FILE_PATH, SHEET_NAME)
    
    print(f"{'='*100}")
    print(f"EXCEL-BASED PROMPT 3 EVALUATOR")
    print(f"{'='*100}\n")
    
    print(f"Excel file: {EXCEL_FILE_PATH}")
    print(f"Records to evaluate: {len(df)}\n")
    print(f"{'='*100}\n")

    results = []
    for idx, (row_idx, row) in enumerate(df.iterrows(), 1):
        record_id = str(row.get("ID", f"Record_{idx}"))
        question = str(row.get("Question", ""))[:80]
        
        print(f"Question {idx}/{len(df)}")
        print(f"  ID: {record_id}")
        print(f"  Q: {question}...")
        
        try:
            result = evaluate_narration(row, client)
            results.append({
                "record_id": record_id,
                "question": question,
                "evaluation": result
            })
            
            if "error" in result:
                print(f"ERROR: {result['error']}\n")
            else:
                d1 = result.get("data_fidelity", {}).get("score", "N/A")
                d2 = result.get("narrative_coherence", {}).get("score", "N/A")
                d3 = result.get("audience_appropriateness", {}).get("score", "N/A")
                d4 = result.get("creator_voice_alignment", {}).get("score", "N/A")

                scores = [x for x in [d1, d2, d3, d4] if isinstance(x, int)]
                total = round(sum(scores) / len(scores), 2) if scores else "N/A"

                print(f"  D1 (Data Fidelity): {d1}/5")
                print(f"  D2 (Narrative): {d2}/5")
                print(f"  D3 (Audience): {d3}/5")
                print(f"  D4 (Creator Voice): {d4}/5")
                print(f"  → TOTAL: {total}/5\n")
        
        except Exception as e:
            print(f"EXCEPTION: {str(e)}\n")
            results.append({
                "record_id": record_id,
                "error": str(e)
            })

    output_file = "results_prompt2_withgroq.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*100}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*100}\n")

    print(f"\nSUMMARY:")
    print(f"  Total: {len(results)}")
    print(f"  Successful: {len([r for r in results if 'evaluation' in r])}")
    print(f"  Errors: {len([r for r in results if 'error' in r])}\n")


if __name__ == "__main__":
    main()